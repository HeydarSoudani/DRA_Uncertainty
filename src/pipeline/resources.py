"""The generate stage's GPUs: its plan (the vLLM servers and the retriever's
GPU), and their release at the end of the stage.

The stage's queries run in threads of this process (``pipeline.generate_stage``),
so its GPUs are the vLLM servers' and the retriever's (and the local
rerankers'): no GPU per query worker.  A local agent server runs one copy
per GPU (TP group) of the stage, the retriever's encoder on its last GPU,
on a GPU of its own, or on the CPU when the agent needs the memory
(``reasoner_component.vllm_server.process.plan_layout``).

GPUs are named by their real ids (``CUDA_VISIBLE_DEVICES`` / ``nvidia-smi
-i`` values; ``--gpu-ids`` too), never by their position among the visible
ones: with ``CUDA_VISIBLE_DEVICES=2,3`` the first GPU is ``"2"``.

The uq stage's GPUs (:func:`plan_uq_gpus`): the uq model's server
(for the methods on ``vllm``), one per stage phase, beside what its methods
load on a GPU of their own (the sampling methods' retriever and agent
server; TRACER's embedder runs before the server starts).  With an API uq model (and no such method) the uq and
eval stages use no GPU.
"""

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


#: GPU memory (GB) kept free for the retriever's encoder on its GPU (shared
#: with the agent's server, or its own): its fp16 weights with the
#: activations of a long query, the CUDA context and allocator slack.
#: qwen3_emb_4b measured 2026-12-04 on an H100 (trqa wiki2, 16 threads,
#: 2k-word queries): 8.2 GB reserved by torch, ~10 GB on the GPU with the
#: context; the others from their weights with the same margin (8B: ~15 GB
#: of weights).  BERT-size encoders (contriever, dpr, e5, bge, SPLADE, the
#: cross-encoders of rerank_l6 / rerank_l12): a few GB.  bm25: no encoder.
ENCODER_GPU_GB = {
    "bm25": 0, "rerank_l6": 2, "rerank_l12": 2, "spladepp": 3, "spladev3": 3,
    "contriever": 3, "dpr": 3, "e5": 3, "bge": 4,
    "qwen3_emb_0.6b": 4, "qwen3_emb_4b": 12, "agentir_4b": 12, "qwen3_emb_8b": 20,
}

#: The same for an encoder missing from :data:`ENCODER_GPU_GB`.
RETRIEVER_GPU_GB = 12

#: GPU memory (GB) of the rerankers that run in this process, on the
#: retriever's GPU: rankllama (a 7B model with its LoRA, fp16: ~14 GB of
#: weights), monot5 (base).  The others call a vLLM server
#: (``reasoner_component.factory.RERANKER_SERVER_MODELS``) or an API.
RERANKER_GPU_GB = {"rankllama": 16, "monot5": 2}

#: Retrievers searched with a Lucene or impact index, not FAISS (no dense
#: index: no FAISS threads, nothing searched in batches).
NO_FAISS_RETRIEVERS = frozenset({"bm25", "rerank_l6", "rerank_l12", "spladepp", "spladev3"})

#: The generate stage's query threads with ``--workers 0`` (auto) per copy of
#: a local agent server with :data:`GENERATE_REF_KV_GB` of KV cache or more
#: (its copies serve them at once, up to ``AGENT_MAX_NUM_SEQS`` each).  The
#: threads mostly wait for the agent's LLM.  Measured 2026-12-05 (1 H100,
#: gpt-oss-20b, trqa wiki2, 64 queries): 32 threads 8.2 min, 64 threads 6.8
#: min; 16 to 32 threads on 32 queries 5.8 to 4.5 min.  0 preemptions and at
#: most 24% of the KV cache in each.
GENERATE_AUTO_WORKERS = 32

#: The KV cache (GB per agent copy, as planned) from which a copy gets
#: :data:`GENERATE_AUTO_WORKERS` threads; a smaller one gets fewer, in
#: proportion, at least :data:`GENERATE_MIN_WORKERS` (e.g. gpt-oss-120b or
#: GLM-4.7-Flash on one H100: ~14-17 GB).  gpt-oss-20b on a 94 GB H100
#: beside the qwen3_emb_4b encoder keeps ~53 to 64 GB (utilization 0.71 to
#: 0.82).
GENERATE_REF_KV_GB = 48.0
GENERATE_MIN_WORKERS = 8

#: The least threads of a copy whose KV cache was read in tokens
#: (``kv_tokens_per_thread``): below :data:`GENERATE_MIN_WORKERS`, since
#: threads whose contexts do not fit together evict each other's prefix and
#: every step reads its whole context again (gpt-oss-20b on a 40 GB A100: 6).
GENERATE_MIN_KV_WORKERS = 2


#: The same for an API agent (no local server), also for an agent server
#: this run did not start (reused, or yours at ``$<AGENT>_API_BASE``: its
#: copies unknown): kept at 16 for the providers' rate limits.
API_AUTO_WORKERS = 16

#: GPU memory (GB) kept free beyond the encoder's when the dense index's
#: vectors go on the retriever's GPU (:func:`index_gpu_gb`): the fp32 scores
#: of a batch of queries (8 x the index's vector count, not 8 x its size)
#: and allocator slack.
FAISS_GPU_SLACK_GB = 4

#: CPUs left to the query threads and the encoder when FAISS takes the rest
#: (:func:`faiss_threads`, an API run).
CPUS_KEPT = 2

#: ``faiss_device`` values: ``auto`` puts a flat index's vectors on the
#: retriever's GPU when they fit: a GPU without the agent's server
#: (:func:`faiss_on_gpu`) or the one it shares with it, room kept beside the
#: agent's usual KV cache (``plan_layout``); ``cpu`` keeps FAISS on the CPU.
FAISS_DEVICES = ("auto", "cpu")


@dataclass
class GeneratePlan:
    """The threads and GPUs of a run of the agent (:func:`plan_generate`, :func:`plan_gpus`)."""
    workers: int
    gpu_ids: List[str]              # the stage's GPU ids (--gpu-ids, else the visible ones)
    visible_before: Optional[str]   # CUDA_VISIBLE_DEVICES before the plan (None: unset)
    agent_copies: int = 0           # copies of the agent server this run started (0: none or reused)
    auto_workers: int = API_AUTO_WORKERS    # the threads of --workers 0 (:func:`auto_workers`)
    auto_note: str = ""                     # how auto_workers was chosen (printed)
    models: Any = None              # what plan_gpus's load_models returned (None: not asked)
    session: Dict[str, Any] = field(default_factory=dict)   # the layout, for run_config.json


#: The GPUs (``CUDA_VISIBLE_DEVICES``) this process was restricted to when
#: :func:`plan_gpus` last restricted it: the ones torch uses once it has
#: started CUDA (it keeps them for the life of the process, whatever the
#: variable says later).  None: never restricted.
_RESTRICTED_TO: Optional[str] = None


def count_gpus() -> int:
    """The GPUs this process may use: ``CUDA_VISIBLE_DEVICES`` when set, else
    every GPU ``nvidia-smi`` lists (0 without either).

    Not torch's count: once a stage has started CUDA in this process (the
    generate stage's retriever, restricted to its GPU), torch keeps counting
    those GPUs only, and a later stage (the uq stage's sampling methods,
    after ``--stage all``) would plan on too few."""
    from reasoner_component.vllm_server.process import visible_gpus
    return len(visible_gpus())


def _torch_gpu() -> Tuple[bool, Optional[str]]:
    """Whether torch has started CUDA in this process, and then the GPU its
    ``cuda`` device is (the first GPU of :data:`_RESTRICTED_TO`; None when
    CUDA started before any restriction: unknown)."""
    import sys
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return False, None
    return True, (_RESTRICTED_TO.split(",")[0] if _RESTRICTED_TO else None)


def _stop_torch_gpu(torch_gpu: str, detail: str) -> None:
    """Stop: torch runs on *torch_gpu* in this process, where the plan
    cannot put the retriever (*detail*)."""
    raise SystemExit(
        f"CUDA already runs in this process on GPU {torch_gpu} (an earlier stage's retriever, --stage all), "
        f"and torch cannot leave that GPU, but {detail}. Run the stages as separate processes: "
        f"--stage generate, then --stage uq.")


def resolve_workers(requested: int, auto: int, note: str = "") -> int:
    """The generate stage's thread count from ``--workers`` (``0`` = auto:
    *auto*, :func:`auto_workers`; a negative value is refused by the CLI)."""
    if requested != 0:
        return requested
    print(f"Auto-selected {auto} generate threads" + (f" ({note})" if note else ""))
    return auto


def auto_workers(layout, gpu_gb: Optional[float], kv_tokens: Optional[int] = None) -> Tuple[int, str]:
    """The generate stage's auto thread count and how it was chosen: per copy
    of an agent server this run started, for an agent with
    ``kv_tokens_per_thread`` its KV cache in tokens (*kv_tokens*, from its
    server's log) over that (GLM-4.7-Flash; gpt-oss-20b on a 40 GB A100:
    their long contexts fill the cache at more), at least
    :data:`GENERATE_MIN_KV_WORKERS`; else :data:`GENERATE_AUTO_WORKERS` scaled down by its
    planned KV cache (GB) below :data:`GENERATE_REF_KV_GB` (32 when the GPU
    size or the weights are unknown), at least :data:`GENERATE_MIN_WORKERS`;
    either way at most :data:`GENERATE_AUTO_WORKERS`.
    :data:`API_AUTO_WORKERS` without one."""
    agent = _agent_entry(layout)
    if agent is None or layout.agent_reused:
        return API_AUTO_WORKERS, "no agent server of this run: the API default"
    spec, tp, dp = agent
    if kv_tokens and spec.kv_tokens_per_thread:
        per_copy = max(GENERATE_MIN_KV_WORKERS, min(GENERATE_AUTO_WORKERS, kv_tokens // spec.kv_tokens_per_thread))
        return per_copy * dp, (f"{per_copy} per agent copy x {dp}, {kv_tokens:,} KV cache tokens per copy "
                               f"(vLLM) / {spec.kv_tokens_per_thread:,} per thread")
    per_copy, kv = GENERATE_AUTO_WORKERS, None
    if gpu_gb and spec.model_gb is not None:
        kv = tp * gpu_gb * spec.gpu_memory_utilization - spec.model_gb
        per_copy = max(GENERATE_MIN_WORKERS,
                       min(GENERATE_AUTO_WORKERS, round(GENERATE_AUTO_WORKERS * kv / GENERATE_REF_KV_GB)))
    note = f"{per_copy} per agent copy x {dp}" + (f", ~{kv:.0f} GB KV cache per copy" if kv is not None else "")
    return per_copy * dp, note


def _parse_gpu_ids(value) -> Optional[List[str]]:
    """``--gpu-ids`` (``"4,5"``, ``4`` or a YAML list) as GPU ids; None when unset."""
    if value is None:
        return None
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    return [str(g).strip() for g in items if str(g).strip()]


def _check_gpu_ids(requested: List[str], visible: List[str]) -> None:
    """Stop when ``--gpu-ids`` is empty, repeats a GPU or names one this
    process cannot see (*visible*: ``CUDA_VISIBLE_DEVICES``, else
    ``nvidia-smi``)."""
    shown = ",".join(requested)
    if not requested:
        raise SystemExit("--gpu-ids is empty: give GPU ids (e.g. 0,1) or leave it null (every visible GPU)")
    if len(set(requested)) < len(requested):
        raise SystemExit(f"--gpu-ids {shown}: a GPU is given twice")
    unknown = [g for g in requested if g not in visible]
    if unknown:
        raise SystemExit(f"--gpu-ids {shown}: {','.join(unknown)} not among the visible GPUs "
                         f"({','.join(visible) or 'none'})")


def encoder_gpu_gb(retriever: str) -> float:
    """The GPU memory (GB) kept for *retriever*'s encoder (:data:`ENCODER_GPU_GB`)."""
    return ENCODER_GPU_GB.get(retriever, RETRIEVER_GPU_GB)


def in_process_models(args) -> List[Tuple[str, float]]:
    """The models this process loads on the retriever's GPU, with their GPU
    memory (GB): the retriever's encoder (none for bm25) and the rerankers
    that run in this process (:data:`RERANKER_GPU_GB`, one per flag)."""
    models = [(args.retriever, encoder_gpu_gb(args.retriever))] if encoder_gpu_gb(args.retriever) else []
    for flag in ("post_retrieval_reranker", "post_fusion_reranker"):
        name = getattr(args, flag, "null")
        if name in RERANKER_GPU_GB:
            models.append((name, RERANKER_GPU_GB[name]))
    return models


def dense_retriever(retriever: str) -> bool:
    """Whether *retriever* searches a dense index with FAISS."""
    return retriever not in NO_FAISS_RETRIEVERS


def index_gpu_gb(args) -> Optional[float]:
    """The GPU memory (GB) the dense index's vectors take on the retriever's
    GPU, with :data:`FAISS_GPU_SLACK_GB` (searched exactly in fp32:
    ``searcher_component.shared.gpu_flat_index``); None when they stay on
    the CPU: ``faiss_device`` cpu, a retriever without a dense index, or an
    index that is not flat or not built."""
    if getattr(args, "faiss_device", "auto") != "auto" or not dense_retriever(args.retriever):
        return None
    from data_component.layout import index_path
    path = index_path(args.retriever, args.index_dir, args.corpus_path)
    if not path.name.endswith("_Flat.index") or not path.exists():
        return None
    return path.stat().st_size / 1e9 + FAISS_GPU_SLACK_GB


def faiss_on_gpu(retriever_gpu: Optional[str], index_gb: Optional[float], models_gb: float) -> bool:
    """Whether the dense index's vectors (*index_gb*, :func:`index_gpu_gb`)
    go on *retriever_gpu*: when they fit beside the in-process models
    (*models_gb*, :func:`in_process_models`) in its free memory."""
    if retriever_gpu is None or index_gb is None:
        return False
    from reasoner_component.vllm_server.process import gpu_memory
    try:
        free_mb = gpu_memory([retriever_gpu])[0][0]
    except Exception:  # noqa: BLE001 - no nvidia-smi: keep FAISS on the CPU
        return False
    need_gb = index_gb + models_gb
    if free_mb / 1e3 < need_gb:
        print(f"[GPU Plan] index      : on the CPU (GPU {retriever_gpu} has {free_mb / 1e3:.0f} GB free, "
              f"{need_gb:.0f} GB needed with the encoder)")
        return False
    return True


def _gpu_with_room(candidates: List[str], need_gb: float) -> Optional[str]:
    """The first GPU of *candidates* with *need_gb* free; None when none has
    it.  Without nvidia-smi, the first candidate."""
    from reasoner_component.vllm_server.process import gpu_memory
    for gpu in candidates:
        try:
            free_mb = gpu_memory([gpu])[0][0]
        except Exception:  # noqa: BLE001 - no nvidia-smi: free memory unknown
            return candidates[0]
        if free_mb / 1e3 >= need_gb:
            return gpu
    return None


def available_cpus() -> int:
    """The CPUs this process may run on (the job's, under SLURM)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 1


def faiss_threads(local_agent_server: bool) -> int:
    """FAISS's OpenMP threads for an index searched on the CPU: half of the
    CPUs beside a local agent server (its engine processes, the query
    threads), every CPU but :data:`CPUS_KEPT` without one (an API run: the
    query threads mostly wait on the network); every CPU of a job of at
    most 4 x :data:`CPUS_KEPT` without one."""
    cpus = available_cpus()
    if local_agent_server:
        return max(1, cpus // 2)
    return cpus - CPUS_KEPT if cpus > 4 * CPUS_KEPT else cpus


def limit_cpu_threads(n: int) -> None:
    """Cap this process's BLAS (numpy) and torch CPU-op thread pools at *n*,
    the FAISS thread count (:func:`faiss_threads`): half or nearly all of
    the job's CPUs, so a loose cap that only keeps them off the CPUs left to
    the rest.  FAISS sets its own (``BatchedIndexSearch``)."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=n, user_api="blas")
    except ImportError:
        pass
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(n)


def plan_generate(args, vllm_manager, n_queries: int, prompt_date: Optional[str] = None,
                  load_models: Optional[Callable[[], Any]] = None) -> GeneratePlan:
    """Plan the generate stage's GPUs, start its vLLM servers and load its
    models (:func:`plan_gpus`), then its query threads: ``workers`` (auto:
    :func:`auto_workers`), never more than the queries, each pinned to a
    copy of a server this run started (a reused server's copies are
    unknown)."""
    plan = plan_gpus(args, vllm_manager, prompt_date, load_models)
    copies = plan.agent_copies
    workers = min(resolve_workers(args.workers, plan.auto_workers, plan.auto_note), n_queries)
    print(f"[Workers] {workers} query thread(s), one agent each, one shared retriever"
          + (f"; thread i on agent copy i mod {copies}" if copies > 1 else ""))
    plan.workers = workers
    plan.session["workers"] = workers
    return plan


def plan_gpus(args, vllm_manager, prompt_date: Optional[str] = None,
              load_models: Optional[Callable[[], Any]] = None) -> GeneratePlan:
    """Plan the GPUs of a run of the agent (the generate stage; the uq
    stage's sampling methods, which run it again), start its vLLM servers
    and, with *load_models*, load the retriever and rerankers (its result
    is the plan's ``models``).

    The stage's GPUs are those of ``--gpu-ids`` (checked against the
    visible ones), else the visible ones.  The vLLM servers get the
    leftmost, the agent's one copy per GPU (TP group; ``--agent-tp`` /
    ``--agent-dp`` to set it); the retriever and the rerankers of this
    process (:func:`in_process_models`) share the agent's last GPU (their
    memory kept), get a GPU of their own, or run on the CPU, in the order of
    preference of ``reasoner_component.vllm_server.process.plan_layout``.
    Without a local agent server (an API agent) they get the first GPU (an
    API run needs one GPU).  Beside a reused agent server (its GPUs
    unknown) they go on the planned GPU when it has the free memory, else
    on another GPU no server of this run uses, else on the CPU.  The dense
    index's vectors go on the retriever's GPU when no agent server uses it
    and they fit (:func:`faiss_on_gpu`), or on the GPU it shares with the
    agent when the plan kept room for them (``plan_layout``); sets
    ``args.faiss_gpu``.  A dense index searched on the CPU gets
    :func:`faiss_threads` threads (``args.faiss_threads``).

    *load_models* runs while the servers start, unless the retriever shares
    a GPU with one (then once it runs, its memory taken).

    Stops when torch already runs on a GPU of this process (an earlier
    stage's retriever) that is not the retriever's in this plan: torch
    cannot move, and the GPU may be a server's.
    Restricts this process to the retriever's GPU (``CUDA_VISIBLE_DEVICES``;
    :func:`release_gpus` restores it).  ``workers`` is left 0.  On an error
    the servers are stopped and ``CUDA_VISIBLE_DEVICES`` is restored.

    *prompt_date*: the date the gpt-oss prompt states
    (``VLLM_SYSTEM_START_DATE`` of the agent server: the run's, so a resumed
    run's prompts match; ``pipeline.run_config.prompt_date``).
    """
    global _RESTRICTED_TO
    visible_before, restricted_before = os.environ.get("CUDA_VISIBLE_DEVICES"), _RESTRICTED_TO
    try:
        return _plan_gpus(args, vllm_manager, prompt_date, load_models, visible_before)
    except BaseException:
        vllm_manager.shutdown()
        _restore_visible(visible_before)
        if not _torch_gpu()[0]:
            _RESTRICTED_TO = restricted_before
        raise


def _plan_gpus(args, vllm_manager, prompt_date: Optional[str], load_models: Optional[Callable[[], Any]],
               visible_before: Optional[str]) -> GeneratePlan:
    """:func:`plan_gpus` without its cleanup on an error."""
    global _RESTRICTED_TO
    from reasoner_component import run_servers
    from reasoner_component.factory import external_agent_api_base
    from reasoner_component.vllm_server.process import per_gpu_gb, visible_gpus
    from utils.models import resolve_agent_backend

    requested = _parse_gpu_ids(args.gpu_ids)
    if requested is not None:
        _check_gpu_ids(requested, visible_gpus())
        # Before the count: the stage sees only these GPUs (the vLLM servers'
        # positions are mapped back to these ids).
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(requested)
    stage_gpus = visible_gpus()
    total_gpus = len(stage_gpus)
    torch_started, torch_gpu = _torch_gpu()
    if torch_gpu is not None and torch_gpu not in stage_gpus:
        _stop_torch_gpu(torch_gpu, f"the stage's GPUs are {','.join(stage_gpus) or 'none'}")
    if torch_started and torch_gpu is None:
        print("[GPU Plan] WARNING: CUDA already runs in this process on GPUs no plan chose: the retriever "
              "goes on torch's current GPU, whatever this plan says")

    agent_backend, agent_slug = resolve_agent_backend(args.agent_model_cli, args.agent_backend)
    print(f"[GPU Plan] GPUs       : {total_gpus}" + (f" (--gpu-ids {','.join(requested)})" if requested else ""))
    if agent_backend == "api":
        print(f"[GPU Plan] agent      : {args.agent_model_cli} → OpenRouter '{agent_slug}' (0 local GPU)")

    models = in_process_models(args)
    models_gb = sum(gb for _name, gb in models) if total_gpus else 0.0
    index_gb = index_gpu_gb(args) if total_gpus else None
    layout = vllm_manager.start(run_servers(args), total_gpus=total_gpus,
                                agent_tp=getattr(args, "agent_tp", None),
                                agent_dp=getattr(args, "agent_dp", None),
                                retriever_gb=models_gb, index_gb=index_gb or 0.0,
                                env={"VLLM_SYSTEM_START_DATE": prompt_date} if prompt_date else None,
                                wait=False)
    external = external_agent_api_base(args)
    if agent_backend != "api":
        _print_agent(args, layout, stage_gpus, external)

    # Beside an agent server this run starts, the retriever is placed (its
    # free memory read) and loaded once the server runs.
    beside_server = (layout is not None and not layout.agent_reused and models_gb > 0
                     and layout.retriever_gpu is not None and layout.retriever_gpu == layout.shared)
    if beside_server:
        vllm_manager.wait_healthy()
    retriever_gpu, shared = _place_retriever(args, layout, stage_gpus, models, index_gb, torch_gpu)

    dense = dense_retriever(args.retriever)
    cpu_threads = faiss_threads(local_agent_server=layout is not None and layout.agent_copies > 0)
    args.faiss_threads = None
    if dense and not args.faiss_gpu:
        args.faiss_threads = cpu_threads
        print(f"[GPU Plan] FAISS      : {args.faiss_threads} CPU threads of {available_cpus()}")
    limit_cpu_threads(cpu_threads)

    # ── Restrict this process to the retriever's GPU ──────────────────────
    # The vLLM servers already run with their own CUDA_VISIBLE_DEVICES.
    # (Without effect once CUDA runs in this process: _torch_gpu.)
    if retriever_gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = retriever_gpu
    elif total_gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if total_gpus and not _torch_gpu()[0]:
        _RESTRICTED_TO = os.environ["CUDA_VISIBLE_DEVICES"]

    busy = _server_gpus(layout, stage_gpus)
    idle = [g for g in stage_gpus if g not in busy and g != retriever_gpu]
    if idle and not (layout is not None and layout.agent_reused):
        print(f"[GPU Plan] WARNING: GPU(s) {','.join(idle)} stay idle (no vLLM server or retriever of this run "
              "on them). Ask the job for fewer GPUs (scripts/experiments/run_dra_inference_gpu.sh).")

    loaded = None
    if load_models is not None:
        if busy and not beside_server:
            print("[GPU Plan] loading the retriever while the vLLM servers start")
        loaded = load_models()
    if layout is not None:
        vllm_manager.wait_healthy()

    # Requests are pinned to the copies of a server this run started (a
    # reused server's copies are unknown).
    pinned = layout.agent_copies if layout is not None and not layout.agent_reused else 0
    auto, note = auto_workers(layout, per_gpu_gb() if layout is not None else None,
                              vllm_manager.agent_kv_tokens() if layout is not None else None)
    return GeneratePlan(workers=0, gpu_ids=stage_gpus, visible_before=visible_before, agent_copies=pinned,
                        auto_workers=auto, auto_note=note, models=loaded,
                        session=_session(args, layout, stage_gpus, retriever_gpu, shared, external))


def _restore_visible(visible_before: Optional[str]) -> None:
    """Set ``CUDA_VISIBLE_DEVICES`` back to *visible_before* (None: unset)."""
    if visible_before is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_before


def _agent_entry(layout) -> Optional[Tuple[Any, int, int]]:
    """The agent server's (spec, TP, DP) in *layout*; None without one."""
    return next(((spec, tp, dp) for spec, tp, dp in (layout.servers if layout else []) if spec.role == "agent"),
                None)


def _server_gpus(layout, stage_gpus: List[str]) -> List[str]:
    """The GPU ids of the servers this run started in *layout* (leftmost,
    in its order; a reused agent server's are unknown, not counted)."""
    busy, offset = [], 0
    for spec, tp, dp in (layout.servers if layout else []):
        if not (spec.role == "agent" and layout.agent_reused):
            busy += stage_gpus[offset:offset + tp * dp]
        offset += tp * dp
    return busy


def _print_agent(args, layout, stage_gpus: List[str], external: Optional[str]) -> None:
    """The plan's line of a non-API agent: its server (started, reused, yours) or none."""
    agent = _agent_entry(layout)
    head = f"[GPU Plan] agent      : {args.agent_model_cli} →"
    if agent is not None and layout.agent_reused:
        print(f"{head} the vLLM server already on port {agent[0].port} (reused: its GPUs and copies unknown)")
    elif agent is not None:
        _spec, tp, dp = agent
        print(f"{head} local vLLM, TP={tp} x DP={dp} on GPUs {','.join(stage_gpus[:tp * dp])}")
    elif external:
        print(f"{head} the server at {external} (not started by this run)")
    else:
        print(f"{head} {args.llm_model} (no local server)")


def _place_retriever(args, layout, stage_gpus: List[str], models: List[Tuple[str, float]],
                     index_gb: Optional[float], torch_gpu: Optional[str]) -> Tuple[Optional[str], bool]:
    """The GPU of the retriever and the rerankers of this process (*models*,
    :func:`in_process_models`; None: the CPU) and whether it is shared with
    the agent's server (:func:`plan_gpus`); sets ``args.faiss_gpu``."""
    args.faiss_gpu = False
    models_gb = sum(gb for _name, gb in models)
    if not models:
        print(f"[GPU Plan] retriever  : {args.retriever} on the CPU (no encoder)")
        return None, False
    if not stage_gpus:
        gpu, shared = None, False
    elif layout is None:
        gpu, shared = (stage_gpus[0] if stage_gpus else None), False
    else:
        position = layout.retriever_gpu
        gpu = stage_gpus[position] if position is not None else None
        shared = position is not None and position == layout.shared
        if layout.agent_reused:
            # The plan's sharing does not hold: the reused server runs on GPUs
            # of its own, maybe this one.
            busy = _server_gpus(layout, stage_gpus)
            candidates = ([gpu] if gpu is not None else []) + [g for g in stage_gpus if g not in busy and g != gpu]
            gpu, shared = _gpu_with_room(candidates, models_gb), False
    if torch_gpu is not None and torch_gpu != gpu:
        _stop_torch_gpu(torch_gpu, f"this plan puts the retriever on {f'GPU {gpu}' if gpu else 'the CPU'}")
    names = " + ".join([args.retriever] + [name for name, _gb in models if name != args.retriever])
    if gpu is None:
        reason = ("no GPU on this machine" if not stage_gpus
                  else "no GPU has the free memory beside the reused agent server"
                  if layout is not None and layout.agent_reused else "the vLLM servers took every GPU")
        print(f"[GPU Plan] retriever  : {names} on the CPU ({reason}; slow for a dense encoder)")
        return None, False
    # The index on the GPU: shared with the agent, when the plan kept room
    # for it; else when it fits.  Both checked against the GPU's free memory.
    args.faiss_gpu = (not shared or layout.index_gpu) and faiss_on_gpu(gpu, index_gb, models_gb)
    search = ""
    if dense_retriever(args.retriever):
        search = (" (index on the GPU, fp32)" if args.faiss_gpu else " (FAISS on the CPU)") + ", searched in batches"
    print(f"[GPU Plan] retriever  : {names} on GPU {gpu}"
          + (f", shared with the agent ({models_gb:.0f} GB kept)" if shared else f" ({models_gb:.0f} GB)") + search)
    return gpu, shared


def _session(args, layout, stage_gpus: List[str], retriever_gpu: Optional[str], shared: bool,
             external: Optional[str]) -> Dict[str, Any]:
    """The plan's record in run_config.json's generate sessions: the GPUs,
    the servers as started (a reused agent server's TP, DP and memory
    unknown; a server of yours only by its address), where the retriever
    and the index ran (and the ``faiss_device`` asked for), the threads
    asked for."""
    agent = _agent_entry(layout)
    if agent is None:
        agent_server = None
    elif layout.agent_reused:
        agent_server = {"tp": None, "dp": None, "gpu_memory_utilization": None, "reused": True}
    else:
        agent_server = {"tp": agent[1], "dp": agent[2], "gpu_memory_utilization": agent[0].gpu_memory_utilization,
                        "reused": False}
    dense = dense_retriever(args.retriever)
    return {
        "gpus": gpu_names(stage_gpus),
        "gpu_ids": stage_gpus,
        "agent_server": agent_server,
        "agent_api_base": external,
        "reranker_servers": [{"model": spec.name, "tp": tp, "dp": dp}
                             for spec, tp, dp in (layout.servers if layout else []) if spec.role == "reranker"],
        "retriever": "cpu" if retriever_gpu is None else ("gpu_shared" if shared else "gpu"),
        "retriever_gpu": retriever_gpu,
        "faiss": ("gpu" if args.faiss_gpu else "cpu") if dense else None,
        # The faiss_device asked for (where the index ran: "faiss"), read by
        # the uq stage's sampling methods to search as the run did.
        "faiss_device": getattr(args, "faiss_device", "auto") if dense else None,
        "faiss_threads": args.faiss_threads,
        "workers_requested": args.workers,
    }


@dataclass
class UQGpuPlan:
    """The uq stage's GPUs (:func:`plan_uq_gpus`)."""
    spec: Any                          # the uq model's ServerSpec (its gpu_memory_utilization as planned)
    server_gpus: List[str]             # its server's GPUs (real ids)
    tp: int
    dp: int                            # its copies
    method_gpus: Optional[List[str]]   # the GPUs left to the methods' own models (None: every visible GPU)
    # Set once its server is being stopped (SIGTERM; ``VLLMServerManager.stopping``,
    # by :func:`serve_uq_model`): a request to it may fail from then on.
    stopping: Optional[threading.Event] = None
    # The KV cache of one copy in tokens, from its server's log (None: not
    # started here, or not logged).
    kv_tokens: Optional[int] = None


def plan_uq_gpus(model: str, *, local_gpu_gb: float, agent_server: bool) -> UQGpuPlan:
    """The GPUs of the uq stage's server for the ``vllm/`` uq model *model*:

    * *agent_server* (a sampling method runs a ``vllm`` run's agent again):
      the uq model on the fewest GPUs that hold it (one copy), the agent's
      server and the retriever on the others; a job with no GPU left for
      them stops;
    * else *local_gpu_gb* > 0 (the GPU memory of the largest model a method
      loads itself: the sampling methods' retriever and rerankers on an
      API run; ``UQMethod.local_gpu_gb``): the uq model on every GPU (one copy per
      TP group), each copy keeping that much free, those models on the
      last GPU;
    * else: the uq model on every GPU, one copy per TP group.

    Stops when no GPU is visible, or when the GPUs cannot hold the weights
    and one request of the model's context (Qwen3.8-27B on one 40 GB A100):
    vLLM would fail after minutes of loading."""
    from dataclasses import replace

    from reasoner_component.vllm_server.process import SHARED_GPU_SHARE, fit_tp, fitting_tp, per_gpu_gb, visible_gpus
    from reasoner_component.vllm_server.registry import require_spec

    spec = require_spec(model)
    ids = visible_gpus()
    if not ids:
        raise SystemExit(f"the uq stage serves {spec.model} (vllm) on the job's GPUs: none is visible "
                         "(run the uq stage in a GPU job: scripts/experiments/run_dra_inference_gpu.sh)")
    gpu_gb = per_gpu_gb()

    def check_fits(max_tp: int, beside: str = "") -> None:
        if (spec.context_kv_gb is None or spec.model_gb is None or gpu_gb is None
                or fitting_tp(spec, gpu_gb, max_tp=max_tp) is not None):
            return
        enough = fitting_tp(spec, gpu_gb, max_tp=max(spec.allowed_tp))
        raise SystemExit(
            f"the uq model {spec.model} does not fit {max_tp} GPU(s) of {gpu_gb:.0f} GB{beside}: ~{spec.model_gb:.0f} GB "
            f"of weights, ~{spec.context_kv_gb:.0f} GB of KV cache for one request of its {spec.max_model_len:,}-token "
            f"context and ~{spec.overhead_gb:.0f} GB per GPU for vLLM. "
            + (f"It needs {enough} such GPUs{beside}, " if enough else "Use ")
            + ("or " if enough else "") + "a larger GPU (gpu_h100), or the model on OpenRouter (the api backend)")

    if agent_server:
        if len(ids) < 2:
            raise SystemExit(f"a sampling method runs the run's vLLM agent again beside the uq model {spec.model}: "
                             f"each needs GPUs of its own, the job has 1 (ask for 2 or more)")
        # At most every GPU but one.
        check_fits(len(ids) - 1, " beside the agent's")
        tp = fit_tp(spec, gpu_gb, max_tp=len(ids) - 1)
        print(f"[GPU Plan] uq model   : {spec.label} TP={tp} x DP=1 on GPUs {','.join(ids[:tp])}; "
              f"the agent's server and the retriever on {','.join(ids[tp:])}")
        return UQGpuPlan(spec=spec, server_gpus=ids[:tp], tp=tp, dp=1, method_gpus=ids[tp:])
    if local_gpu_gb > 0 and gpu_gb:
        util = round(min(spec.gpu_memory_utilization, SHARED_GPU_SHARE - local_gpu_gb / gpu_gb), 2)
        spec = replace(spec, gpu_memory_utilization=util)
    check_fits(len(ids), f" with {local_gpu_gb:g} GB kept on each" if local_gpu_gb > 0 else "")
    tp = fit_tp(spec, gpu_gb, max_tp=len(ids))
    dp = max(1, len(ids) // tp)
    used = ids[:tp * dp]
    method_gpus = [ids[-1]] if local_gpu_gb > 0 else None
    print(f"[GPU Plan] uq model   : {spec.label} TP={tp} x DP={dp} on GPUs {','.join(used)} "
          f"(gpu_memory_utilization {spec.gpu_memory_utilization})"
          + (f"; the methods' own models on GPU {ids[-1]} ({local_gpu_gb:g} GB kept)" if local_gpu_gb > 0 else ""))
    return UQGpuPlan(spec=spec, server_gpus=used, tp=tp, dp=dp, method_gpus=method_gpus)


@contextmanager
def serve_uq_model(model: str, *, local_gpu_gb: float = 0.0, agent_server: bool = False) -> Iterator[UQGpuPlan]:
    """The ``vllm/`` uq model *model*'s server on the job's GPUs for the
    ``with`` block (:func:`plan_uq_gpus`), yielding its plan (with its
    manager's ``stopping``); stopped at the end, its GPUs checked free."""
    from reasoner_component.vllm_server import VLLMServerManager

    gpus = plan_uq_gpus(model, local_gpu_gb=local_gpu_gb, agent_server=agent_server)
    manager = VLLMServerManager()
    gpus.stopping = manager.stopping
    try:
        manager.start_on(gpus.spec, gpus.server_gpus, gpus.tp)
        gpus.kv_tokens = manager.kv_tokens()
        yield gpus
    finally:
        manager.release_gpus(gpus.server_gpus)


@contextmanager
def uq_model_server(model: str, tag: str, *, local_gpu_gb: float = 0.0,
                    agent_server: bool = False) -> Iterator[Optional[UQGpuPlan]]:
    """The server of the uq model *model* (a full id) for the ``with``
    block, as every caller needs it (the uq stage, the teacher of stage
    filter, the fact writer): None for an OpenRouter model; at
    ``$UQ_VLLM_API_BASE`` none started, a plan of one copy on no GPU of the
    job; else :func:`serve_uq_model`.  *tag*: the log prefix."""
    from uncertainty_quantification.shared.uq_llm import UQ_API_BASE_ENV, external_server, is_local, local_api_base

    if not is_local(model):
        yield None
        return
    if external_server():
        print(f"{tag} {model} at ${UQ_API_BASE_ENV} ({local_api_base(model)}): no server started")
        yield UQGpuPlan(spec=None, server_gpus=[], tp=0, dp=1, method_gpus=None)
        return
    with serve_uq_model(model, local_gpu_gb=local_gpu_gb, agent_server=agent_server) as gpus:
        yield gpus


def gpu_names(ids: List[str]) -> List[str]:
    """The model names of the GPUs *ids* (``nvidia-smi``; empty without it)."""
    if not ids:
        return []
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", ",".join(ids)],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001 - no nvidia-smi
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def offload_retriever(retriever) -> None:
    """Free the retriever's GPU memory: move its encoder model off the GPU
    and drop it, and drop its dense index's vectors from the GPU
    (``GpuFlatIndex``), so the GPUs are free even while something still
    refers to the retriever (e.g. the frames of an exception).

    Accelerate's device_map hooks can prevent gc from freeing GPU tensors
    even after all Python refs are gone; ``.cpu()`` forces the move and
    ``remove_hook_from_submodules`` detaches dispatch hooks.

    A dense retriever's batching threads (its query encoder's and index
    search's: ``searcher_component.shared.batched_search``) are closed
    first, once the searches already submitted are done.
    """
    for worker in (getattr(retriever, "_query_encode", None), getattr(retriever, "_index_search", None)):
        if worker is not None:
            worker.close()
    searched = getattr(getattr(retriever, "_index_search", None), "index", None)
    if hasattr(searched, "release"):
        searched.release()
    _enc = getattr(retriever, "encoder", None) if retriever is not None else None
    if _enc is not None and hasattr(_enc, "model"):
        try:
            from accelerate.hooks import remove_hook_from_submodules
            remove_hook_from_submodules(_enc.model)
        except Exception:
            pass
        _enc.model.cpu()
        del _enc.model


def offload_reranker(reranker) -> None:
    """Free the GPU memory of a reranker that runs in this process (its
    ``_model``: rankllama, monot5, a local rank1): move it off the GPU and
    drop it, as :func:`offload_retriever`.  Others (None, a server's or an
    API's client) hold none."""
    model = getattr(reranker, "_model", None)
    if model is None or not hasattr(model, "cpu"):
        return
    model.cpu()
    reranker._model = None


def release_gpus(vllm_manager, stage_gpus: List[str], visible_before: Optional[str]) -> None:
    """Return the GPU memory to CUDA, restore ``CUDA_VISIBLE_DEVICES`` as it
    was before :func:`plan_generate`, then stop the vLLM servers and
    check every GPU of the stage (*stage_gpus*, real ids) is free (the next stage, e.g. a vLLM-served uq
    model, sees the GPUs as the run started with them).

    The caller drops every reference to a GPU-resident object (agent,
    search tool, retriever, rerankers) first, so gc can collect them.
    """
    import gc
    gc.collect()
    _restore_visible(visible_before)
    if not stage_gpus:
        # CPU machine: no GPU memory to return, no vLLM server was started.
        return
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Kill vLLM servers, orphan processes, and verify GPUs are free
    if vllm_manager is not None:
        vllm_manager.release_gpus(stage_gpus)
