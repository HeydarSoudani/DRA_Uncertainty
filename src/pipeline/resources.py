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
(``--uq-backend vllm``), one per stage, beside what its methods load on a
GPU of their own (the sampling methods' retriever and agent server,
TRACER's embedder).  With an API uq model (and no such method) the uq and
eval stages use no GPU.
"""

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple


#: GPU memory (GB) kept free for the retriever's encoder on the GPU it shares
#: with the agent: qwen3_emb_4b in fp16 (~8 GB weights) with the activations
#: of a long query, the CUDA context and allocator slack.  FAISS lives on the
#: CPU.  Measured 2026-12-04 on an H100 (trqa wiki2, 16 threads, 2k-word
#: queries): 8.2 GB reserved by torch, ~10 GB on the GPU with the context.
RETRIEVER_GPU_GB = 12

#: Retrievers that need no GPU (no encoder model).
CPU_RETRIEVERS = frozenset({"bm25"})

#: The generate stage's query threads with ``--workers 0`` (auto): this many
#: per copy of a local agent server (its copies serve them at once, up to
#: ``AGENT_MAX_NUM_SEQS`` each).  The threads mostly wait for the agent's LLM.
#: Measured 2026-12-05 (1 H100, gpt-oss-20b, trqa wiki2, 64 queries): 32
#: threads 8.2 min, 64 threads 6.8 min; 16 to 32 threads on 32 queries 5.8 to
#: 4.5 min.  0 preemptions and at most 24% of the KV cache in each.
GENERATE_AUTO_WORKERS = 32

#: The same for an API agent (no local server): kept at 16 for the providers'
#: rate limits.
API_AUTO_WORKERS = 16

#: GPU memory (GB) kept free beyond the encoder's when the dense index's
#: vectors go on the retriever's GPU (:func:`index_gpu_gb`): the scores of a
#: batch of queries (8 x the vectors, fp32) and allocator slack.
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
    retriever_gpu: Optional[str]    # the retriever's GPU id; None: the CPU
    gpu_ids: List[str]              # the stage's GPU ids (--gpu-ids, else the visible ones)
    visible_before: Optional[str]   # CUDA_VISIBLE_DEVICES before the plan (None: unset)
    agent_copies: int = 0           # copies of the agent server this run started (0: none or reused)
    server_copies: int = 0          # copies of the agent server serving the run (also a reused one's count)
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


def resolve_workers(requested: int, agent_copies: int = 0) -> int:
    """The generate stage's thread count from ``--workers`` (``0`` = auto:
    :data:`GENERATE_AUTO_WORKERS` per copy of a local agent server,
    :data:`API_AUTO_WORKERS` for an API agent)."""
    if requested < 0:
        raise SystemExit(f"--workers {requested}: must be 0 (auto) or more")
    if requested != 0:
        return requested
    workers = GENERATE_AUTO_WORKERS * agent_copies if agent_copies else API_AUTO_WORKERS
    print(f"Auto-selected {workers} generate threads"
          + (f" ({GENERATE_AUTO_WORKERS} per agent copy x {agent_copies})" if agent_copies else ""))
    return workers


def _parse_gpu_ids(value) -> Optional[List[str]]:
    """``--gpu-ids`` (``"4,5"``, ``4`` or a YAML list) as GPU ids; None when unset."""
    if value is None:
        return None
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    return [str(g).strip() for g in items if str(g).strip()]


def index_gpu_gb(args) -> Optional[float]:
    """The GPU memory (GB) the dense index's vectors take on the retriever's
    GPU, with :data:`FAISS_GPU_SLACK_GB` (searched exactly in fp32:
    ``searcher_component.shared.gpu_flat_index``); None when they stay on
    the CPU: ``faiss_device`` cpu, a retriever without a dense index, or an
    index that is not flat or not built."""
    if getattr(args, "faiss_device", "auto") != "auto" or args.retriever in CPU_RETRIEVERS:
        return None
    from indexing_corpus_dataset.shared.layout import index_path
    path = index_path(args.retriever, args.index_dir, args.corpus_path)
    if not path.name.endswith("_Flat.index") or not path.exists():
        return None
    return path.stat().st_size / 1e9 + FAISS_GPU_SLACK_GB


def faiss_on_gpu(retriever_gpu: Optional[str], index_gb: Optional[float]) -> bool:
    """Whether the dense index's vectors (*index_gb*, :func:`index_gpu_gb`)
    go on *retriever_gpu*, a GPU no agent server uses (an API run, or the
    retriever's own GPU of a vLLM run): when they fit beside the encoder
    (:data:`RETRIEVER_GPU_GB`) in its free memory."""
    if retriever_gpu is None or index_gb is None:
        return False
    from reasoner_component.vllm_server.process import gpu_memory
    try:
        free_mb = gpu_memory([retriever_gpu])[0][0]
    except Exception:  # noqa: BLE001 - no nvidia-smi: keep FAISS on the CPU
        return False
    need_gb = index_gb + RETRIEVER_GPU_GB
    if free_mb / 1e3 < need_gb:
        print(f"[GPU Plan] index      : on the CPU (GPU {retriever_gpu} has {free_mb / 1e3:.0f} GB free, "
              f"{need_gb:.0f} GB needed with the encoder)")
        return False
    return True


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
    """At most *n* threads for this process's BLAS (numpy) and torch's CPU
    ops: its many query threads would otherwise each start a pool of every
    CPU.  FAISS sets its own (``BatchedIndexSearch``)."""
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


def plan_generate(args, vllm_manager, n_queries: int, prompt_date: Optional[str] = None) -> GeneratePlan:
    """Plan the generate stage's GPUs and start its vLLM servers
    (:func:`plan_gpus`), then its query threads: ``workers`` (auto: per
    agent copy, :func:`resolve_workers`), never more than the queries, each
    pinned to a copy of a server this run started (a reused server's copies
    are unknown)."""
    plan = plan_gpus(args, vllm_manager, prompt_date)
    copies = plan.agent_copies
    workers = min(resolve_workers(args.workers, plan.server_copies), n_queries)
    print(f"[Workers] {workers} query thread(s), one agent each, one shared retriever"
          + (f"; thread i on agent copy i mod {copies}" if copies > 1 else ""))
    plan.workers = workers
    plan.session["workers"] = workers
    return plan


def plan_gpus(args, vllm_manager, prompt_date: Optional[str] = None) -> GeneratePlan:
    """Plan the GPUs of a run of the agent (the generate stage; the uq
    stage's sampling methods, which run it again) and start its vLLM servers.

    The stage's GPUs are those of ``--gpu-ids``, else the visible ones.  The
    vLLM servers get the leftmost, the agent's one copy per GPU (TP group;
    ``--agent-tp`` / ``--agent-dp`` to set it); the retriever shares the
    agent's last GPU (:data:`RETRIEVER_GPU_GB` kept for it), gets a GPU of
    its own, or runs on the CPU, in the order of preference of
    ``reasoner_component.vllm_server.process.plan_layout``.  Without a
    local agent server (an API agent) the retriever gets the first GPU
    (an API run needs one GPU).  The dense index's vectors go on the
    retriever's GPU when no agent server uses it and they fit
    (:func:`faiss_on_gpu`), or on the GPU it shares with the agent when
    the plan kept room for them (``plan_layout``); sets ``args.faiss_gpu``.
    An index searched on the CPU gets :func:`faiss_threads` threads
    (``args.faiss_threads``).
    Restricts this process to the retriever's GPU (``CUDA_VISIBLE_DEVICES``;
    :func:`release_gpus` restores it).  ``workers`` is left 0.

    *prompt_date*: the date the gpt-oss prompt states
    (``VLLM_SYSTEM_START_DATE`` of the agent server: the run's, so a resumed
    run's prompts match; ``pipeline.run_config.prompt_date``).
    """
    from reasoner_component import run_servers
    from reasoner_component.vllm_server.process import gpu_ids as ids_of_positions
    from utils.models import resolve_agent_backend

    visible_before = os.environ.get("CUDA_VISIBLE_DEVICES")
    requested = _parse_gpu_ids(args.gpu_ids)
    if requested is not None:
        # Before the count: the stage sees only these GPUs (the vLLM servers'
        # positions are mapped back to these ids).
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(requested)
    total_gpus = count_gpus()
    stage_gpus = ids_of_positions(range(total_gpus))

    agent_backend, agent_slug = resolve_agent_backend(args.agent_model_cli, args.agent_backend)
    print(f"[GPU Plan] GPUs       : {total_gpus}" + (f" (--gpu-ids {','.join(requested)})" if requested else ""))
    if agent_backend == "api":
        print(f"[GPU Plan] agent      : {args.agent_model_cli} → OpenRouter '{agent_slug}' (0 local GPU)")
    else:
        print(f"[GPU Plan] agent      : {args.agent_model_cli} → local vLLM (the leftmost GPUs)")

    if agent_backend == "api" and total_gpus > 1:
        print(f"[GPU Plan] WARNING: an API agent uses one GPU (the retriever's); the other {total_gpus - 1} "
              "stay idle. Ask the job for one GPU (scripts/run_dra_inference.sh).")

    retriever_gb = 0 if args.retriever in CPU_RETRIEVERS else RETRIEVER_GPU_GB
    index_gb = index_gpu_gb(args) if total_gpus else None
    layout = vllm_manager.start(run_servers(args), total_gpus=total_gpus,
                                agent_tp=getattr(args, "agent_tp", None),
                                agent_dp=getattr(args, "agent_dp", None),
                                retriever_gb=retriever_gb if total_gpus else 0,
                                index_gb=index_gb or 0.0,
                                env={"VLLM_SYSTEM_START_DATE": prompt_date} if prompt_date else None)
    shared = False
    args.faiss_gpu = False
    args.faiss_threads = None
    if args.retriever in CPU_RETRIEVERS:
        retriever_gpu = None
        print(f"[GPU Plan] retriever  : {args.retriever} on the CPU (no encoder)")
    else:
        position = layout.retriever_gpu if layout is not None else (0 if total_gpus else None)
        retriever_gpu = ids_of_positions([position])[0] if position is not None else None
        shared_id = ids_of_positions([layout.shared])[0] if layout is not None and layout.shared is not None else None
        started, torch_gpu = _torch_gpu()
        if started and torch_gpu is not None and torch_gpu != retriever_gpu:
            # torch keeps the GPU an earlier stage of this process started
            # CUDA on (e.g. the generate stage's, before the uq stage): the
            # retriever loads there, whatever this plan says.
            print(f"[GPU Plan] WARNING: CUDA already runs in this process on GPU {torch_gpu}: the retriever "
                  f"goes there, not on {retriever_gpu or 'the CPU'}")
            retriever_gpu = torch_gpu
        elif started and torch_gpu is None:
            print("[GPU Plan] WARNING: CUDA already runs in this process on GPUs this plan did not choose: the "
                  "retriever goes on torch's current GPU")
        if retriever_gpu is not None:
            shared = retriever_gpu == shared_id
            # The index on the GPU: shared with the agent, when the plan kept
            # room for it; else when it fits.  Both checked against the GPU's
            # free memory now the servers run (a reused server's is unknown).
            args.faiss_gpu = ((not shared or layout.index_gpu) and faiss_on_gpu(retriever_gpu, index_gb))
            print(f"[GPU Plan] retriever  : {args.retriever} on GPU {retriever_gpu}"
                  + (f", shared with the agent ({RETRIEVER_GPU_GB} GB kept)" if shared else "")
                  + (" (index on the GPU, fp32)" if args.faiss_gpu else " (FAISS on the CPU)")
                  + ", searched in batches")
        else:
            print(f"[GPU Plan] retriever  : {args.retriever} on the CPU "
                  f"({'no GPU on this machine' if not total_gpus else 'the vLLM servers took every GPU'}; "
                  f"slow for a dense encoder)")
    local_server = layout is not None and layout.agent_copies > 0
    cpu_threads = faiss_threads(local_agent_server=local_server)
    if not args.faiss_gpu and args.retriever not in CPU_RETRIEVERS:
        args.faiss_threads = cpu_threads
        print(f"[GPU Plan] FAISS      : {args.faiss_threads} CPU threads of {available_cpus()}")
    limit_cpu_threads(cpu_threads)
    copies = layout.agent_copies if layout is not None else 0
    # Requests are pinned to the copies of a server this run started (a
    # reused server's copies are unknown).
    pinned = copies if layout is not None and not layout.agent_reused else 0

    # ── Restrict this process to the retriever's GPU ──────────────────────
    # The vLLM servers already run with their own CUDA_VISIBLE_DEVICES.
    # (Without effect once CUDA runs in this process: _torch_gpu.)
    global _RESTRICTED_TO
    if retriever_gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = retriever_gpu
    elif total_gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if total_gpus and not _torch_gpu()[0]:
        _RESTRICTED_TO = os.environ["CUDA_VISIBLE_DEVICES"]

    agent = next(((spec, tp, dp) for spec, tp, dp in (layout.servers if layout else []) if spec.role == "agent"),
                 None)
    session = {
        "gpus": gpu_names(stage_gpus),
        "agent_server": None if agent is None else {
            "tp": agent[1], "dp": agent[2], "gpu_memory_utilization": agent[0].gpu_memory_utilization,
            "reused": bool(layout.agent_reused)},
        "retriever": "cpu" if retriever_gpu is None else ("gpu_shared" if shared else "gpu"),
        "faiss": "gpu" if args.faiss_gpu else "cpu",
        "faiss_threads": args.faiss_threads,
    }
    return GeneratePlan(workers=0, retriever_gpu=retriever_gpu, gpu_ids=stage_gpus,
                        visible_before=visible_before, agent_copies=pinned, server_copies=copies,
                        session=session)


@dataclass
class UQGpuPlan:
    """The uq stage's GPUs (:func:`plan_uq_gpus`)."""
    spec: Any                          # the uq model's ServerSpec (its gpu_memory_utilization as planned)
    server_gpus: List[str]             # its server's GPUs (real ids)
    tp: int
    dp: int                            # its copies
    method_gpus: Optional[List[str]]   # the GPUs left to the methods' own models (None: every visible GPU)


def plan_uq_gpus(model: str, *, local_gpu: bool, agent_server: bool) -> UQGpuPlan:
    """The GPUs of the uq stage's server for the ``vllm/`` uq model *model*:

    * *agent_server* (a sampling method runs a ``vllm`` run's agent again):
      the uq model on the fewest GPUs that hold it (one copy), the agent's
      server and the retriever on the others; a job with no GPU left for
      them stops;
    * else *local_gpu* (a method loads a model on a GPU: the sampling
      methods' retriever on an API run, TRACER's embedder): the uq model
      on every GPU (one copy per TP group), each copy keeping
      :data:`RETRIEVER_GPU_GB` free, those models on the last GPU;
    * else: the uq model on every GPU, one copy per TP group.

    Stops when no GPU is visible."""
    from dataclasses import replace

    from reasoner_component.vllm_server.process import SHARED_GPU_SHARE, fit_tp, per_gpu_gb, visible_gpus
    from reasoner_component.vllm_server.registry import require_spec

    spec = require_spec(model)
    ids = visible_gpus()
    if not ids:
        raise SystemExit(f"--uq-backend vllm serves {spec.model} on the job's GPUs: none is visible "
                         "(run the uq stage in a GPU job: scripts/run_dra_inference.sh, or --uq-backend api)")
    gpu_gb = per_gpu_gb()
    if agent_server:
        if len(ids) < 2:
            raise SystemExit(f"a sampling method runs the run's vLLM agent again beside the uq model {spec.model}: "
                             f"each needs GPUs of its own, the job has 1 (ask for 2 or more, or --uq-backend api)")
        # At most every GPU but one (fit_tp says when the weights may not fit so).
        tp = fit_tp(spec, gpu_gb, max_tp=len(ids) - 1)
        print(f"[GPU Plan] uq model   : {spec.label} TP={tp} x DP=1 on GPUs {','.join(ids[:tp])}; "
              f"the agent's server and the retriever on {','.join(ids[tp:])}")
        return UQGpuPlan(spec=spec, server_gpus=ids[:tp], tp=tp, dp=1, method_gpus=ids[tp:])
    if local_gpu and gpu_gb:
        util = round(min(spec.gpu_memory_utilization, SHARED_GPU_SHARE - RETRIEVER_GPU_GB / gpu_gb), 2)
        spec = replace(spec, gpu_memory_utilization=util)
    tp = fit_tp(spec, gpu_gb, max_tp=len(ids))
    dp = max(1, len(ids) // tp)
    used = ids[:tp * dp]
    method_gpus = [ids[-1]] if local_gpu else None
    print(f"[GPU Plan] uq model   : {spec.label} TP={tp} x DP={dp} on GPUs {','.join(used)} "
          f"(gpu_memory_utilization {spec.gpu_memory_utilization})"
          + (f"; the methods' own models on GPU {ids[-1]} ({RETRIEVER_GPU_GB} GB kept)" if local_gpu else ""))
    return UQGpuPlan(spec=spec, server_gpus=used, tp=tp, dp=dp, method_gpus=method_gpus)


@contextmanager
def serve_uq_model(model: str, *, local_gpu: bool = False, agent_server: bool = False) -> Iterator[UQGpuPlan]:
    """The ``vllm/`` uq model *model*'s server on the job's GPUs for the
    ``with`` block (:func:`plan_uq_gpus`), yielding its plan; stopped at
    the end, its GPUs checked free."""
    from reasoner_component.vllm_server import VLLMServerManager

    gpus = plan_uq_gpus(model, local_gpu=local_gpu, agent_server=agent_server)
    manager = VLLMServerManager()
    try:
        manager.start_on(gpus.spec, gpus.server_gpus, gpus.tp)
        yield gpus
    finally:
        manager.release_gpus(gpus.server_gpus)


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
    """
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
    if visible_before is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_before
    if not stage_gpus:
        # CPU machine: no GPU memory to return, no vLLM server was started.
        return
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Kill vLLM servers, orphan processes, and verify GPUs are free
    if vllm_manager is not None:
        vllm_manager.release_gpus(stage_gpus)
