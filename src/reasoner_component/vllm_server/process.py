"""Running vLLM servers: the processes, the GPUs they get, their cleanup.

``VLLMServer``         one ``vllm`` process for a ``ServerSpec``
``VLLMServerManager``  the servers of a pipeline run: GPU split, start, stop,
                       GPU release for the next stage
``serve``              one server for the length of a ``with`` block

TP is fitted to the GPU memory (``fit_tp``); a pipeline run's agent server
runs one copy per TP group of the GPUs the other servers leave (vLLM data
parallel, one port), the retriever on one of its GPUs or on a GPU of its
own (``plan_layout``, ``VLLMServerManager.start``).  The command line and
environment of a server come from ``server_command`` / ``server_env``.

GPU numbering: the pipeline counts GPUs 0..n-1 as this process sees them (as
torch does); ``CUDA_VISIBLE_DEVICES`` of a server and ``nvidia-smi -i`` take
the ids those positions stand for (``gpu_ids``).
"""

from __future__ import annotations

import atexit
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .registry import DOWNLOAD_DIR, HF_HOME, LOG_DIR, MODELS_DIR, ServerSpec, VLLMServerError

# Headroom on top of the weights for the KV cache, activations and CUDA graphs.
_TP_MEM_SAFETY = 1.2

#: The least headroom (GB per copy, on top of the weights) of an agent
#: server: its KV cache serves the generate stage's threads, each with a long
#: context (``_fits``; the headroom is the larger of this and the weights
#: times ``_TP_MEM_SAFETY - 1``).
AGENT_MIN_KV_GB = 24.0

#: The least headroom an agent server sharing its GPU with the retriever must
#: keep when it holds no more (``plan_layout`` step 5): the alternative is a
#: dense encoder on the CPU, far slower than a smaller KV cache.
SHARED_MIN_KV_GB = 8.0

#: The share of a GPU the agent server and the retriever take together when
#: they share it: the server's ``gpu_memory_utilization`` is this minus the
#: retriever's share.  Measured 2026-12-04 (H100, gpt-oss-20b at 0.71 + the
#: qwen3_emb_4b encoder): 78.8 of 93.6 GB used, the server at 0.73.
SHARED_GPU_SHARE = 0.95

#: The largest agent (weights, GB) that gives up a GPU to the retriever and
#: its dense index when the index does not fit beside the agent
#: (``plan_layout`` step 2): a small agent's copies search often, a large
#: one is held back by its KV cache.  Measured 2026-12-06 (2x H100, vLLM
#: 0.34, TRQA wiki2, 61 GB index): gpt-oss-20b (13 GB) sends ~3.5 searches/s
#: per copy, FAISS on 16 CPU threads serves 8.6/s, on a GPU 100-150/s; one
#: copy + the retriever's GPU beat two copies + FAISS on the CPU (128
#: queries: 9.6 vs 11.1 min).  GLM-4.7-Flash (60 GB) sent ~0.9/s.
RETRIEVER_GPU_AGENT_MAX_GB = 20.0


def visible_gpus() -> List[str]:
    """The GPU ids this process may use: ``$CUDA_VISIBLE_DEVICES`` when it is
    set, else every GPU ``nvidia-smi -L`` lists (none when it fails)."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g.strip() for g in env.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    return [str(i) for i in range(sum(line.startswith("GPU ") for line in out.splitlines()))]


def gpu_ids(positions: Iterable[int]) -> List[str]:
    """The GPU ids (``CUDA_VISIBLE_DEVICES`` / ``nvidia-smi -i`` values) of
    the GPU *positions* this process counts from 0: with
    ``CUDA_VISIBLE_DEVICES=2,3`` position 0 is GPU ``"2"``.  A position past
    the visible GPUs (or none visible) stands for itself."""
    visible = visible_gpus()
    return [visible[p] if p < len(visible) else str(p) for p in positions]


def per_gpu_gb() -> Optional[float]:
    """The memory of the first visible GPU in GB, None when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits",
                              "-i", gpu_ids([0])[0]],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().split("\n")[0]) / 1024
    except Exception:  # noqa: BLE001 - no GPU, no driver, unexpected output
        return None


def _fits(spec: ServerSpec, tp: int, gpu_gb: float, *, min_kv_gb: Optional[float] = None) -> bool:
    """Whether *tp* GPUs of *gpu_gb* hold *spec*'s weights with headroom at
    its ``gpu_memory_utilization`` (*spec* has ``model_gb``): the weights
    times ``_TP_MEM_SAFETY``, for an agent at least :data:`AGENT_MIN_KV_GB`
    more, with ``context_kv_gb`` at least that and ``overhead_gb`` per GPU
    more; *min_kv_gb* instead when given."""
    return tp * gpu_gb * spec.gpu_memory_utilization >= spec.model_gb + _headroom(spec, tp, min_kv_gb)


def _headroom(spec: ServerSpec, tp: int, min_kv_gb: Optional[float] = None) -> float:
    """The GB *spec*'s server at TP *tp* needs on top of its weights (:func:`_fits`)."""
    if min_kv_gb is not None:
        return min_kv_gb
    headroom = spec.model_gb * (_TP_MEM_SAFETY - 1)
    if spec.context_kv_gb is not None:
        headroom = max(headroom, spec.context_kv_gb + tp * spec.overhead_gb)
    return max(headroom, AGENT_MIN_KV_GB) if spec.role == "agent" else headroom


def fitting_tp(spec: ServerSpec, gpu_gb: Optional[float], *, max_tp: int,
               min_kv_gb: Optional[float] = None) -> Optional[int]:
    """The smallest TP in ``spec.allowed_tp`` (at most *max_tp*) whose GPUs
    hold the weights with headroom (:func:`_fits`); None when none does, or
    without ``spec.model_gb`` or *gpu_gb*."""
    if spec.model_gb is None or gpu_gb is None:
        return None
    return next((t for t in sorted(spec.allowed_tp)
                 if 1 <= t <= max_tp and _fits(spec, t, gpu_gb, min_kv_gb=min_kv_gb)), None)


def fit_tp(spec: ServerSpec, gpu_gb: Optional[float], *, max_tp: int) -> int:
    """The smallest TP in ``spec.allowed_tp`` (at most *max_tp*) whose GPUs
    hold the weights with headroom (:func:`fitting_tp`).  Without
    ``spec.model_gb`` or *gpu_gb*, the allowed TP nearest ``spec.tp_size``;
    when none fits, the largest allowed (printed: may not fit)."""
    allowed = sorted(t for t in spec.allowed_tp if t >= 1)
    capped = [t for t in allowed if t <= max_tp]

    if spec.model_gb is None or gpu_gb is None:
        tp = min(capped, key=lambda t: abs(t - spec.tp_size)) if capped else spec.tp_size
        reason = "static default" if spec.model_gb is None else "GPU memory unknown"
        print(f"[vLLM] {spec.label}: TP={tp} ({reason})")
        return tp

    usable = gpu_gb * spec.gpu_memory_utilization
    tp = fitting_tp(spec, gpu_gb, max_tp=max_tp)
    if tp is None:
        tp = capped[-1] if capped else allowed[0]
        need = spec.model_gb + _headroom(spec, tp)
        print(f"[vLLM] {spec.label}: needs ~{need:.0f} GB, a GPU has {usable:.0f} GB usable: TP={tp} (may not fit)")
    else:
        print(f"[vLLM] {spec.label}: ~{spec.model_gb:.0f} GB weights, {usable:.0f} GB usable per GPU: TP={tp}")
    return tp


@dataclass
class GPULayout:
    """Where a pipeline run's servers and retriever go (:func:`plan_layout`).

    GPUs are positions (0..n-1 as this process counts them: ``gpu_ids``)."""
    servers: List[Tuple[ServerSpec, int, int]]   # (spec, TP, DP), the agent's first: the leftmost GPUs
    free: List[int]                              # the GPUs no server uses
    shared: Optional[int] = None                 # the agent GPU kept partly free for the retriever
    agent_reused: bool = False                   # the agent's server was already running (VLLMServer.reused)
    index_gpu: bool = False                      # the shared GPU also holds the dense index (plan_layout step 1)

    @property
    def retriever_gpu(self) -> Optional[int]:
        """The retriever's GPU: the first free one, else the shared agent
        GPU; None: the CPU."""
        return self.free[0] if self.free else self.shared

    @property
    def agent_copies(self) -> int:
        """The agent server's copies (DP); 0 without a local agent server."""
        return next((dp for spec, _tp, dp in self.servers if spec.role == "agent"), 0)


def plan_layout(specs: Sequence[ServerSpec], total_gpus: int, gpu_gb: Optional[float], *,
                agent_tp: Optional[int] = None, agent_dp: Optional[int] = None,
                retriever_gb: float = 0.0, index_gb: float = 0.0) -> GPULayout:
    """The GPUs of the servers *specs* and of the retriever (*retriever_gb*
    of GPU memory; 0: it needs no GPU; *index_gb* more for its dense index's
    vectors when they may go on its GPU, 0: they stay on the CPU).

    The other servers (rerankers) get their fitted TP first.  The agent's
    server (role ``agent``) takes the GPUs left, TP *agent_tp* (default: the
    smallest that holds the weights) and *agent_dp* copies (default: as many
    as fit), and

    puts the retriever, in this order of preference,

    1. on its last GPU, shared, when the weights still fit with their usual
       headroom (:func:`_fits`) and *retriever_gb* kept free on every GPU
       (vLLM data parallel gives every copy the same
       ``gpu_memory_utilization``: :data:`SHARED_GPU_SHARE` minus the
       retriever's share, at most the server's own); with the index too
       (*index_gb* more, ``index_gpu``) when that still fits, e.g. the 1 GB
       BrowseComp-Plus index beside gpt-oss-20b;
    2. on a GPU of its own with the index (*index_gb* > 0) when the index
       did not fit beside the agent in 1 but fits that GPU, the agent is
       small (``model_gb`` at most :data:`RETRIEVER_GPU_AGENT_MAX_GB`), there
       are several GPUs and *agent_dp* is not set, e.g. gpt-oss-20b with the
       61 GB TRQA wiki index on 2+ H100s: FAISS on the CPU cannot keep up
       with several copies;
    3. on its last GPU, shared, as in 1 without the index (FAISS on the CPU);
    4. on a GPU of its own when there are several and the weights fit on the
       others (also when the GPU size is unknown);
    5. on its last GPU, shared, when the weights and :data:`SHARED_MIN_KV_GB`
       of KV cache fit (e.g. a 60 GB model on one 94 GB GPU);
    6. on the CPU otherwise (slow for a dense encoder).

    Raises when no TP of the GPUs left holds the agent's weights with
    :data:`SHARED_MIN_KV_GB` (GPU size and ``model_gb`` known, no
    *agent_tp*): such a server would not start.

    A layout that leaves a GPU free (an explicit one, or TP not dividing the
    GPUs) gives it to the retriever, the agent then at its full memory.
    """
    others = [s for s in specs if s.role != "agent"]
    agents = [s for s in specs if s.role == "agent"]
    if len(agents) > 1:
        raise VLLMServerError(f"one agent server per run, got {', '.join(s.label for s in agents)}")
    rest = [(s, fit_tp(s, gpu_gb, max_tp=max(1, total_gpus)), 1) for s in others]
    left = total_gpus - sum(tp for _s, tp, _dp in rest)

    def layout(agent_server: Optional[Tuple[ServerSpec, int, int]], shared: bool) -> GPULayout:
        servers = ([agent_server] if agent_server else []) + rest
        used = sum(tp * dp for _s, tp, dp in servers)
        if used > total_gpus:
            wanted = "\n".join(f"  - {s.label}: TP={tp} x DP={dp} on port {s.port}" for s, tp, dp in servers)
            raise VLLMServerError(
                f"the vLLM servers need {used} GPUs, {total_gpus} are available:\n{wanted}\n"
                "Use a node with larger GPUs, set --agent-tp / --agent-dp, run the agent on the API "
                "(--agent-backend api), or drop the vLLM reranker (--post-retrieval-reranker null).")
        agent_gpus = agent_server[1] * agent_server[2] if agent_server else 0
        return GPULayout(servers=servers, free=list(range(used, total_gpus)),
                         shared=agent_gpus - 1 if shared else None)

    if not agents:
        return layout(None, shared=False)
    agent = agents[0]
    if agent_tp is not None and agent_tp not in agent.allowed_tp:
        raise VLLMServerError(f"--agent-tp {agent_tp}: {agent.label} allows TP "
                              f"{', '.join(map(str, agent.allowed_tp))} (its attention heads)")

    def shared(min_kv_gb: Optional[float], kept_gb: float = retriever_gb
               ) -> Optional[Tuple[GPULayout, Tuple[int, int], List[str]]]:
        """The agent on every GPU left, the retriever (*kept_gb*) sharing its
        last one: the layout, its (TP, DP) and the lines to print when it is
        chosen; None when the weights do not fit so (:func:`_fits`)."""
        if not (retriever_gb > 0 and gpu_gb and left >= 1 and agent.model_gb is not None):
            return None
        util = round(min(agent.gpu_memory_utilization, SHARED_GPU_SHARE - kept_gb / gpu_gb), 2)
        if util <= 0:
            return None
        lowered = replace(agent, gpu_memory_utilization=util)
        if agent_tp is not None:
            tp = agent_tp if _fits(lowered, agent_tp, gpu_gb, min_kv_gb=min_kv_gb) else None
        else:
            tp = fitting_tp(lowered, gpu_gb, max_tp=left, min_kv_gb=min_kv_gb)
        if tp is None:
            return None
        dp = agent_dp or max(1, left // tp)
        if tp * dp < left:
            # A GPU left over (an explicit layout, or TP not dividing the
            # GPUs): the retriever there, the agent at full memory.
            return (layout((agent, tp, dp), shared=False), (tp, dp),
                    [f"[vLLM] {agent.label}: TP={tp} x DP={dp}, the retriever on a GPU left free"])
        kv = f", at least {min_kv_gb:.0f} GB KV cache per copy" if min_kv_gb is not None else ""
        lines = [f"[vLLM] {agent.label}: ~{agent.model_gb:.0f} GB weights, {gpu_gb * util:.0f} GB "
                 f"usable per GPU (gpu_memory_utilization {util}, {kept_gb:.0f} GB kept for the "
                 f"retriever{kv}): TP={tp} x DP={dp}"]
        if min_kv_gb is not None:
            kv_gb = tp * gpu_gb * util - agent.model_gb
            # More GPUs help only an agent that can spread over them (gpt-oss-20b has TP 1 only).
            wider = any(t > tp and _fits(lowered, t, gpu_gb) for t in agent.allowed_tp)
            lines.append(f"[vLLM] WARNING: {agent.label} keeps only ~{kv_gb:.0f} GB of KV cache per copy for "
                         f"the generate threads' long contexts: "
                         + (f"a job with more GPUs gives it {AGENT_MIN_KV_GB:.0f} GB or more" if wider else
                            "fewer threads per copy; only larger GPUs give it more"))
        return layout((lowered, tp, dp), shared=True), (tp, dp), lines

    def chosen(found: Tuple[GPULayout, Tuple[int, int], List[str]]) -> GPULayout:
        for line in found[2]:
            print(line)
        return found[0]

    # 1. Shared, the weights with their usual headroom; the index on the
    # GPU too when that keeps the same copies (TP x DP): a faster search is
    # not worth fewer agent copies.
    plain = shared(None)
    if index_gb > 0 and plain is not None and plain[0].shared is not None:
        with_index = shared(None, retriever_gb + index_gb)
        if with_index is not None and with_index[0].shared is not None and with_index[1] == plain[1]:
            with_index[0].index_gpu = True
            return chosen(with_index)
    # 2. A small agent: a GPU of its own for the retriever and the index,
    # the copies on the others.
    if (index_gb > 0 and retriever_gb > 0 and left > 1 and agent_dp is None and gpu_gb
            and agent.model_gb is not None and agent.model_gb <= RETRIEVER_GPU_AGENT_MAX_GB
            and retriever_gb + index_gb <= gpu_gb * SHARED_GPU_SHARE):
        budget = left - 1
        if agent_tp is not None:
            tp = agent_tp if agent_tp <= budget and _fits(agent, agent_tp, gpu_gb) else None
        else:
            tp = fitting_tp(agent, gpu_gb, max_tp=budget)
        if tp is not None:
            dp = max(1, budget // tp)
            print(f"[vLLM] {agent.label}: TP={tp} x DP={dp}, the retriever and its {index_gb:.0f} GB index on "
                  f"a GPU of their own (FAISS on the CPU would hold back the copies)")
            return layout((agent, tp, dp), shared=False)
    # 3. Shared, FAISS on the CPU.
    if plain is not None:
        return chosen(plain)
    if (agent_tp is None and gpu_gb and agent.model_gb is not None
            and fitting_tp(agent, gpu_gb, max_tp=left, min_kv_gb=SHARED_MIN_KV_GB) is None):
        raise VLLMServerError(
            f"{agent.label}: ~{agent.model_gb + SHARED_MIN_KV_GB:.0f} GB needed (weights + the least "
            f"KV cache), "
            f"the {left} GPU(s) of {gpu_gb:.0f} GB left for it hold too little at TP "
            f"{', '.join(str(t) for t in sorted(agent.allowed_tp) if t <= max(1, left)) or '-'}. "
            "Use a node with more or larger GPUs, run the agent on the API (--agent-backend api), "
            "or force a layout with --agent-tp.")

    # 4. A GPU of its own for the retriever, the weights on the others.
    if retriever_gb > 0 and left > 1:
        budget = left - 1
        if agent_tp is not None:
            tp = agent_tp if agent_tp <= budget else None
        elif gpu_gb and agent.model_gb is not None:
            tp = fitting_tp(agent, gpu_gb, max_tp=budget)
        else:
            tp = fit_tp(agent, gpu_gb, max_tp=budget)
        if tp is not None:
            dp = agent_dp or max(1, budget // tp)
            print(f"[vLLM] {agent.label}: TP={tp} x DP={dp}, the retriever on a GPU of its own")
            return layout((agent, tp, dp), shared=False)

    # 5. Shared, the weights with a smaller KV cache.
    small = shared(SHARED_MIN_KV_GB)
    if small is not None:
        return chosen(small)

    # 6. The agent on every GPU left: the retriever on the CPU.
    if retriever_gb > 0:
        cause = ("--agent-tp takes every GPU" if agent_tp is not None
                 else "the weights need every GPU" if gpu_gb else "the GPU memory is unknown")
        print(f"[vLLM] {agent.label}: {cause}: the retriever on the CPU")
    tp = agent_tp or fit_tp(agent, gpu_gb, max_tp=max(1, left))
    dp = agent_dp or max(1, left // tp)
    return layout((agent, tp, dp), shared=False)


def served_weights(model: str) -> str:
    """What a server of *model* loads (its ``--model``, the ``root`` of its
    ``/models`` entry): the pre-staged weights directory of *model* when it
    has one, else *model*."""
    local = MODELS_DIR / model.replace("/", "--")
    if local.is_dir() and any(local.glob("*.safetensors")):
        return str(local)
    return model


def server_command(spec: ServerSpec, tp_size: int, dp_size: int = 1) -> List[str]:
    """The command line of *spec*'s server at TP *tp_size*, *dp_size* copies
    (vLLM data parallel: one port, the requests spread over the copies)."""
    weights = served_weights(spec.model)
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", weights, "--port", str(spec.port)]
    if spec.served_name:
        cmd += ["--served-model-name", spec.served_name]
    elif weights != spec.model:
        # Clients ask for the HF name, not the staged path.
        cmd += ["--served-model-name", spec.model]
    cmd += [
        "--tensor-parallel-size", str(tp_size),
        *(["--data-parallel-size", str(dp_size)] if dp_size > 1 else []),
        "--download-dir", DOWNLOAD_DIR,
        "--trust-remote-code",
        "--gpu-memory-utilization", str(spec.gpu_memory_utilization),
    ]
    if spec.max_model_len is not None:
        cmd += ["--max-model-len", str(spec.max_model_len)]
    if spec.max_num_seqs is not None:
        cmd += ["--max-num-seqs", str(spec.max_num_seqs)]
    if spec.enforce_eager:
        cmd.append("--enforce-eager")
    if spec.dtype:
        cmd += ["--dtype", spec.dtype]
    if spec.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    if spec.lora:
        cmd += ["--enable-lora", "--lora-modules", "=".join(spec.lora)]
        if spec.max_lora_rank is not None:
            cmd += ["--max-lora-rank", str(spec.max_lora_rank)]
    if spec.tool_parser:
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", spec.tool_parser]
        if spec.tool_strict_level:
            cmd += ["--tool-strict-level", spec.tool_strict_level]
    if spec.reasoning_parser:
        cmd += ["--reasoning-parser", spec.reasoning_parser]
    cmd += spec.extra_args
    return cmd


def server_env(gpus: Sequence[str], extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The environment of a server on *gpus*, with *extra* variables (e.g.
    ``VLLM_SYSTEM_START_DATE``: the date gpt-oss's prompt states)."""
    env = os.environ.copy()
    env.update(extra or {})
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    env["HF_HOME"] = HF_HOME
    # The engine needs /dev/shm for multiprocessing; containers with a few
    # GB of it crash silently.
    try:
        shm = os.statvfs("/dev/shm")
        small_shm = shm.f_frsize * shm.f_blocks / 1024 ** 3 < 8
    except OSError:
        small_shm = False
    if small_shm:
        print("[vLLM] WARNING: /dev/shm is under 8 GB; the vLLM engine may crash (enlarge it)")
    return env


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def served_models(api_base: str) -> List[Dict[str, Any]]:
    """The ``/models`` entries of the server at *api_base*; empty when nothing
    answers there as one."""
    try:
        with urllib.request.urlopen(f"{api_base.rstrip('/')}/models", timeout=5) as reply:
            return json.load(reply).get("data") or []
    except Exception:  # noqa: BLE001 - not a vLLM server
        return []


#: Set to 1 to use a server of the model already on its port (one you
#: started, ``python -m reasoner_component.vllm_server serve``) instead of
#: stopping at a taken port (:meth:`VLLMServer.start`).
REUSE_ENV = "DRA_REUSE_VLLM"


def reuse_allowed() -> bool:
    """Whether ``$DRA_REUSE_VLLM`` asks to use a server already running."""
    return os.environ.get(REUSE_ENV, "").strip() == "1"


class VLLMServer:
    """One vLLM server process: *spec* on *gpus*, TP *tp_size* (default:
    their number), one copy per TP group of them (data parallel).

    ``start`` raises when the spec's port is taken (another job on the node,
    a server left running) or when its GPUs lack the free memory the server
    asks for.  With ``DRA_REUSE_VLLM=1`` a server of the model already on the
    port is used instead (with a warning: its GPUs and settings are not this
    run's).  ``stop`` leaves a reused server running.
    """

    def __init__(self, spec: ServerSpec, gpus: Sequence[int | str], tp_size: Optional[int] = None,
                 env: Optional[Dict[str, str]] = None):
        self.spec = spec
        self.gpus = [str(g) for g in gpus]
        self.env = dict(env or {})
        # A server already on the port was used, not started (start).
        self.reused = False
        self.tp = tp_size or max(1, len(self.gpus))
        if self.gpus and len(self.gpus) % self.tp:
            raise VLLMServerError(f"{spec.label}: {len(self.gpus)} GPUs are not a multiple of TP={self.tp}")
        self.dp = max(1, len(self.gpus) // self.tp)
        self._proc: Optional[subprocess.Popen] = None
        self._log = None
        # The open lock file of this server's port (_take_port_lock); None: not held.
        self._lock_fd: Optional[int] = None
        # The process group of the server this object started (its own
        # session: the server's PID), kept after stop; None: it started none.
        self.group: Optional[int] = None

    @property
    def log_path(self) -> Path:
        job = os.environ.get("SLURM_JOB_ID")
        return LOG_DIR / (f"vllm_{self.spec.port}_job{job}.log" if job else f"vllm_{self.spec.port}.log")

    def kv_cache_tokens(self) -> Optional[int]:
        """The KV cache of one copy in tokens, as the server logged it
        (:func:`kv_cache_tokens_in`); None for a server this object did not
        start or a log without the line."""
        if self.group is None:
            return None
        try:
            return kv_cache_tokens_in(self.log_path.read_text(errors="replace"))
        except OSError:
            return None

    def start(self) -> None:
        self._take_port_lock()
        try:
            self._start()
        except BaseException:
            self._release_port_lock()
            raise
        if self.reused:
            self._release_port_lock()

    def _take_port_lock(self) -> None:
        """Hold a lock on this server's port (a file next to its log) until
        :meth:`stop`: a second run of the job starting a server on the same
        port stops at once, also before the first one has bound the port
        (seen 2026-12-06: two runs 19 s apart both started GLM-4.7-Flash on
        the same GPUs, the second with almost no KV cache).  With
        ``DRA_REUSE_VLLM=1`` a held lock is not an error: the port checks
        decide (:meth:`_start`)."""
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = self.log_path.with_suffix(".lock")
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            if reuse_allowed():
                return
            raise VLLMServerError(
                f"{self.spec.label}: another run of this job is starting or running a server on port "
                f"{self.spec.port} (lock {path} held). Wait for it to end, or stop it.")
        self._lock_fd = fd

    def _release_port_lock(self) -> None:
        fd, self._lock_fd = self._lock_fd, None
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _start(self) -> None:
        spec = self.spec
        if port_in_use(spec.port):
            names = [m.get("id") for m in served_models(spec.api_base)]
            if not reuse_allowed() or spec.name not in names:
                raise VLLMServerError(
                    f"port {spec.port} for {spec.label} is taken by a process this run did not start "
                    f"(serving {names or 'no vLLM model'}): another job on this node, or a server left running. "
                    f"Stop it" + (f", or set {REUSE_ENV}=1 to use it" if spec.name in names else "") + ".")
            print(f"[vLLM] WARNING: {spec.label} is already served on port {spec.port} by a process this run "
                  f"did not start ({REUSE_ENV}=1): using it as it is, on its own GPUs and settings, and leaving "
                  f"it running.")
            self.reused = True
            return
        if not self.gpus:
            raise VLLMServerError(f"{spec.label} needs at least one GPU")
        _check_free_memory(spec, self.gpus)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[vLLM] Launching {spec.label} on GPUs {self.gpus}, port {spec.port} (log: {self.log_path})")
        self._log = open(self.log_path, "w")
        self._proc = subprocess.Popen(
            server_command(spec, self.tp, self.dp), stdout=self._log, stderr=subprocess.STDOUT,
            env=server_env(self.gpus, self.env),
            start_new_session=True,  # own process group: stop() kills vLLM's workers too
        )
        self.group = self._proc.pid

    def wait_healthy(self, timeout: float = 900) -> None:
        """Wait for ``/health``; raises when the process dies or *timeout* passes."""
        url = f"http://127.0.0.1:{self.spec.port}/health"
        start, interval = time.time(), 2.0
        while time.time() - start < timeout:
            if self._proc is not None and self._proc.poll() is not None:
                raise VLLMServerError(f"{self.spec.label} died (exit code {self._proc.returncode}); "
                                      f"end of {self.log_path}:\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(url, timeout=5) as reply:
                    if reply.status == 200:
                        print(f"[vLLM] {self.spec.label} is healthy ({time.time() - start:.0f}s)")
                        return
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(interval)
            interval = min(interval * 1.2, 10.0)
        self.stop()
        raise VLLMServerError(f"{self.spec.label} not healthy after {timeout:.0f}s; see {self.log_path}")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            print(f"[vLLM] Stopping {self.spec.label} (PID {proc.pid})")
            _kill_group(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _kill_group(proc, signal.SIGKILL)
                proc.wait(timeout=5)
        if proc is not None and self.group is not None:
            # Also when the API process was already gone (a failed start):
            # its engine and workers, in its group, can outlive it and keep
            # the GPUs (seen 2026-12-06, GLM-4.7-Flash TP=2: after a failed
            # start, and after a normal stop).
            _kill_group_id(self.group)
        if self._log is not None:
            self._log.close()
            self._log = None
        self._release_port_lock()

    def _log_tail(self, lines: int = 80) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])
        except OSError:
            return "(no log)"


_KV_TOKENS_LINE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")


def kv_cache_tokens_in(log_text: str) -> Optional[int]:
    """The KV cache of one copy in tokens from a vLLM server's log: its
    ``GPU KV cache size: 906,560 tokens`` line (one per data-parallel
    engine: the smallest); None without one."""
    found = [int(m.group(1).replace(",", "")) for m in _KV_TOKENS_LINE.finditer(log_text)]
    return min(found) if found else None


def _kill_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except (ProcessLookupError, OSError):
        proc.send_signal(sig)


#: The managers whose servers SIGTERM stops (:func:`_register_sigterm`).
_SIGTERM_MANAGERS: "weakref.WeakSet[VLLMServerManager]" = weakref.WeakSet()
_SIGTERM_LOCK = threading.Lock()
_SIGTERM_INSTALLED = False


def _register_sigterm(manager: "VLLMServerManager") -> None:
    """Have SIGTERM (SLURM's end of a job: little time left) stop the servers
    of *manager* and of every other manager registered, at once, then end the
    process as Ctrl-C does (the caller's stop path: ``stopping`` is set, so
    the generate stage saves no query its servers' stop made fail).  One
    handler for the process, installed by the first manager from the main
    thread; a handler set before it (not ours) is called after the servers
    stop, else the process exits with 128 + the signal."""
    global _SIGTERM_INSTALLED
    with _SIGTERM_LOCK:
        _SIGTERM_MANAGERS.add(manager)
        if _SIGTERM_INSTALLED or threading.current_thread() is not threading.main_thread():
            return
        previous = signal.getsignal(signal.SIGTERM)

        def on_sigterm(signum, frame):
            for m in list(_SIGTERM_MANAGERS):
                try:
                    m.shutdown()
                except Exception as exc:  # stop the other managers' servers too
                    print(f"[vLLM] SIGTERM: shutdown failed: {exc}", file=sys.stderr)
            if callable(previous):
                previous(signum, frame)
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, on_sigterm)
        _SIGTERM_INSTALLED = True


class VLLMServerManager:
    """The vLLM servers of one pipeline run: they get the leftmost GPUs, the
    retriever one of the agent's or the first one they leave (:func:`plan_layout`).

    Usage::

        manager = VLLMServerManager()
        layout = manager.start(specs, total_gpus=4)   # GPULayout; None: no server needed
        try:
            ...                                            # run the pipeline
        finally:
            manager.shutdown()
    """

    def __init__(self) -> None:
        self._servers: List[VLLMServer] = []
        self._hooked = False
        # Set when a server this manager started is being stopped: a request
        # to it may fail from then on.
        self.stopping = threading.Event()

    def start(self, specs: Iterable[ServerSpec], total_gpus: int, *, agent_tp: Optional[int] = None,
              agent_dp: Optional[int] = None, retriever_gb: float = 0.0, index_gb: float = 0.0,
              env: Optional[Dict[str, str]] = None, wait: bool = True,
              health_timeout: float = 900) -> Optional[GPULayout]:
        """Lay out the servers and the retriever (:func:`plan_layout`), start
        the servers (*env*: more variables of the agent's server) and, with
        *wait*, wait for them (else :meth:`wait_healthy` does); return the
        layout (None when *specs* is empty: no server, every GPU free)."""
        specs = list(specs)
        if not specs:
            print("[vLLM] No vLLM servers needed for this configuration.")
            return None

        plan = plan_layout(specs, total_gpus, per_gpu_gb(), agent_tp=agent_tp, agent_dp=agent_dp,
                           retriever_gb=retriever_gb, index_gb=index_gb)
        servers, offset = [], 0
        for spec, tp, dp in plan.servers:
            servers.append(VLLMServer(spec, gpu_ids(range(offset, offset + tp * dp)), tp_size=tp,
                                      env=env if spec.role == "agent" else None))
            offset += tp * dp
        self._print_plan(servers, plan, total_gpus, retriever_gb)

        self._hook_cleanup()
        for server in servers:
            server.start()
            self._servers.append(server)
        plan.agent_reused = any(server.reused for server in servers if server.spec.role == "agent")
        if wait:
            self.wait_healthy(health_timeout)
        return plan

    def wait_healthy(self, timeout: float = 900) -> None:
        """Wait for every server of the manager (:meth:`VLLMServer.wait_healthy`)."""
        for server in self._servers:
            server.wait_healthy(timeout)

    def kv_tokens(self) -> Optional[int]:
        """The KV cache of one copy of the manager's first server, in tokens
        (:meth:`VLLMServer.kv_cache_tokens`): the uq stage's, which has one."""
        return self._servers[0].kv_cache_tokens() if self._servers else None

    def agent_kv_tokens(self) -> Optional[int]:
        """The KV cache of one copy of the agent's server this manager
        started, in tokens (:meth:`VLLMServer.kv_cache_tokens`); None
        without one or when its log lacks it."""
        return next((server.kv_cache_tokens() for server in self._servers if server.spec.role == "agent"), None)

    def start_on(self, spec: ServerSpec, gpus: Sequence[str], tp: int, *,
                 health_timeout: float = 900) -> VLLMServer:
        """Start *spec*'s server on the GPUs *gpus* (real ids), TP *tp*, one
        copy per TP group of them, and wait for it (a layout planned by the
        caller: the uq stage's ``pipeline.resources.plan_uq_gpus``)."""
        server = VLLMServer(spec, gpus, tp_size=tp)
        print(f"[vLLM] {spec.label}: GPUs {server.gpus} (TP={server.tp} x DP={server.dp}, "
              f"gpu_memory_utilization {spec.gpu_memory_utilization}) — vLLM {vllm_version()}")
        self._hook_cleanup()
        server.start()
        self._servers.append(server)
        server.wait_healthy(health_timeout)
        return server

    def shutdown(self) -> None:
        """Stop every server this manager started."""
        servers, self._servers = self._servers, []
        if any(server.group is not None for server in servers):
            self.stopping.set()
        for server in reversed(servers):
            server.stop()

    def release_gpus(self, ids: Sequence[str], *, timeout: float = 120) -> None:
        """Stop the servers (with what is left of the process group of each
        server this manager started: :meth:`VLLMServer.stop`) and wait until
        the GPUs *ids* (real ids) are free for the next stage.  Nothing this
        manager did not start is killed: a server it reused is left running."""
        started = [s.group for s in self._servers if s.group is not None]
        self.shutdown()
        _free_torch_memory()
        if started:
            # Only after servers of its own: GPUs it started nothing on may
            # hold another server on purpose (the uq stage's uq model).
            _wait_for_free_gpus(list(ids), timeout=timeout)

    def _hook_cleanup(self) -> None:
        if self._hooked:
            return
        self._hooked = True
        atexit.register(self.shutdown)
        _register_sigterm(self)

    @staticmethod
    def _print_plan(servers: List[VLLMServer], plan: GPULayout, total_gpus: int, retriever_gb: float) -> None:
        print(f"\n{'=' * 70}\n[vLLM] GPU allocation ({total_gpus} GPUs) — vLLM {vllm_version()}\n{'=' * 70}")
        for server in servers:
            spec = server.spec
            print(f"  {spec.label}\n    model {spec.model}, port {spec.port}, GPUs {server.gpus} "
                  f"(TP={server.tp} x DP={server.dp}, gpu_memory_utilization {spec.gpu_memory_utilization})")
        gpu = plan.retriever_gpu
        if retriever_gb <= 0:
            where = "no GPU (no encoder)"
        elif gpu is None:
            where = "the CPU"
        else:
            where = f"GPU {gpu_ids([gpu])[0]}" + (
                " (shared with the agent" + (", with its index)" if plan.index_gpu else ")")
                if gpu == plan.shared else "")
        print(f"  Retriever: {where}\n{'=' * 70}\n")


@contextmanager
def serve(spec: ServerSpec, *, health_timeout: float = 900) -> Iterator[str]:
    """Serve *spec* for the ``with`` block and yield its API base.

    One starts on the first visible GPUs (TP fitted to them) and stops when
    the block ends, also on an error.  A taken port stops it, unless
    ``DRA_REUSE_VLLM=1`` asks to use the server of the model found there (left
    running; :meth:`VLLMServer.start`).
    """
    gpus: List[str] = []
    if not port_in_use(spec.port):
        visible = visible_gpus()
        if not visible:
            raise VLLMServerError(f"{spec.label} is served by vLLM and needs a GPU; none is visible")
        gpus = visible[:fit_tp(spec, per_gpu_gb(), max_tp=len(visible))]
    server = VLLMServer(spec, gpus)
    try:
        server.start()
        server.wait_healthy(health_timeout)
        yield spec.api_base
    finally:
        server.stop()


def _kill_group_id(group: int) -> None:
    """SIGKILL what is left of the process group *group* of a server this
    process started (its own session): a vLLM server's engine and workers
    are in its group and hold the GPU memory, and can outlive the API
    process.  This process's own group is never *group* (start_new_session)."""
    if group == os.getpgrp():
        return
    try:
        os.killpg(group, signal.SIGKILL)
        print(f"[vLLM] Killed the rest of process group {group}")
    except (ProcessLookupError, PermissionError):
        pass


def gpu_memory(ids: Sequence[str]) -> List[Tuple[int, int]]:
    """(free, total) MB of each GPU of *ids* (``gpu_ids``)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits",
                          "-i", ",".join(map(str, ids))], capture_output=True, text=True, timeout=10).stdout
    return [tuple(int(x) for x in line.split(",")) for line in out.strip().split("\n")]


def _gpu_holders(ids: Sequence[str]) -> str:
    """The processes using the GPUs *ids*, as ``PID name (MB)`` text."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader,nounits", "-i", ",".join(map(str, ids))],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001 - no nvidia-smi
        return "unknown"
    rows = [[x.strip() for x in line.split(",")] for line in out.strip().split("\n") if line.strip()]
    return "; ".join(f"PID {pid} {name} ({mb} MB)" for pid, name, mb in rows) or "none listed"


def _check_free_memory(spec: ServerSpec, gpus: Sequence[str]) -> None:
    """Raise when a GPU of *gpus* has less free memory than *spec* asks for
    (``gpu_memory_utilization`` of its total): vLLM would fail later with a
    less clear error.  Skipped when nvidia-smi cannot be read."""
    try:
        usage = gpu_memory(gpus)
    except Exception:  # noqa: BLE001 - no nvidia-smi: let vLLM check
        return
    short = [(gpu, free, total) for gpu, (free, total) in zip(gpus, usage)
             if free < spec.gpu_memory_utilization * total]
    if short:
        detail = ", ".join(f"GPU {gpu} {free} MB free of {total} MB" for gpu, free, total in short)
        raise VLLMServerError(
            f"{spec.label} asks for {spec.gpu_memory_utilization:.0%} of each GPU but {detail}; "
            f"held by: {_gpu_holders([g for g, _, _ in short])}. Stop those processes (a vLLM server "
            f"left by an earlier run?) and run again.")


def _free_torch_memory() -> None:
    import gc
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()


def _wait_for_free_gpus(ids: List[str], *, min_free: float = 0.85, timeout: float = 120) -> None:
    """Poll nvidia-smi until every GPU of *ids* (``gpu_ids``) has *min_free*
    of its memory free."""
    if not ids:
        return
    print(f"[vLLM] Waiting for GPUs {ids} to free their memory (need {min_free:.0%} free)...")
    start, last_print = time.time(), 0.0
    while time.time() - start < timeout:
        try:
            usage = gpu_memory(ids)
            if time.time() - last_print >= 10:
                last_print = time.time()
                for gpu, (free, total) in zip(ids, usage):
                    print(f"  GPU {gpu}: {free} MB free of {total} MB")
            if all(free / total >= min_free for free, total in usage):
                print(f"[vLLM] GPUs {ids} free ({time.time() - start:.0f}s)")
                return
        except Exception:  # noqa: BLE001 - nvidia-smi hiccup: try again
            pass
        time.sleep(3)
    # Not an error here: a later stage may need no GPU.  A vLLM server that
    # needs one checks its free memory before it starts (_check_free_memory).
    print(f"[vLLM] WARNING: GPUs {ids} still in use after {timeout:.0f}s, held by: {_gpu_holders(ids)}; "
          f"going on (a later vLLM server on them will refuse to start)")


def vllm_version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("vllm")
    except PackageNotFoundError:
        return "not installed"
