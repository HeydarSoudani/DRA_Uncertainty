"""The vLLM server registry: how every self-hosted model is served.

``ServerSpec`` is one model's server settings; ``SERVERS`` indexes every spec
by the model name a client sends (``server_spec`` / ``require_spec``).  To
serve a new model, add its spec to ``_SPECS``.

Importing this module starts nothing and imports neither ``vllm`` nor ``torch``.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Paths honour the environment first, so SLURM jobs (which don't source
# ~/.bashrc) set them once for this module and the serve scripts alike.
HF_HOME = os.environ.get("HF_HOME", "/projects/0/prjs0834/heydars/.cache/huggingface")
DOWNLOAD_DIR = os.environ.get("HF_HUB_CACHE", os.path.join(HF_HOME, "hub"))
LOG_DIR = Path(os.environ.get("DRA_VLLM_LOG_DIR", "/tmp/vllm_server_logs"))
# Pre-staged weights (for offline nodes): ``<DRA_MODELS_DIR>/<org>--<model>/``.
MODELS_DIR = Path(os.environ.get("DRA_MODELS_DIR", "/projects/0/prjs0834/heydars/DRA_training/models"))

# One port per server: per role (agent, judge, uq: the uq stage starts its
# own server, also beside an agent server for the sampling methods) and per
# reranker model (two rerankers of a run each get their own).
#
# In a SLURM job the ports are a block of the job's own (:func:`job_port`),
# the same in every process of the job (both stages of ``--stage all``, a
# server started by hand with ``python -m reasoner_component.vllm_server
# serve``): two jobs on one node never share a server, nor its log.  The
# block lies in 20000-32767, above sshd's X11 forwarding range (6000-6063)
# and below Linux's ephemeral ports (32768 and up).  Without SLURM, the fixed
# ports (``_FIXED_PORTS``).  A port already taken is an error
# (``process.VLLMServer.start``), unless ``DRA_REUSE_VLLM=1`` asks to use the
# server of this model found there.
_JOB_PORT_FIRST = 20000
_JOB_PORT_END = 32768
PORT_BLOCK = 16

#: Each server's offset in the job's block and its fixed port without SLURM.
_FIXED_PORTS: Dict[str, Tuple[int, int]] = {
    "agent": (0, 6008),
    "judge": (1, 6009),
    "uq": (2, 7010),
    "jhu-clsp/rank1-7b": (3, 8000),
    "rank-r1": (4, 8001),
    "castorini/rank_zephyr_7b_v1_full": (5, 8002),
    "Qwen/Qwen3-8B": (6, 8003),
    "Qwen/Qwen3-Reranker-0.6B": (7, 8004),
    "Qwen/Qwen3-Reranker-4B": (8, 8005),
    "Qwen/Qwen3-Reranker-8B": (9, 8006),
}


def job_port(key: str) -> int:
    """The port of the server *key* (a role, or a reranker's model name):
    in its SLURM job's block (``$SLURM_JOB_ID``), else its fixed port."""
    offset, fixed = _FIXED_PORTS[key]
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdigit():
        return fixed
    blocks = (_JOB_PORT_END - _JOB_PORT_FIRST) // PORT_BLOCK
    return _JOB_PORT_FIRST + (int(job) % blocks) * PORT_BLOCK + offset


AGENT_PORT = job_port("agent")
JUDGE_PORT = job_port("judge")
UQ_PORT = job_port("uq")


def local_api_base(port: int) -> str:
    """The OpenAI-compatible API of a server on this node at *port*."""
    return f"http://127.0.0.1:{port}/v1"


# Where the self-managed agents reach their server by default.
AGENT_API_BASE = local_api_base(AGENT_PORT)


@dataclass(frozen=True)
class ServerSpec:
    """How to serve one model.

    ``model`` is the weights (an HF id or a local path) and the name the
    server registers them under; a LoRA server is asked for its adapter
    alias instead (``name``).  TP is fitted to the GPUs (``fit_tp``) from
    ``model_gb``, the approximate weight footprint, within ``allowed_tp``
    (TP must divide the model's (kv-)head count); without ``model_gb`` it is
    ``tp_size``.
    """

    model: str
    port: int
    role: str                                   # "agent" | "reranker" | "uq" | "judge"
    label: str
    tp_size: int = 1
    model_gb: Optional[float] = None
    allowed_tp: Tuple[int, ...] = (1, 2, 4)
    max_model_len: Optional[int] = 65536
    max_num_seqs: Optional[int] = 64
    gpu_memory_utilization: float = 0.90
    enforce_eager: bool = False
    enable_prefix_caching: bool = False
    dtype: Optional[str] = None
    tool_parser: Optional[str] = None           # --enable-auto-tool-choice --tool-call-parser
    reasoning_parser: Optional[str] = None      # --reasoning-parser: the reply's reasoning apart from its text
    tool_strict_level: Optional[str] = None     # --tool-strict-level: auto | function | parameter (None: the parser's default)
    lora: Optional[Tuple[str, str]] = None      # (alias, adapter): --lora-modules alias=adapter
    # --served-model-name: the name a client sends when it is not ``model``
    # (weights that two servers serve, each under its own name).
    served_name: Optional[str] = None
    max_lora_rank: Optional[int] = None
    extra_args: Tuple[str, ...] = ()
    # An agent's KV cache tokens per generate thread: the auto thread count
    # of a copy is its KV cache (tokens, from the server's log) over this
    # (pipeline.resources.auto_workers); None: scaled by the planned KV
    # cache in GB.  Set for an agent whose contexts were measured to fill
    # the cache at the default thread count.
    kv_tokens_per_thread: Optional[int] = None
    # The KV cache (GB per copy) of one request at ``max_model_len``: vLLM
    # stops at its start with less.  The TP is fitted to hold it with
    # ``overhead_gb`` (process.fitting_tp); None: only the usual headroom.
    context_kv_gb: Optional[float] = None
    # The GB per GPU a server takes beside its weights and KV cache
    # (activations, CUDA graphs); read with ``context_kv_gb`` only.
    overhead_gb: float = 2.0

    @property
    def name(self) -> str:
        """The model name a client sends."""
        return self.lora[0] if self.lora else (self.served_name or self.model)

    @property
    def api_base(self) -> str:
        return local_api_base(self.port)


def _agent(model: str, label: str, extra_args: Tuple[str, ...] = (), **kw) -> ServerSpec:
    """An agent's server.  ``--generation-config vllm``: no sampling default
    of the model's generation_config.json (its top_k, penalties) is added to
    a request, as OpenRouter adds none (the agents send their own sampling
    settings: ``utils.models.AGENT_SAMPLING``); *extra_args* follow."""
    return ServerSpec(model=model, port=AGENT_PORT, role="agent", label=label,
                      extra_args=("--generation-config", "vllm", *extra_args), **kw)


def _belief_dra(model: str, label: str, **kw) -> ServerSpec:
    """The server of the uncertainty-aware agent on the weights *model*
    (the teacher, the base student, a trained checkpoint): a context of
    131072 tokens for every one, so a student runs in the context its
    teacher's trajectories had.  Its training is shorter
    (``shared.max_seq_len`` of experiments/configs/dra_training.yaml: a
    longer SFT conversation is left out, an RL rollout stops there)."""
    from utils.models import BELIEF_DRA_SERVED_PREFIX
    return _agent(model, label, ("--language-model-only",), served_name=f"{BELIEF_DRA_SERVED_PREFIX}{model}",
                  max_model_len=131072, max_num_seqs=AGENT_MAX_NUM_SEQS, enable_prefix_caching=True, **kw)


def _reranker(model: str, label: str, **kw) -> ServerSpec:
    # Its own port: the alias of a LoRA server (the name a client sends), else the model.
    name = kw["lora"][0] if "lora" in kw else model
    return ServerSpec(model=model, port=job_port(name), role="reranker", label=label, **kw)


def _qwen7b_agent(model: str, label: str) -> ServerSpec:
    # Qwen2.5-7B finetunes: 32k native context, 28 heads / 4 kv heads.
    return _agent(model, label, max_model_len=32768, model_gb=16.0, allowed_tp=(1, 2))


def _uq_model(model: str, label: str, extra_args: Tuple[str, ...] = (), **kw) -> ServerSpec:
    """A uq model's server (a uq method on ``vllm``): the same requests as its
    OpenRouter hosts get (``uncertainty_quantification.shared.uq_llm``).
    Tuned for throughput: the uq stage sends many requests at once, and
    every call of a method shares its system prompt.  Paged attention
    reserves nothing for ``max_model_len`` up front.  ``--generation-config
    vllm``: no sampling default of the model's generation_config.json (its
    top_k, penalties) is added to a request, as OpenRouter adds none; text
    only (the vision tower is not loaded); tool calls in Qwen3.5's XML
    format (CRG); *extra_args* follow."""
    kw.setdefault("max_num_seqs", 128)
    return ServerSpec(model=model, port=UQ_PORT, role="uq", label=label, enable_prefix_caching=True,
                      tool_parser="qwen3_coder",
                      extra_args=("--language-model-only", "--generation-config", "vllm", *extra_args), **kw)


_BASE_BELIEF = _uq_model("Qwen/Qwen3.5-4B", "uq model Qwen3.5-4B", max_model_len=65536, dtype="bfloat16",
                         model_gb=9.0, allowed_tp=(1,), context_kv_gb=2.0)


# The search agents' servers serve the generate stage's query threads
# (--workers, auto 32 per copy) at once, each copy of a data-parallel server up
# to AGENT_MAX_NUM_SEQS of them; every step of a query extends its previous
# context, so prefix caching saves re-reading it.
AGENT_MAX_NUM_SEQS = 64

# The agents' servers run with CUDA graphs (no enforce_eager): measured
# 2026-12-05 on an H100 (vLLM 0.24, gpt-oss-20b, one sequence), 295 tokens/s
# with CUDA graphs vs 25 in eager mode, for about 1.5 min more at start.
#
# The agents with both backends (oss, glm: utils.models.AGENT_SAMPLING) send
# the same chat completions requests here as to OpenRouter: their context is
# OpenRouter's (131072 for gpt-oss and GLM-4.7-Flash), and their tool calls
# need a tool parser (gpt-oss: "openai", vLLM's Harmony parser).  GLM also
# needs a reasoning parser: without one vLLM returns its thinking inside the
# text ("...</think>"), where OpenRouter returns it apart (checked 2026-12-05);
# gpt-oss's reasoning is split by vLLM's Harmony path itself.
#
# gpt-oss runs with --tool-strict-level parameter: every tool call is
# generated under a grammar (vLLM's Harmony structural tag), its header
# well formed, its tool one of the request's and its arguments the tool's
# schema.  Without it (the openai parser's default level is auto) gpt-oss
# at temperature 1.0 wrote broken call headers (no <|message|>, calls to
# its trained browser tool "open", calls in the analysis channel), and
# vLLM 0.34 returns those as the reply's text: 8 of 14 browsecomp_plus
# queries ended with such text as their answer (2026-12-07).  The grammar
# masks tokens only: the logprobs returned are the model's raw ones
# (logprobs_mode raw_logprobs).  GLM's parser constrains calls by default
# (level function).

_SPECS: Tuple[ServerSpec, ...] = (
    # ── Agents ────────────────────────────────────────────────────────────────
    _agent("openai/gpt-oss-20b", "GPT-OSS-20B", max_model_len=131072, max_num_seqs=AGENT_MAX_NUM_SEQS,
           enable_prefix_caching=True, model_gb=13.0, allowed_tp=(1,), tool_parser="openai",
           tool_strict_level="parameter",                                  # mxfp4
           # Measured 2026-12-22 (1 A100 40 GB, 421k KV tokens, frames train):
           # 9 threads (47k tokens each) filled the cache and evicted each
           # other's prefixes: ~20 generated tok/s, ~200 while it was under
           # 25% full.  65k: 6 threads there, still 32 on an H100 (2M+ tokens).
           kv_tokens_per_thread=65_000),
    _agent("openai/gpt-oss-120b", "GPT-OSS-120B", tp_size=2, max_model_len=131072,
           max_num_seqs=AGENT_MAX_NUM_SEQS, enable_prefix_caching=True,
           model_gb=63.0, tool_parser="openai", tool_strict_level="parameter"),   # mxfp4 MoE
    _agent("zai-org/GLM-4.7-Flash", "GLM-4.7-Flash", max_model_len=131072, max_num_seqs=AGENT_MAX_NUM_SEQS,
           enable_prefix_caching=True, model_gb=60.0, tool_parser="glm47",
           reasoning_parser="glm47",                                       # 20 heads: TP | 20
           # Measured 2026-12-06 (2 H100, TP 2, 906k KV tokens, trqa wiki2):
           # 32 threads filled the cache (requests ~47k tokens each, ~130
           # tok/s), 16 threads ran at ~450 tok/s: 16 at TP 2, 9 at TP 1.
           kv_tokens_per_thread=55_000),
    _agent("Alibaba-NLP/Tongyi-DeepResearch-30B-A3B", "Tongyi-DeepResearch-30B", tp_size=2,
           max_model_len=131072, max_num_seqs=AGENT_MAX_NUM_SEQS, enable_prefix_caching=True,
           model_gb=61.0, tool_parser="hermes"),                           # MoE, kv_heads=4
    # The uncertainty-aware agent (belief_dra) on its base LLMs, which are uq
    # models too (below): served under a name of the agent's own
    # (utils.models.agent_server_model).  Their uq specs' sizes; text only;
    # no reasoning parser (the agent splits the reply's thinking itself) and
    # no speculative decoding (the token logprobs stay the model's).
    _belief_dra("Qwen/Qwen3.8-27B-FP8", "belief DRA Qwen3.8-27B-FP8", model_gb=30.0, allowed_tp=(1, 2, 4)),
    _belief_dra("Qwen/Qwen3.5-9B", "belief DRA Qwen3.5-9B", dtype="bfloat16", model_gb=19.0, allowed_tp=(1, 2)),
    _agent("openbmb/AgentCPM-Report", "AgentCPM-Report", model_gb=16.0, allowed_tp=(1, 2)),
    # The original's context budget: 128000 tokens (prompt and one call's
    # 16384), within the model's 262144.
    _agent("openbmb/AgentCPM-Explore", "AgentCPM-Explore", max_model_len=131072,
           model_gb=16.0, allowed_tp=(1, 2)),
    _agent("rl-research/DR-Tulu-8B", "DR-Tulu-8B", model_gb=16.0, allowed_tp=(1, 2)),
    # WebWeaver: FP8, the precision of its OpenRouter hosts; 16 heads / 2 kv
    # heads, text only.  Its conversations stay under 131072 tokens (the
    # planner stops past 84000 and writes up to 40000 per call; the writer
    # 100000 and 30000).
    _agent("Qwen/Qwen3.6-35B-A3B-FP8", "Qwen3.6-35B-A3B-FP8", max_model_len=131072,
           max_num_seqs=AGENT_MAX_NUM_SEQS, enable_prefix_caching=True, model_gb=37.0, allowed_tp=(1, 2),
           extra_args=("--language-model-only",)),
    _qwen7b_agent("PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3", "Search-R1-7B"),
    _qwen7b_agent("agentrl/ReSearch-Qwen-7B-Instruct", "ReSearch-Qwen-7B"),
    _qwen7b_agent("Zill1/StepSearch-7B-Instruct", "StepSearch-7B"),
    # ── Rerankers ─────────────────────────────────────────────────────────────
    _reranker("jhu-clsp/rank1-7b", "Rank1-7B reranker", max_model_len=4096, dtype="float16",
              model_gb=15.0, allowed_tp=(1, 2)),
    _reranker("Qwen/Qwen3-Reranker-0.6B", "Qwen3-Reranker-0.6B", max_model_len=8192,
              enable_prefix_caching=True, model_gb=2.0, allowed_tp=(1,)),
    _reranker("Qwen/Qwen3-Reranker-4B", "Qwen3-Reranker-4B", max_model_len=8192,
              enable_prefix_caching=True, model_gb=9.0, allowed_tp=(1,)),
    _reranker("Qwen/Qwen3-Reranker-8B", "Qwen3-Reranker-8B", max_model_len=8192,
              enable_prefix_caching=True, model_gb=16.0, allowed_tp=(1, 2)),
    _reranker("Qwen/Qwen3-8B", "Qwen3-8B listwise reranker", max_model_len=8192,
              enable_prefix_caching=True, model_gb=16.0, allowed_tp=(1, 2)),
    _reranker("castorini/rank_zephyr_7b_v1_full", "RankZephyr-7B listwise reranker", max_model_len=8192,
              enable_prefix_caching=True, model_gb=15.0, allowed_tp=(1, 2)),
    _reranker("Qwen/Qwen2.5-7B-Instruct", "Rank-R1-7B setwise reranker (LoRA)",
              max_model_len=8192, model_gb=16.0, allowed_tp=(1, 2),
              lora=("rank-r1", "ielabgroup/Rank-R1-7B-v0.1"), max_lora_rank=32),
    # ── Judge (the pipeline's judge runs on OpenRouter; served by hand) ──────
    ServerSpec(model="Qwen/Qwen3-32B", port=JUDGE_PORT, role="judge", label="Qwen3-32B judge",
               max_model_len=16384, max_num_seqs=4, model_gb=64.0),
    # ── uq models (utils.models.UQ_MODEL_ROUTES: their vllm routes) ──────────
    # The longest prompts of the baselines (cut nothing, as DoG's code) past
    # max_model_len are saved with a context-window error and no score.
    _BASE_BELIEF,
    _uq_model("Qwen/Qwen3.5-9B", "uq model Qwen3.5-9B", max_model_len=131072, dtype="bfloat16",
              model_gb=19.0, allowed_tp=(1, 2), context_kv_gb=4.0),
    # FP8, the precision of its OpenRouter hosts; 24 heads / 4 kv heads.
    # Its native context (max_position_embeddings 262144): at 131072, 18 of
    # 64 browsecomp_plus trajectories (oss-20b, 512-token passages, up to
    # ~141k tokens) did not fit the trajectory baselines' prompts (p_true,
    # verb_1s), mostly failed ones (2026-12-07).  One such context is 16 GB
    # of KV cache (64 KB per token: 16 full-attention layers), so a 40 GB
    # A100 cannot serve it at TP 1.
    _uq_model("Qwen/Qwen3.6-27B-FP8", "uq model Qwen3.6-27B-FP8", max_model_len=262144, max_num_seqs=64,
              model_gb=30.0, allowed_tp=(1, 2, 4), context_kv_gb=16.0),
    # The default uq model: Qwen3.6-27B's architecture (hybrid Gated DeltaNet,
    # 24 heads / 4 kv heads, native context 262144), so its settings; FP8 as
    # its pinned OpenRouter hosts.  Natively multimodal: text only
    # (--language-model-only).
    #
    # Two speed settings, measured 2026-12-09 on one H100 (real wiki1 prompts,
    # 32-64 queries at once; scores within the run-to-run spread of an
    # unchanged rerun):
    # * --max-num-batched-tokens 32768: a long prompt is read in 32k-token
    #   steps instead of 8k (verb_1s 1.14x, dog 1.09x);
    # * MTP speculative decoding with 3 draft tokens: the checkpoint's own
    #   multi-token prediction layer drafts, the model keeps the tokens it
    #   would write itself (93-99% accepted); with the above, dog 1.76x,
    #   verb_1s 1.40x, belief_model about 1.4x (2 draft tokens).  4 draft
    #   tokens were slower than 3.  The KV cache shrinks (854k to 664k
    #   tokens), more than the uq stage's queries need.
    # overhead_gb: what those 664k tokens (and the drafting layer's) leave of
    # the 84 GB beside the weights.
    _uq_model("Qwen/Qwen3.8-27B-FP8", "uq model Qwen3.8-27B-FP8", max_model_len=262144, max_num_seqs=64,
              model_gb=30.0, allowed_tp=(1, 2, 4), context_kv_gb=17.0, overhead_gb=11.0,
              extra_args=("--max-num-batched-tokens", "32768",
                          "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3}')),
)


def _trained_belief_specs() -> List[ServerSpec]:
    """The trained belief models (``utils.models.TRAINED_BELIEF_RUNS``): their
    checkpoint path, served with their student's settings."""
    from utils.models import TRAINED_BELIEF_RUNS, student_weights, trained_belief_checkpoint

    students = {_BASE_BELIEF.model: _BASE_BELIEF}
    return [
        dataclasses.replace(students[student_weights(student)],
                            model=str(trained_belief_checkpoint(student, run)), label=f"uq model {name}")
        for name, (student, run) in TRAINED_BELIEF_RUNS.items()
    ]


def _trained_dra_specs() -> List[ServerSpec]:
    """The trained uncertainty-aware agents (``utils.models.TRAINED_DRA_RUNS``):
    their checkpoint path, served with their student's settings."""
    from utils.models import (AGENT_MODEL_TO_LLM, BELIEF_DRA_SERVED_PREFIX, TRAINED_DRA_RUNS,
                              trained_dra_checkpoint)

    by_name = {spec.name: spec for spec in _SPECS}
    specs = []
    for name, (student, run) in TRAINED_DRA_RUNS.items():
        base = by_name[f"{BELIEF_DRA_SERVED_PREFIX}{AGENT_MODEL_TO_LLM[student]}"]
        checkpoint = str(trained_dra_checkpoint(student, run))
        specs.append(dataclasses.replace(base, model=checkpoint, label=f"belief DRA {name}",
                                         served_name=f"{BELIEF_DRA_SERVED_PREFIX}{checkpoint}"))
    return specs


def _index(specs: Iterable[ServerSpec]) -> Dict[str, ServerSpec]:
    index: Dict[str, ServerSpec] = {}
    for spec in specs:
        if spec.name in index:
            raise ValueError(f"two vLLM server specs for {spec.name}")
        index[spec.name] = spec
    return index


SERVERS: Dict[str, ServerSpec] = _index([*_SPECS, *_trained_belief_specs(), *_trained_dra_specs()])


class VLLMServerError(RuntimeError):
    """A vLLM server could not be planned, started or reused."""


def bare_model_name(model: str) -> str:
    """*model* without its ``vllm/`` routing prefix."""
    return model.removeprefix("vllm/")


def server_spec(model: str) -> Optional[ServerSpec]:
    """The spec of the server for *model* (``vllm/`` prefix ignored);
    None when no local server serves it."""
    return SERVERS.get(bare_model_name(model))


def require_spec(model: str) -> ServerSpec:
    """``server_spec`` that raises when *model* has no spec."""
    spec = server_spec(model)
    if spec is None:
        raise VLLMServerError(f"no vLLM server spec for {bare_model_name(model)!r} in "
                              f"reasoner_component/vllm_server/registry.py (known: {', '.join(sorted(SERVERS))})")
    return spec


def weights_revision(model: str) -> Optional[str]:
    """The weights a server of *model* loads, for the run record:
    ``local:<dir>`` for pre-staged weights (``MODELS_DIR``), else the commit of
    the Hugging Face cache's ``main`` (``DOWNLOAD_DIR``); None when neither
    has them (vLLM downloads them at start)."""
    model = bare_model_name(model)
    local = MODELS_DIR / model.replace("/", "--")
    if local.is_dir() and any(local.glob("*.safetensors")):
        return f"local:{local}"
    ref = Path(DOWNLOAD_DIR) / f"models--{model.replace('/', '--')}" / "refs" / "main"
    try:
        return ref.read_text().strip() or None
    except OSError:
        return None


