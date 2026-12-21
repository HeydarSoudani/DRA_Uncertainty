"""The models of a run: the agent and uq model maps, the agents'
sampling settings, the trained belief checkpoints and the OpenRouter routing.

No heavy imports — this module must be safe to import from anywhere
without triggering circular dependencies.
"""

import functools
import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from utils.paths import REPO_ROOT, TRAINING_OUTPUT_ROOT


# ---------------------------------------------------------------------------
# Model maps and agent categories
# ---------------------------------------------------------------------------

# Single source of truth: CLI --agent-model value → the LLM it runs on, the
# weights of its vLLM server spec (reasoner_component/vllm_server/registry.py,
# SERVERS); --agent-backend api sends the same requests to its OpenRouter slug
# (experiments/configs/openrouter_registry.yaml, resolve_agent_backend).
# --llm-model is no longer a CLI input; it is derived from this map.
# Some agents are exposed under multiple CLI names so different model sizes are
# selectable (oss_20b / oss_120b → "oss"); AGENT_MODEL_ALIAS maps each back to
# the internal agent name used by AGENT_MAP.
AGENT_MODEL_TO_LLM: Dict[str, str] = {
    "cpm_report":  "openbmb/AgentCPM-Report",
    "cpm_explore": "openbmb/AgentCPM-Explore",
    "glm":         "zai-org/GLM-4.7-Flash",
    "tongyi":      "Alibaba-NLP/Tongyi-DeepResearch-30B-A3B",
    "oss_20b":     "gpt-oss-20b",
    "oss_120b":    "gpt-oss-120b",
    "drtulu":      "rl-research/DR-Tulu-8B",
    "searchr1":    "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3",
    "research":    "agentrl/ReSearch-Qwen-7B-Instruct",
    "stepsearch":  "Zill1/StepSearch-7B-Instruct",
    # Prompted agents (their originals ran on hosted models): Qwen3.6-35B-A3B
    # in FP8, the precision of its OpenRouter hosts (AGENT_OPENROUTER_PROVIDER).
    "react":       "Qwen/Qwen3.6-35B-A3B-FP8",
    "selfask":     "Qwen/Qwen3.6-35B-A3B-FP8",
    "searcho1":    "Qwen/Qwen3.6-35B-A3B-FP8",
    "webweaver":   "Qwen/Qwen3.6-35B-A3B-FP8",
    # The uncertainty-aware agent (deep_research_agents.agents.belief_dra):
    # the teacher and the base student of its training
    # (experiments/training/train_dra_model.py); the trained agents are
    # added below (TRAINED_DRA_RUNS).
    "belief_dra_27b": "Qwen/Qwen3.8-27B-FP8",
    "belief_dra_9b":  "Qwen/Qwen3.5-9B",
}


# CLI --uq-model value + the method's backend (choose_uq_backend) → the LLM of the uq methods' calls (the
# belief model: belief init, belief update, final score; every baseline); the
# models differ in size (the belief model size study), all run with the same
# prompts and settings.  The full id is what the belief bank and run_config.json
# record.  ``vllm`` (UQ_MODEL_ROUTES): a "vllm/<HF name>" LLM the uq stage serves
# on the job's GPUs (pipeline.resources.plan_uq_gpus, its spec in
# reasoner_component/vllm_server/registry.py), the token logprobs read from it;
# ``api``: OpenRouter, pinned to hosts of the same precision
# (BELIEF_OPENROUTER_PROVIDER; P(True): LOGPROB_OPENROUTER_PROVIDER).  The same
# requests on both (uncertainty_quantification.shared.uq_llm).
#
# The trained belief models (experiments/training/train_belief_model.py) are
# served like their student, each from the merged checkpoint of one training
# run, loaded by its path (TRAINED_BELIEF_RUNS: short name -> (student, run
# folder under ``{BELIEF_TRAINING_ROOT}/{student}``)):
# ``{student}_rl``, ``{student}_rl_own_init`` (RL from the base student,
# ``{run}/final``), every finished SFT run, ``{student}_sft_{name}`` (its best
# epoch, ``sft/runs/{name}/final``) and ``{student}_sft_{name}_last`` (its last
# epoch, ``sft/runs/{name}/last/final``), and every finished RL run that started from an
# SFT run, ``{student}_sft_{name}_rl``, ``{student}_sft_{name}_rl_own_init``
# (``sft/runs/{name}/{run}/final``).
# A student is a local base belief model below (``--belief-student`` of the training).
BELIEF_TRAINING_ROOT = TRAINING_OUTPUT_ROOT  # utils.paths: in the project space (large models)
STUDENT_BELIEF_MODELS: Tuple[str, ...] = ("qwen3.5_4b",)
#: The RL runs: served as ``{student}_{run}`` from the base student, as
#: ``{student}_sft_{name}_{run}`` from the SFT run *name* (their folder is in that run's).
TRAINED_RUN_NAMES: Tuple[str, ...] = ("rl", "rl_own_init")
#: The SFT runs: their stage folder under ``BELIEF_TRAINING_ROOT/{student}``, the runs' folder in it.
SFT_DIR, SFT_RUNS_DIR = "sft", "runs"
#: The merged model of a training run, in its folder.
TRAINED_FINAL_DIR = "final"
#: The last epoch of an SFT run, in the run's folder (its merged model in it: ``last/final``).
SFT_LAST_DIR = "last"


def sft_run_folder(name: str) -> str:
    """The folder of SFT run *name* under ``BELIEF_TRAINING_ROOT/{student}``."""
    return f"{SFT_DIR}/{SFT_RUNS_DIR}/{name}"


def sft_last_folder(name: str) -> str:
    """The folder of the last epoch of SFT run *name* under ``BELIEF_TRAINING_ROOT/{student}``."""
    return f"{sft_run_folder(name)}/{SFT_LAST_DIR}"


def sft_last_served_name(student: str, name: str) -> str:
    """The served name of the last epoch of SFT run *name* of *student*."""
    return f"{student}_{SFT_DIR}_{name}_{SFT_LAST_DIR}"


def rl_run_folder(run: str, sft_run: Optional[str] = None) -> str:
    """The folder of RL run *run* (:data:`TRAINED_RUN_NAMES`) under
    ``BELIEF_TRAINING_ROOT/{student}``: its own from the base student, in
    the SFT run's when it started from SFT run *sft_run*."""
    return run if sft_run is None else f"{sft_run_folder(sft_run)}/{run}"


def rl_served_name(student: str, run: str, sft_run: Optional[str] = None) -> str:
    """The served name of RL run *run* of *student* (see :func:`rl_run_folder`)."""
    return f"{student}_{run}" if sft_run is None else f"{student}_{SFT_DIR}_{sft_run}_{run}"


def _sft_runs() -> Dict[str, Tuple[str, str]]:
    """The finished SFT runs on disk (``final/`` written), as ``{student}_sft_{name}``
    (the best epoch) and ``{student}_sft_{name}_last`` (the last epoch, ``last/final/`` written),
    and the finished RL runs that started from one, as ``{student}_sft_{name}_{run}``."""
    runs: Dict[str, Tuple[str, str]] = {}
    for student in STUDENT_BELIEF_MODELS:
        folder = BELIEF_TRAINING_ROOT / student / SFT_DIR / SFT_RUNS_DIR
        if folder.is_dir():
            for sft in sorted(folder.iterdir()):
                if (sft / TRAINED_FINAL_DIR / "config.json").exists():
                    runs[f"{student}_{SFT_DIR}_{sft.name}"] = (student, sft_run_folder(sft.name))
                if (sft / SFT_LAST_DIR / TRAINED_FINAL_DIR / "config.json").exists():
                    runs[sft_last_served_name(student, sft.name)] = (student, sft_last_folder(sft.name))
                for run in TRAINED_RUN_NAMES:
                    if (sft / run / TRAINED_FINAL_DIR / "config.json").exists():
                        runs[rl_served_name(student, run, sft.name)] = (student, rl_run_folder(run, sft.name))
    return runs


TRAINED_BELIEF_RUNS: Dict[str, Tuple[str, str]] = {
    **{rl_served_name(student, run): (student, rl_run_folder(run))
       for student in STUDENT_BELIEF_MODELS for run in TRAINED_RUN_NAMES},
    **_sft_runs(),
}


#: The RL runs whose model starts from its own beliefs (its init call on
#: the question: silver beliefs), from the base student or an SFT run; every
#: other trained model starts from gold ones.
TRAINED_SILVER_RUNS: Tuple[str, ...] = ("rl_own_init",)


def trained_belief_source(uq_model: str) -> Optional[str]:
    """The beliefs the trained belief model *uq_model* was trained from,
    ``silver`` (:data:`TRAINED_SILVER_RUNS`) or ``gold``: its default
    ``--belief-source`` in dra_inference.  None: not a trained model."""
    run = TRAINED_BELIEF_RUNS.get(uq_model)
    if run is None:
        return None
    return "silver" if run[1].rsplit("/", 1)[-1] in TRAINED_SILVER_RUNS else "gold"


def trained_belief_checkpoint(student: str, run: str) -> Path:
    """The served checkpoint of the training run in folder *run* (``rl``,
    ``rl_own_init``, an SFT run ``sft/runs/{name}``, its last epoch
    ``sft/runs/{name}/last`` or an RL run in it, ``sft/runs/{name}/rl``) of *student*."""
    return BELIEF_TRAINING_ROOT / student / run / TRAINED_FINAL_DIR


# ── The trained uncertainty-aware agents ─────────────────────────────────────
# experiments/training/train_dra_model.py trains the agent ``belief_dra`` on a
# base student (STUDENT_DRA_MODELS, an ``--agent-model`` name) beside a frozen
# belief model.  Every finished run is an ``--agent-model`` of dra_inference,
# served from its merged checkpoint (TRAINED_DRA_RUNS: name -> (student, run
# folder under ``{DRA_TRAINING_ROOT}/{student}``)), with the layout of the
# belief model's runs: ``{student}_sft_{name}`` (the best epoch of SFT run
# *name*, ``sft/runs/{name}/final``), ``{student}_sft_{name}_last`` (its last
# epoch) and ``{student}_sft_{name}_rl`` (the RL run that started from it,
# ``sft/runs/{name}/rl/final``).
DRA_TRAINING_ROOT = Path(os.environ.get("DRA_AGENT_TRAINING_OUTPUT_ROOT",
                                        str(TRAINING_OUTPUT_ROOT.parent / "dra_training")))
STUDENT_DRA_MODELS: Tuple[str, ...] = ("belief_dra_9b",)
#: The teachers of the agent's training (``--dra-teacher``).
TEACHER_DRA_MODELS: Tuple[str, ...] = ("belief_dra_27b",)
#: The RL run of an SFT run (its folder in the SFT run's).
DRA_RL_RUN = "rl"


def _trained_dra_runs() -> Dict[str, Tuple[str, str]]:
    """The finished training runs of the agent on disk (``final/`` written)."""
    runs: Dict[str, Tuple[str, str]] = {}
    for student in STUDENT_DRA_MODELS:
        folder = DRA_TRAINING_ROOT / student / SFT_DIR / SFT_RUNS_DIR
        if not folder.is_dir():
            continue
        for sft in sorted(folder.iterdir()):
            if (sft / TRAINED_FINAL_DIR / "config.json").exists():
                runs[f"{student}_{SFT_DIR}_{sft.name}"] = (student, sft_run_folder(sft.name))
            if (sft / SFT_LAST_DIR / TRAINED_FINAL_DIR / "config.json").exists():
                runs[sft_last_served_name(student, sft.name)] = (student, sft_last_folder(sft.name))
            if (sft / DRA_RL_RUN / TRAINED_FINAL_DIR / "config.json").exists():
                runs[rl_served_name(student, DRA_RL_RUN, sft.name)] = (student, rl_run_folder(DRA_RL_RUN, sft.name))
    return runs


TRAINED_DRA_RUNS: Dict[str, Tuple[str, str]] = _trained_dra_runs()


def trained_dra_checkpoint(student: str, run: str) -> Path:
    """The served checkpoint of the agent's training run in folder *run* of *student*."""
    return DRA_TRAINING_ROOT / student / run / TRAINED_FINAL_DIR


AGENT_MODEL_TO_LLM.update({name: str(trained_dra_checkpoint(*run)) for name, run in TRAINED_DRA_RUNS.items()})


#: Where the uq model runs (``resolve_uq_model``): each method's own
#: (``UQMethod.uq_backend``, :func:`choose_uq_backend`), or every method's
#: with the inference config's hidden ``uq_backend`` override.
UQ_BACKENDS = ("vllm", "api")
#: The values of that override: ``auto`` = each method's own.
UQ_BACKEND_CHOICES = ("auto",) + UQ_BACKENDS

#: Each uq model's routes, by backend.  The local weights are those of its
#: OpenRouter hosts' precision (BELIEF_OPENROUTER_PROVIDER): qwen3.5-9b bf16;
#: qwen3.6-27b and qwen3.8-27b fp8 (3.6's hosts state no other; 3.8's fp8
#: hosts are pinned), so their FP8 weights locally.
#: Qwen3.5-4B (no OpenRouter host) and the trained belief models are local only.
UQ_MODEL_ROUTES: Dict[str, Dict[str, str]] = {
    "qwen3.5_4b":  {"vllm": "vllm/Qwen/Qwen3.5-4B"},
    "qwen3.5_9b":  {"vllm": "vllm/Qwen/Qwen3.5-9B", "api": "openrouter/qwen/qwen3.5-9b"},
    "qwen3.6_27b": {"vllm": "vllm/Qwen/Qwen3.6-27B-FP8", "api": "openrouter/qwen/qwen3.6-27b"},
    "qwen3.8_27b": {"vllm": "vllm/Qwen/Qwen3.8-27B-FP8", "api": "openrouter/qwen/qwen3.8-27b"},
    **{name: {"vllm": f"vllm/{trained_belief_checkpoint(*run)}"} for name, run in TRAINED_BELIEF_RUNS.items()},
}
_remote_students = [s for s in STUDENT_BELIEF_MODELS if "vllm" not in UQ_MODEL_ROUTES[s]]
if _remote_students:
    raise ValueError(f"STUDENT_BELIEF_MODELS: {_remote_students} are not local (vllm/) belief models")


def resolve_uq_model(name: str, backend: str) -> str:
    """The full id of the uq model *name* (``--uq-model``) on *backend*
    (:func:`choose_uq_backend`, or the ``uq_backend`` override):
    ``vllm/<weights>`` or ``openrouter/<slug>``.  A
    model without that route raises ValueError (never moved to the other
    backend silently)."""
    if backend not in UQ_BACKENDS:
        raise ValueError(f"uq backend {backend!r}: one of {', '.join(UQ_BACKENDS)}")
    routes = UQ_MODEL_ROUTES.get(name)
    if routes is None:
        raise ValueError(f"uq model {name!r}: one of {', '.join(UQ_MODEL_ROUTES)}")
    if backend not in routes:
        raise ValueError(f"uq model {name!r} runs on {' or '.join(routes)} only, not {backend} "
                         f"(uq_backend: {next(iter(routes))})")
    return routes[backend]


def choose_uq_backend(name: str, preferred: str, *, logprobs: bool = False) -> Tuple[str, Optional[str]]:
    """The backend of the uq model *name* for a method that runs on
    *preferred* (``UQMethod.uq_backend``), and why another one when it is
    not *preferred* (None: it is): *preferred* when *name* has that route,
    else its other route.  *logprobs*: the method reads the uq model's token
    logprobs, which an OpenRouter route returns only from a host of
    :data:`LOGPROB_OPENROUTER_PROVIDER`.  Raises ValueError when *name* has
    no usable route."""
    routes = UQ_MODEL_ROUTES.get(name)
    if routes is None:
        raise ValueError(f"uq model {name!r}: one of {', '.join(UQ_MODEL_ROUTES)}")

    def unusable(backend: str) -> Optional[str]:
        if backend not in routes:
            return f"{name} has no {backend} route"
        if backend == "api" and logprobs and routes["api"] not in LOGPROB_OPENROUTER_PROVIDER:
            return f"{name} has no OpenRouter host returning token logprobs"
        return None

    why = unusable(preferred)
    if why is None:
        return preferred, None
    other = next(b for b in UQ_BACKENDS if b != preferred)
    if unusable(other) is not None:
        raise ValueError(f"{why}, and {unusable(other)}")
    return other, why


def uq_local_route(model: str) -> Optional[str]:
    """The ``vllm/`` route of the uq model whose route is *model* (a full
    id, e.g. the OpenRouter one), None when it has none."""
    for routes in UQ_MODEL_ROUTES.values():
        if model in routes.values():
            return routes.get("vllm")
    return None


def uq_model_label(name: str, backend: str) -> str:
    """The name of the uq model *name* on *backend* in a run: its folder
    under ``uq/{method}/`` and its ``uq_methods`` key (``qwen3.8_27b_api``)."""
    return f"{name}_{backend}"


def split_uq_model_label(label: str) -> Tuple[str, str]:
    """``(name, backend)`` of a :func:`uq_model_label`."""
    name, _, backend = label.rpartition("_")
    if backend not in UQ_BACKENDS or name not in UQ_MODEL_ROUTES:
        raise ValueError(f"{label!r} is no uq model label ({{model}}_{{{'|'.join(UQ_BACKENDS)}}})")
    return name, backend


def student_weights(student: str) -> str:
    """The Hugging Face weights of the student belief model *student*."""
    return UQ_MODEL_ROUTES[student]["vllm"].removeprefix("vllm/")


DEFAULT_BELIEF_MODEL = "qwen3.8_27b"

# OpenRouter routing of a belief model's calls (OpenRouter's ``provider``
# request field), by LLM id: only hosts that serve the weights at this
# precision, so every call of a model runs the same weights.  qwen3.5-9b:
# bf16, as the local qwen3.5_4b (its fp8 and fp4 hosts left out); qwen3.6-27b:
# fp8, the only precision its hosts state (2026-11-18); qwen3.8-27b: fp8, as
# its local weights (its fp4, fp16 and unstated hosts left out, 2026-12-09).
# Recorded in the run's uq_methods entry; a changed pin makes that run's files
# again.
BELIEF_OPENROUTER_PROVIDER: Dict[str, Dict[str, Any]] = {
    "openrouter/qwen/qwen3.5-9b":  {"quantizations": ["bf16"]},
    "openrouter/qwen/qwen3.6-27b": {"quantizations": ["fp8"]},
    "openrouter/qwen/qwen3.8-27b": {"quantizations": ["fp8"]},
}


# OpenRouter routing of a uq method that reads token logprobs (P(True)), by
# LLM id.  The hosts of BELIEF_OPENROUTER_PROVIDER's precision return none;
# of qwen3.6-27b's hosts only Alibaba and Reka do (2026-12-03), and only
# Reka's are its raw distribution (the same on every call and at any
# temperature; Alibaba's change between identical calls and with the
# temperature).  Reka does not state its precision.  qwen3.8-27b: Reka too
# (fp8); of its fp8 hosts Reka, Parasail, PrimeIntellect, AkashML and
# CoreWeave all returned raw logprobs (2026-12-09), each host its own
# numbers, so one host only.  require_parameters
# refuses a host that ignores logprobs; no fallback, so an unavailable host
# fails instead of rerouting.  Recorded in the run's uq_methods entry; a
# changed pin makes that run's files again.
LOGPROB_OPENROUTER_PROVIDER: Dict[str, Dict[str, Any]] = {
    "openrouter/qwen/qwen3.6-27b": {"order": ["Reka"], "allow_fallbacks": False, "require_parameters": True},
    "openrouter/qwen/qwen3.8-27b": {"order": ["Reka"], "allow_fallbacks": False, "require_parameters": True},
}


# CLI --agent-model value → internal agent name (when they differ).
AGENT_MODEL_ALIAS: Dict[str, str] = {
    "oss_20b":  "oss",
    "oss_120b": "oss",
    "belief_dra_27b": "belief_dra",
    "belief_dra_9b":  "belief_dra",
}
AGENT_MODEL_ALIAS.update({name: "belief_dra" for name in TRAINED_DRA_RUNS})


def resolve_temperature(agent_model: str, explicit: Optional[float] = None) -> float:
    """The temperature a run of ``agent_model`` (CLI or internal name) uses:
    its own, from :data:`AGENT_SAMPLING`, always.  ``explicit`` is the run
    config's ``llm_temperature`` (None: auto); a different value is ignored,
    with a warning."""
    temperature = float(AGENT_SAMPLING[AGENT_MODEL_ALIAS.get(agent_model, agent_model)]["temperature"])
    if explicit is not None and float(explicit) != temperature:
        logging.getLogger(__name__).warning(
            "llm_temperature %s is not used: %s sends its own sampling settings (temperature %s; "
            "utils.models.AGENT_SAMPLING)", explicit, agent_model, temperature)
    return temperature


# Ceiling on ``max_output_tokens_total`` for the agents that read it, keyed by
# the internal agent name: the prompt and history must still fit the 131072-token
# vLLM window.  Other agents ignore the value.
OUTPUT_TOKEN_CAPS: Dict[str, int] = {
    "glm":         20000,
    "oss":         20000,
}


def effective_max_output_tokens(agent_model: str, value: int) -> int:
    """``max_output_tokens_total`` as the agent of ``agent_model`` (CLI or
    internal name) uses it: capped by :data:`OUTPUT_TOKEN_CAPS`."""
    cap = OUTPUT_TOKEN_CAPS.get(AGENT_MODEL_ALIAS.get(agent_model, agent_model))
    return value if cap is None else min(value, cap)


# ---------------------------------------------------------------------------
# Agents on their endpoint (--agent-backend vllm | api): one request, two hosts
# ---------------------------------------------------------------------------
#
# The agents of AGENT_SAMPLING run the same requests on the local vLLM server
# and on OpenRouter: the backend sets only where a request goes (URL, model
# id, key, OpenRouter host pin: deep_research_agents.shared.endpoint.
# AgentEndpoint); the vLLM requests also ask for the token logprobs.  Every
# sampling setting is sent, never left to a server's defaults, and recorded
# in run_config.json (pipeline.run_config).  pipeline.factories.build_agent
# gives each its endpoint (ChatToolAgent: oss, glm) or an EndpointGenerator
# on it (every other agent).  An agent without an OpenRouter slug
# (experiments/configs/openrouter_registry.yaml) runs on vLLM only:
# --agent-backend api stops with an error (resolve_agent_backend).  Keyed by
# the internal agent name; every agent is in AGENT_SAMPLING.

#: The sampling settings of every request, from the model cards: gpt-oss
#: temperature 1.0 and top_p 1.0 (OpenAI's recommendation), reasoning effort
#: high; GLM-4.7-Flash's "default settings" temperature 1.0, top_p 0.95.
#: ``reasoning_effort`` is sent in each backend's own field
#: (``AgentEndpoint.request_kwargs``).
#:
#: Search-R1 and StepSearch: their papers' evaluation (verl validation,
#: ``do_sample`` False: temperature 0, top_p 1.0, top_k -1), each turn cut
#: after its first ``</search>`` or ``</answer>`` (the tag kept: vLLM's
#: ``include_stop_str_in_output``).  ReSearch: its evaluation (FlashRAG's
#: ReSearchPipeline on SGLang, ``do_sample`` False), stopped at
#: ``</search>``, the tag added back; its answer ends at the model's EOS.
#: DR-Tulu: its evaluation config (``workflows/auto_search_sft.yaml``:
#: temperature 1.0; top_p 1.0 and top_k unset, vLLM's -1), each step cut
#: after its tool call (``</call_tool>`` or ``</call>``, the tag kept).
#: Tongyi-DeepResearch: its technical report's evaluation (temperature 0.85,
#: top_p 0.95, the penalty 1.1 its code sends as ``presence_penalty``), each
#: turn stopped before a ``<tool_response>`` the model would write itself.
#: AgentCPM-Explore: its benchmark scripts (``AgentToLeaP/benchmarks/*/run.sh``:
#: temperature 1, top_p 1, presence_penalty 0; no stop).  AgentCPM-Report:
#: the UltraRAG generation server it runs on (``servers/generation/
#: parameter.yaml``: temperature 0.7, top_p 0.8, thinking off).  WebWeaver:
#: its planner's script (``run_search.sh``: temperature 0.6, top_p 0.95; the
#: writer sends its own temperature 0.7), each call stopped before a
#: ``<tool_response>`` the model would write itself; thinking off, as the
#: instruct model it ran on (Qwen3-235B-A22B-Instruct-2507).  ReAct: its
#: notebook (``hotpotqa.ipynb``: text-davinci-002, temperature 0, top_p 1),
#: each step stopped before the observation the model would write itself
#: (``"\nObservation {i}:"`` there, ``<observation>`` in our tag format);
#: thinking off, the thought is the step's own text.  Self-Ask: its
#: notebook (``self-ask_plus_search-engine_demo.ipynb``: text-davinci-002,
#: temperature 0), each step stopped before the ``Intermediate answer:`` the
#: model would write itself (its last call stopped at the line's end, sent
#: by the agent); thinking off.  Search-o1: ``scripts/run_search_o1.py``
#: for an instruct model (temperature 0.7, top_p 0.8, top_k 20,
#: repetition_penalty 1.0; QwQ's 1.05), each turn stopped at
#: ``<|end_search_query|>`` (Reason-in-Documents sends its own); thinking
#: off, the instruct path (its prompt asks to think step by step).
#: The uncertainty-aware agent (``belief_dra``, ours, a prompted or trained
#: Qwen3.x): Qwen3's thinking-mode settings (temperature 0.6, top_p 0.95,
#: top_k 20), its reasoning the model's own thinking; a turn ends with its
#: action, stopped before a ``<tool_response>`` the model would write itself.
_TAG_GREEDY: Dict[str, Any] = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "include_stop_str_in_output": True}
AGENT_SAMPLING: Dict[str, Dict[str, Any]] = {
    "oss": {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "high"},
    "glm": {"temperature": 1.0, "top_p": 0.95},
    "searchr1": {**_TAG_GREEDY, "stop": ["</search>", "</answer>"]},
    "stepsearch": {**_TAG_GREEDY, "stop": ["</search>", "</answer>"]},
    "research": {**_TAG_GREEDY, "stop": ["</search>"]},
    "drtulu": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "include_stop_str_in_output": True,
               "stop": ["</call_tool>", "</call>"]},
    "tongyi": {"temperature": 0.85, "top_p": 0.95, "presence_penalty": 1.1,
               "stop": ["\n<tool_response>", "<tool_response>"]},
    "cpm_explore": {"temperature": 1.0, "top_p": 1.0, "presence_penalty": 0.0},
    "cpm_report": {"temperature": 0.7, "top_p": 0.8},
    "webweaver": {"temperature": 0.6, "top_p": 0.95, "stop": ["\n<tool_response>", "<tool_response>"]},
    "react": {"temperature": 0.0, "top_p": 1.0, "stop": ["<observation>"]},
    "selfask": {"temperature": 0.0, "top_p": 1.0, "stop": ["\nIntermediate answer:"]},
    "searcho1": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.0,
                 "stop": ["<|end_search_query|>"]},
    "belief_dra": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "stop": ["\n<tool_response>", "<tool_response>"]},
}

#: The thinking switch of a request without a reasoning effort: vLLM's
#: ``chat_template_kwargs.enable_thinking``, OpenRouter's
#: ``reasoning.enabled`` (``AgentEndpoint.request_kwargs``).  Absent: nothing
#: sent (the chat template's and the host's defaults; on OpenRouter no
#: reasoning text is returned then).  gpt-oss sends its reasoning effort
#: instead.  AgentCPM-Report: off, as its generation server sends it.
AGENT_THINKING: Dict[str, Optional[bool]] = {"glm": True, "cpm_report": False, "webweaver": False,
                                             "react": False, "selfask": False,
                                             "searcho1": False, "belief_dra": True}

#: The output tokens of one call (``max_tokens`` of a call that passes none),
#: for every agent: None = the agent's whole output budget
#: (OUTPUT_TOKEN_CAPS).  gpt-oss: one call may reason long (its
#: whole budget); GLM 4096 per call within its budget for the query.  The
#: originals' evaluation: Search-R1 500 (``max_response_length``), StepSearch
#: 800, ReSearch 8192 (``generator_max_input_len``, its ``max_new_tokens``),
#: DR-Tulu 32000 (``search_agent_max_tokens``: its text's whole budget, each
#: call capped at what is left, ``DrTulu_Agent``), Tongyi 10000 (its
#: ``call_server``), AgentCPM-Explore 16384 (``MAX_TOKENS`` of its scripts),
#: AgentCPM-Report 2048 (its generation server's ``max_tokens``), WebWeaver
#: 40000 (its planner's; the writer sends its own 30000).  ReAct 800: one
#: thought and action in our tag format (the notebook's 100 fit one line).
#: Self-Ask 256 (its notebook's).  Search-o1 8192 (an instruct model's).
#: belief_dra 8192: one turn's thinking and its action.
AGENT_MAX_TOKENS_PER_CALL: Dict[str, Optional[int]] = {"oss": None, "glm": 4096, "searchr1": 500,
                                                       "stepsearch": 800, "research": 8192, "drtulu": 32000,
                                                       "tongyi": 10000, "cpm_explore": 16384,
                                                       "cpm_report": 2048, "webweaver": 40000, "react": 800,
                                                       "selfask": 256, "searcho1": 8192,
                                                       "belief_dra": 8192}

#: The OpenRouter hosts each agent's calls are pinned to (no fallback: a run
#: never moves to an unchecked host).  gpt-oss: these three parsed every
#: search call (2026-11-10 replay) and serve the same MXFP4 weights as vLLM;
#: GLM-4.7-Flash: Cloudflare, its only host (2026-12-05; precision not stated,
#: context 131072, the vLLM server's max_model_len matches it).
#: ``require_parameters``: a host that does not take every parameter of the
#: request (top_p, the reasoning effort, tools) is refused, so a setting is
#: never dropped silently.
_QWEN36_HOSTS: Dict[str, Any] = {"quantizations": ["fp8"], "require_parameters": True}
AGENT_OPENROUTER_PROVIDER: Dict[str, Dict[str, Any]] = {
    "oss": {"order": ["Parasail", "AkashML", "PrimeIntellect"], "allow_fallbacks": False,
            "require_parameters": True},
    "glm": {"order": ["Cloudflare"], "allow_fallbacks": False, "require_parameters": True},
    # Qwen3.6-35B-A3B: its fp8 hosts, as the local FP8 weights (not yet
    # checked by a replay).
    "webweaver": _QWEN36_HOSTS,
    "react": _QWEN36_HOSTS,
    "selfask": _QWEN36_HOSTS,
    "searcho1": _QWEN36_HOSTS,
}

#: The most likely tokens whose logprobs a vLLM-served agent saves per
#: generated token (vLLM's default --max-logprobs is 20).
AGENT_TOP_LOGPROBS = 20


#: The served name of the uncertainty-aware agent's LLM on its vLLM server:
#: this prefix and the weights' name (or the trained checkpoint's path).
BELIEF_DRA_SERVED_PREFIX = "belief_dra/"


def agent_server_model(agent_model: str, llm_model: str) -> str:
    """The model id the vLLM server of *agent_model* (CLI or internal name)
    serves, its spec's name in ``reasoner_component.vllm_server.registry``:
    the oss agent's server serves ``openai/<llm_model>``, the
    uncertainty-aware agent's ``belief_dra/<llm_model>``, every other
    agent's *llm_model*."""
    agent = AGENT_MODEL_ALIAS.get(agent_model, agent_model)
    if agent == "belief_dra":
        # Its base LLMs are also uq models (one spec per served name): the
        # agent's server serves them under a name of its own.
        return f"{BELIEF_DRA_SERVED_PREFIX}{llm_model}"
    return f"openai/{llm_model}" if agent == "oss" else llm_model


def agent_sampling(agent_model: str) -> Dict[str, Any]:
    """The sampling settings every request of *agent_model* (CLI or internal
    name) sends (:data:`AGENT_SAMPLING`)."""
    return dict(AGENT_SAMPLING[AGENT_MODEL_ALIAS.get(agent_model, agent_model)])


def agent_thinking(agent_model: str) -> Optional[bool]:
    """The thinking switch of *agent_model* (CLI or internal name):
    :data:`AGENT_THINKING`, None when it has none."""
    return AGENT_THINKING.get(AGENT_MODEL_ALIAS.get(agent_model, agent_model))


def agent_tokens_per_call(agent_model: str, max_output_tokens: int) -> int:
    """The ``max_tokens`` of a call of *agent_model* (CLI or internal name)
    that passes none (:data:`AGENT_MAX_TOKENS_PER_CALL`): its own; None
    there = its output budget *max_output_tokens*."""
    return AGENT_MAX_TOKENS_PER_CALL[AGENT_MODEL_ALIAS.get(agent_model, agent_model)] or max_output_tokens


#: The slowest decoding speed (output tokens per second of one sequence) an
#: agent call is given time for: a busy server decodes a 30B MoE at ~50-100
#: tokens/s per sequence with 64 sequences running.
MIN_DECODE_TOKENS_PER_SECOND = 25


def agent_request_timeout(agent_model: str, request_timeout: float, max_output_tokens: int) -> float:
    """Seconds per request of *agent_model*: the run's *request_timeout*, or
    the time its longest call takes at :data:`MIN_DECODE_TOKENS_PER_SECOND`
    when longer (an agent writing 16k-40k tokens a call)."""
    longest = agent_tokens_per_call(agent_model, max_output_tokens)
    return max(float(request_timeout), longest / MIN_DECODE_TOKENS_PER_SECOND)


# ---------------------------------------------------------------------------
# OpenRouter routing (--agent-backend api)
# ---------------------------------------------------------------------------

# OpenAI-compatible OpenRouter endpoint.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Path to the static OpenRouter slug registry (filled in by the user).
_OPENROUTER_REGISTRY_PATH = REPO_ROOT / "experiments" / "configs" / "openrouter_registry.yaml"


@functools.lru_cache(maxsize=1)
def _registry() -> Dict[str, Any]:
    """The registry file's content, read once (``{}`` when it is missing or
    empty, so every agent safely falls back to the local vLLM path)."""
    try:
        import yaml  # lazy: keep this module import-light
        with open(_OPENROUTER_REGISTRY_PATH) as fh:
            return yaml.safe_load(fh) or {}
    except (FileNotFoundError, ImportError):
        return {}


def _registry_section(name: str) -> Dict[str, str]:
    """One section of the registry (``{str: str}``, empty values left out)."""
    return {str(k): str(v) for k, v in (_registry().get(name) or {}).items() if v}


def load_openrouter_registry() -> Dict[str, str]:
    """The agent-model → OpenRouter-slug map of the registry's ``models``."""
    return _registry_section("models")


def load_model_display_names() -> Dict[str, str]:
    """The optional ``display_names`` overrides of the registry: a full model
    id (e.g. ``zai-org/GLM-4.7-Flash``) to a short, curated label used in
    output directory names.  Empty when the section is absent."""
    return _registry_section("display_names")


def model_display_name(model: str) -> str:
    """Short, filesystem-friendly label for a model id.

    Uses a curated override from the registry's ``display_names`` section when
    present; otherwise falls back to the last path segment, lowercased
    (``zai-org/GLM-4.7-Flash`` -> ``glm-4.7-flash``).
    """
    if not model:
        return "default"
    override = load_model_display_names().get(model)
    if override:
        return override
    return model.split("/")[-1].lower()


#: ``--agent-backend`` values: where an agent with both a local vLLM server
#: and an OpenRouter slug runs (``resolve_agent_backend``).
AGENT_BACKENDS = ("vllm", "api")


def resolve_agent_backend(agent_model: str, backend: str) -> Tuple[str, Optional[str]]:
    """Decide how an agent's LLM is served, given the run's choice *backend*
    (``--agent-backend``: ``vllm`` or ``api``).

    ``vllm``: the local vLLM server.  ``api``: OpenRouter when the agent
    has a slug in the OpenRouter registry; an agent without one raises
    ValueError (no silent move to the local server).  The answer does not depend on the environment
    (it names the run directory); the agent's client needs
    ``OPENROUTER_API_KEY`` (``pipeline.factories``).

    Returns:
        ("api", openrouter_slug) or ("vllm", None).
    """
    if backend not in AGENT_BACKENDS:
        raise ValueError(f"agent backend {backend!r}: one of {', '.join(AGENT_BACKENDS)}")
    if backend == "vllm":
        return "vllm", None
    slug = load_openrouter_registry().get(agent_model)
    if slug:
        return "api", slug
    raise ValueError(f"agent {agent_model!r} has no OpenRouter route ({_OPENROUTER_REGISTRY_PATH.name}): "
                     "run it with --agent-backend vllm")
