"""The models of a run: the agent and uq model maps, the agents'
sampling settings, the trained belief checkpoints and the OpenRouter routing.

No heavy imports — this module must be safe to import from anywhere
without triggering circular dependencies.
"""

import functools
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from utils.paths import OUTPUT_ROOT, REPO_ROOT


# ---------------------------------------------------------------------------
# Model maps and agent categories
# ---------------------------------------------------------------------------

# Single source of truth: CLI --agent-model value → the LLM it runs on.
# An LLM with a vLLM server spec (reasoner_component/vllm_server/registry.py, SERVERS) runs on
# that local server; any other goes through its hosted API.
# --llm-model is no longer a CLI input; it is derived from this map.
# Some agents are exposed under multiple CLI names so different model sizes are
# selectable (oss_20b / oss_120b → "oss"); AGENT_MODEL_ALIAS maps each back to
# the internal agent name used by AGENT_MAP / SELF_MANAGED_LLM_AGENTS.
AGENT_MODEL_TO_LLM: Dict[str, str] = {
    # self-managed (vLLM)
    "cpm_report":  "openbmb/AgentCPM-Report",
    "cpm_explore": "openbmb/AgentCPM-Explore",
    "glm":         "zai-org/GLM-4.7-Flash",
    "tongyi":      "Alibaba-NLP/Tongyi-DeepResearch-30B-A3B",
    "oss_20b":     "gpt-oss-20b",
    "oss_120b":    "gpt-oss-120b",
    # local-finetuned (vLLM)
    "drtulu":      "rl-research/DR-Tulu-8B",
    "searchr1":    "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3",
    "research":    "agentrl/ReSearch-Qwen-7B-Instruct",
    "stepsearch":  "Zill1/StepSearch-7B-Instruct",
    # API-backed instruction-tuned reasoning agents
    "react":       "claude-sonnet-4-6",
    "selfask":     "claude-sonnet-4-6",
    "searcho1":    "claude-sonnet-4-6",
    # WebWeaver runs on the Qwen3.6-35B-A3B MoE served by OpenRouter.  Pointing
    # this line back at "Alibaba-NLP/Tongyi-DeepResearch-30B-A3B" is all it
    # takes to return the agent to local vLLM (that model has a server spec).
    "webweaver":   "openrouter/qwen/qwen3.6-35b-a3b",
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
# served like their student: each is the selected checkpoint of one training
# run, ``{BELIEF_TRAINING_ROOT}/{student}/{run}/final``, loaded by its path and
# named ``{student}_{run}`` (TRAINED_BELIEF_RUNS: short name -> (student, run)).
# A student is a local base belief model below (``--belief-student`` of the training).
BELIEF_TRAINING_ROOT = OUTPUT_ROOT / "belief_training"
STUDENT_BELIEF_MODELS: Tuple[str, ...] = ("qwen3.5_4b",)
TRAINED_RUN_NAMES: Tuple[str, ...] = ("sft", "rl", "rl_own_init")
TRAINED_BELIEF_RUNS: Dict[str, Tuple[str, str]] = {
    f"{student}_{run}": (student, run) for student in STUDENT_BELIEF_MODELS for run in TRAINED_RUN_NAMES
}


def trained_belief_checkpoint(student: str, run: str) -> Path:
    """The served checkpoint of the training run *run* (``sft``, ``rl``, ...) of *student*."""
    return BELIEF_TRAINING_ROOT / student / run / "final"


#: Where the uq model runs (``resolve_uq_model``): each method's own
#: (``UQMethod.uq_backend``, :func:`choose_uq_backend`), or every method's
#: with the inference config's hidden ``uq_backend`` override.
UQ_BACKENDS = ("vllm", "api")
#: The values of that override: ``auto`` = each method's own.
UQ_BACKEND_CHOICES = ("auto",) + UQ_BACKENDS

#: Each uq model's routes, by backend.  The local weights are those of its
#: OpenRouter hosts' precision (BELIEF_OPENROUTER_PROVIDER): qwen3.5-9b bf16;
#: qwen3.6-27b fp8 (its hosts state no other), so Qwen3.6-27B-FP8 locally.
#: Qwen3.5-4B (no OpenRouter host) and the trained belief models are local only.
UQ_MODEL_ROUTES: Dict[str, Dict[str, str]] = {
    "qwen3.5_4b":  {"vllm": "vllm/Qwen/Qwen3.5-4B"},
    "qwen3.5_9b":  {"vllm": "vllm/Qwen/Qwen3.5-9B", "api": "openrouter/qwen/qwen3.5-9b"},
    "qwen3.6_27b": {"vllm": "vllm/Qwen/Qwen3.6-27B-FP8", "api": "openrouter/qwen/qwen3.6-27b"},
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
    under ``uq/{method}/`` and its ``uq_methods`` key (``qwen3.6_27b_api``)."""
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


DEFAULT_BELIEF_MODEL = "qwen3.6_27b"

# OpenRouter routing of a belief model's calls (OpenRouter's ``provider``
# request field), by LLM id: only hosts that serve the weights at this
# precision, so every call of a model runs the same weights.  qwen3.5-9b:
# bf16, as the local qwen3.5_4b (its fp8 and fp4 hosts left out); qwen3.6-27b:
# fp8, the only precision its hosts state (2026-11-18).  Recorded in the run's
# uq_methods entry; a changed pin makes that run's files again.
BELIEF_OPENROUTER_PROVIDER: Dict[str, Dict[str, Any]] = {
    "openrouter/qwen/qwen3.5-9b":  {"quantizations": ["bf16"]},
    "openrouter/qwen/qwen3.6-27b": {"quantizations": ["fp8"]},
}


# OpenRouter routing of a uq method that reads token logprobs (P(True)), by
# LLM id.  The hosts of BELIEF_OPENROUTER_PROVIDER's precision return none;
# of qwen3.6-27b's hosts only Alibaba and Reka do (2026-12-03), and only
# Reka's are its raw distribution (the same on every call and at any
# temperature; Alibaba's change between identical calls and with the
# temperature).  Reka does not state its precision.  require_parameters
# refuses a host that ignores logprobs; no fallback, so an unavailable host
# fails instead of rerouting.  Recorded in the run's uq_methods entry; a
# changed pin makes that run's files again.
LOGPROB_OPENROUTER_PROVIDER: Dict[str, Dict[str, Any]] = {
    "openrouter/qwen/qwen3.6-27b": {"order": ["Reka"], "allow_fallbacks": False, "require_parameters": True},
}


# CLI --agent-model value → internal agent name (when they differ).
AGENT_MODEL_ALIAS: Dict[str, str] = {
    "oss_20b":  "oss",
    "oss_120b": "oss",
}


# Sampling temperature per agent, keyed by the internal agent name (the value
# AGENT_MODEL_ALIAS resolves to, not the CLI name).  Each agent was tuned at a
# different point: the values here are the ones its own constructor defaults to,
# lifted into one table so a run cannot silently override them.
#
# Absent from the map means DEFAULT_AGENT_TEMPERATURE -- greedy decoding, which
# is what the deterministic agents want.  It is not a safe blanket default: a
# thinking model decoded greedily can fall into a repetition loop and spend its
# whole token budget inside <think> without ever emitting an action, which the
# calling phase then sees as a malformed (empty) response.  An agent that shows
# that behaviour belongs in this table, not on the default.
DEFAULT_AGENT_TEMPERATURE: float = 0.0
AGENT_TEMPERATURE: Dict[str, float] = {
    "cpm_report":  0.7,
    "cpm_explore": 1.0,
    "tongyi":      0.6,
}


def resolve_temperature(agent_model: str, explicit: Optional[float] = None) -> float:
    """The temperature a run of ``agent_model`` uses.

    ``explicit`` is the run config's ``llm_temperature``: ``None`` means the
    user left it on auto and the agent's own value applies, any float means they
    asked for that value and it wins for every agent.
    """
    if explicit is not None:
        return float(explicit)
    internal = AGENT_MODEL_ALIAS.get(agent_model, agent_model)
    return AGENT_TEMPERATURE.get(internal, DEFAULT_AGENT_TEMPERATURE)


# Ceiling on ``max_output_tokens_total`` for the agents that read it, keyed by
# the internal agent name: the prompt and history must still fit the 131072-token
# vLLM window (cpm_explore: its own lower limit).  Other agents ignore the value.
OUTPUT_TOKEN_CAPS: Dict[str, int] = {
    "glm":         20000,
    "oss":         20000,
    "tongyi":      20000,
    "cpm_explore": 16384,
}


def effective_max_output_tokens(agent_model: str, value: int) -> int:
    """``max_output_tokens_total`` as the agent of ``agent_model`` (CLI or
    internal name) uses it: capped by :data:`OUTPUT_TOKEN_CAPS`."""
    cap = OUTPUT_TOKEN_CAPS.get(AGENT_MODEL_ALIAS.get(agent_model, agent_model))
    return value if cap is None else min(value, cap)


# Agents that manage their own LLM connection (direct vLLM/OpenAI clients)
SELF_MANAGED_LLM_AGENTS = frozenset({"oss", "tongyi", "glm", "cpm_explore", "cpm_report"})


# ---------------------------------------------------------------------------
# Agents with both backends (--agent-backend vllm | api): one request, two hosts
# ---------------------------------------------------------------------------
#
# The agents below run the same requests on the local vLLM server and on
# OpenRouter: the backend sets only where a request goes (URL, model id, key,
# OpenRouter host pin: deep_research_agents.shared.endpoint.AgentEndpoint);
# the vLLM requests also ask for the token logprobs.  Every sampling setting
# is sent, never left to a server's defaults, and recorded in run_config.json
# (pipeline.run_config).  Keyed by the internal agent name.

#: The sampling settings of every request, from the model cards: gpt-oss
#: temperature 1.0 and top_p 1.0 (OpenAI's recommendation), reasoning effort
#: high; GLM-4.7-Flash's "default settings" temperature 1.0, top_p 0.95.
#: ``reasoning_effort`` is sent in each backend's own field
#: (``AgentEndpoint.request_kwargs``).
AGENT_SAMPLING: Dict[str, Dict[str, Any]] = {
    "oss": {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "high"},
    "glm": {"temperature": 1.0, "top_p": 0.95},
}

#: The output tokens of one call (the agent loop's ``max_tokens``): gpt-oss
#: one call may reason long (its whole OUTPUT_TOKEN_CAPS budget), GLM 4096
#: per call within its OUTPUT_TOKEN_CAPS budget for the query.
AGENT_MAX_TOKENS_PER_CALL: Dict[str, Optional[int]] = {"oss": None, "glm": 4096}

#: The OpenRouter hosts each agent's calls are pinned to (no fallback: a run
#: never moves to an unchecked host).  gpt-oss: these three parsed every
#: search call (2026-11-10 replay) and serve the same MXFP4 weights as vLLM;
#: GLM-4.7-Flash: Cloudflare, its only host (2026-12-05; precision not stated,
#: context 131072, the vLLM server's max_model_len matches it).
#: ``require_parameters``: a host that does not take every parameter of the
#: request (top_p, the reasoning effort, tools) is refused, so a setting is
#: never dropped silently.
AGENT_OPENROUTER_PROVIDER: Dict[str, Dict[str, Any]] = {
    "oss": {"order": ["Parasail", "AkashML", "PrimeIntellect"], "allow_fallbacks": False,
            "require_parameters": True},
    "glm": {"order": ["Cloudflare"], "allow_fallbacks": False, "require_parameters": True},
}

#: The most likely tokens whose logprobs a vLLM-served agent saves per
#: generated token (vLLM's default --max-logprobs is 20).
AGENT_TOP_LOGPROBS = 20


def agent_server_model(agent_model: str, llm_model: str) -> str:
    """The model id the vLLM server of *agent_model* (CLI or internal name)
    serves, its spec's name in ``reasoner_component.vllm_server.registry``:
    the oss agent's server serves ``openai/<llm_model>``, every other agent's
    *llm_model*."""
    return f"openai/{llm_model}" if AGENT_MODEL_ALIAS.get(agent_model, agent_model) == "oss" else llm_model


def agent_sampling(agent_model: str) -> Optional[Dict[str, Any]]:
    """The sampling settings every request of *agent_model* (CLI or internal
    name) sends (:data:`AGENT_SAMPLING`); None for an agent without both
    backends."""
    settings = AGENT_SAMPLING.get(AGENT_MODEL_ALIAS.get(agent_model, agent_model))
    return dict(settings) if settings is not None else None


# ---------------------------------------------------------------------------
# OpenRouter routing (prefer hosted API over local GPU)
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

    ``vllm``: the local vLLM server, unless the agent runs only on
    OpenRouter (its ``AGENT_MODEL_TO_LLM`` entry is ``openrouter/...``).
    ``api``: OpenRouter when the agent is in the OpenRouter registry; an
    agent missing from it raises ValueError (no silent move to the local
    server).  The answer does not depend on the environment
    (it names the run directory); the agent's client needs
    ``OPENROUTER_API_KEY`` (``pipeline.factories``).

    Returns:
        ("api", openrouter_slug) or ("vllm", None).
    """
    if backend not in AGENT_BACKENDS:
        raise ValueError(f"agent backend {backend!r}: one of {', '.join(AGENT_BACKENDS)}")
    slug = load_openrouter_registry().get(agent_model)

    # The same slug is spelled twice for agents addressed directly through
    # AGENT_MODEL_TO_LLM: once bare in the registry (which decides the
    # reported backend) and once "openrouter/"-prefixed here (which selects the
    # generator).  Drift between them is silent and ships a run recorded
    # against the wrong model, so say so loudly instead.
    configured = AGENT_MODEL_TO_LLM.get(agent_model, "")
    if configured.startswith("openrouter/"):
        bare = configured.removeprefix("openrouter/")
        if slug is None:
            logging.getLogger(__name__).warning(
                "Agent %r runs on OpenRouter (%s) but is missing from %s; the run "
                "will record itself as backend 'vllm'.  Add '%s: %s' to its models "
                "section.", agent_model, configured,
                _OPENROUTER_REGISTRY_PATH.name, agent_model, bare,
            )
        elif slug != bare:
            logging.getLogger(__name__).warning(
                "OpenRouter slug mismatch for %r: registry says %r, "
                "AGENT_MODEL_TO_LLM says %r.  The registry value is reported as "
                "the backend; the latter is what actually gets called.",
                agent_model, slug, bare,
            )

    if backend == "vllm" and not configured.startswith("openrouter/"):
        return "vllm", None
    if slug:
        return "api", slug
    raise ValueError(f"agent {agent_model!r} has no OpenRouter route ({_OPENROUTER_REGISTRY_PATH.name}): "
                     "run it with --agent-backend vllm")
