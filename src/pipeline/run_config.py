"""The run's settings as the stages write them: the run directory's name and
``run_config.json`` (built, checked against a resumed run, updated).

``run_config.json`` holds every setting that changes what the agent does
(:func:`build_run_config`, the generate stage), the uq stage's settings
per uncertainty quantification run (``uq_methods``, each method's
``UQMethod.settings``) and the evaluation's judge model; the per-query files
carry no run settings.
Reading it: ``utils.run_files.run_config``.
"""

import json as _json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from utils.io import atomic_write_text, file_lock
from utils.run_files.run_config import RUN_CONFIG_FILE, UQ_CONFIG_SECTION, read_run_config, uq_config_of


def build_run_name_for_pipeline(agent_model: str, llm_model: str, **kwargs) -> str:
    """Build a consistent output directory name for the current pipeline run.

    Template: {agent_name}_{backend}_{model}
    e.g. ``glm_api_glm-4.7-flash``, ``oss_20b_vllm_gpt-oss-20b`` or
    ``react_wo_plan_vllm_qwen3.6-35b-a3b-fp8``.  *agent_model* is the CLI
    ``--agent-model`` name (``oss_20b``, not the internal alias ``oss``).
    Dataset/retriever/query_key info lives in the parent dataset_dir; the
    fixed searcher config lives in the run_config.json sidecar.
    """
    from utils.models import AGENT_MODEL_ALIAS, resolve_agent_backend, model_display_name

    name = agent_model
    if agent_model == "react":
        name = "react_w_plan" if kwargs.get("use_plan", False) else "react_wo_plan"
    backend, _slug = resolve_agent_backend(agent_model, kwargs["agent_backend"])
    name = f"{name}_{backend}_{model_display_name(llm_model)}"
    if AGENT_MODEL_ALIAS.get(agent_model, agent_model) == "belief_dra":
        # The uncertainty-aware agent: one folder per frozen belief model
        # (--belief-model), and one for its runs without the belief block.
        belief = kwargs.get("agent_belief")
        name += f"_belief-{belief['label']}" if belief else "_nobelief"
    return name


#: Sections of ``run_config.json`` that the trajectories of one run
#: directory share: a generate stage with other values is refused
#: (``check_run_config``), a uq or eval stage with another ``dataset``
#: section too (``check_run_dataset``).  ``uq_methods`` is the uq stage's:
#: ``{run: settings}``, one entry per uq run (``{method}/{model}`` or
#: ``{method}``, the folder ``uq/{run}/``); other settings of a run replace
#: that run's files only (``uq_config_diffs``).
#: ``evaluation`` may change between calls (it only re-judges).
LOCKED_RUN_CONFIG_SECTIONS = ("dataset", "agent", "searcher", "environment")


#: Keys of the locked sections recorded for information only: a path that
#: moves with the data root (another machine, ``$DRA_DATA_ROOT``) while the
#: dataset and split, which name the documents, stay the same; the agent
#: weights' revision (unknown before the first download).  A change is
#: printed (:func:`print_moved_paths`), not refused; a run saved before the
#: key is accepted.
UNLOCKED_RUN_CONFIG_KEYS = {"dataset": ("corpus_path",), "environment": ("weights_revision",)}

#: The top-level key of ``run_config.json`` that lists the generate stage's
#: sessions (one per call that generated queries: its GPUs, the agent
#: server's layout, where the retriever and the index ran, the threads;
#: :func:`add_generate_session`).  Information only: the layout changes
#: with the node, the settings that change the agent's output are locked.
GENERATE_SESSIONS_KEY = "generate_sessions"

#: Packages whose version is recorded (and locked) for every run: the
#: retriever's and the API client's; a vLLM run adds vLLM's (and, for
#: gpt-oss, the Harmony parser's).
RECORDED_PACKAGES = ("torch", "transformers", "sentence-transformers", "faiss-cpu", "openai")


def build_run_config(agent_model: str, llm_model: str, *, dataset: str, split: str,
                     query_key: str, **kwargs) -> Dict[str, Any]:
    """The configuration of a run's generate stage, saved as
    ``run_dir/run_config.json`` (:func:`check_run_config`).

    Every setting that changes what the agent does is here, with defaults
    resolved, so the run directory's name stays short and the per-query
    files carry no run settings; the uq stage adds its own section
    (``uq_methods``).  *agent_model* is the CLI
    ``--agent-model`` name (``oss_20b``, not the internal alias ``oss``);
    ``max_output_tokens_total`` is the value the agent uses
    (:func:`utils.models.effective_max_output_tokens`).
    """
    from utils.models import (
        AGENT_TOP_LOGPROBS, agent_sampling, agent_tokens_per_call,
        effective_max_output_tokens, model_display_name, resolve_agent_backend,
    )

    backend, slug = resolve_agent_backend(agent_model, kwargs["agent_backend"])
    # Every agent sends its own sampling settings (not the run's
    # temperature): recorded as sent.
    sampling = agent_sampling(agent_model)
    max_output_tokens = effective_max_output_tokens(agent_model, kwargs["max_output_tokens_total"])
    config = _run_config(agent_model, llm_model, backend, slug, sampling, max_output_tokens,
                         dataset=dataset, split=split, query_key=query_key, **kwargs)
    from utils.models import AGENT_MODEL_ALIAS
    if AGENT_MODEL_ALIAS.get(agent_model, agent_model) == "belief_dra":
        # The frozen belief model whose belief the agent reads every turn
        # (None: its run without the block); locked with the agent section.
        config["agent"]["belief"] = agent_belief_section(kwargs.get("agent_belief"), dataset,
                                                         kwargs.get("max_beliefs"))
    return config


#: The beliefs of the uncertainty-aware agent's belief model: made by the
#: model from the question (silver), never from the dataset's annotations,
#: which would show the agent the structure of the gold answer.
AGENT_BELIEF_SOURCE = "silver"


def agent_belief_section(belief: Optional[Dict[str, Any]], dataset: str,
                         max_beliefs: Optional[int]) -> Optional[Dict[str, Any]]:
    """The ``agent.belief`` section of a run of the uncertainty-aware agent:
    its belief model (*belief*: ``--belief-model``'s route, ``name``,
    ``model``, ``label``, ``backend``), the source of its beliefs, the
    belief cap, the schema of its records and the OpenRouter hosts of its
    calls; None without a belief model."""
    if not belief:
        return None
    from data_component.layout import effective_belief_source
    from uncertainty_quantification.methods.belief_model.method import SCHEMA_VERSION
    from uncertainty_quantification.shared.uq_llm import precision_pin
    return {
        "name": belief["name"], "model": belief["model"], "label": belief["label"], "backend": belief["backend"],
        "belief_source": AGENT_BELIEF_SOURCE,
        "belief_source_effective": effective_belief_source(AGENT_BELIEF_SOURCE, dataset),
        "max_beliefs": max_beliefs,
        "schema_version": SCHEMA_VERSION,
        "openrouter_provider": precision_pin(belief["model"]),
    }


def _run_config(agent_model: str, llm_model: str, backend: str, slug: Optional[str], sampling: Dict[str, Any],
                max_output_tokens: int, *, dataset: str, split: str, query_key: str, **kwargs) -> Dict[str, Any]:
    """:func:`build_run_config`'s sections."""
    from utils.models import AGENT_TOP_LOGPROBS, agent_tokens_per_call, model_display_name
    return {
        "dataset": {
            "dataset": dataset,
            "split": split,
            "query_key": query_key,
            "min_relevance_score": kwargs.get("min_relevance_score"),
            # The documents the agent searched (information, not locked:
            # UNLOCKED_RUN_CONFIG_KEYS).
            "corpus_path": kwargs.get("corpus_path"),
        },
        "agent": {
            "model": agent_model,
            "backend": backend,
            "openrouter_slug": slug,
            "llm_model": llm_model,
            "model_display": model_display_name(llm_model),
            "temperature": sampling["temperature"],
            # Every sampling setting of the agent's requests (both backends);
            # a call that sends its own (a writer, a helper call, a forced
            # answer) is the agent's code.
            "sampling": sampling,
            # Logprobs saved per generated token (logprobs/{qid}.npz; vLLM only).
            "top_logprobs": AGENT_TOP_LOGPROBS if backend == "vllm" else 0,
            # The date gpt-oss's prompt states on vLLM (the run's first day;
            # an API host states its own).
            "prompt_date": kwargs.get("prompt_date"),
            "use_plan": kwargs.get("use_plan", False),
            "max_iteration": kwargs.get("max_iteration"),
            "max_passage_tokens": kwargs.get("max_passage_tokens"),
            # max_tokens of a call that passes none (utils.models.agent_tokens_per_call).
            "llm_max_tokens_per_call": agent_tokens_per_call(agent_model, max_output_tokens),
            "max_output_tokens_total": max_output_tokens,
            "max_extend_steps": kwargs.get("max_extend_steps"),
            "hard_mode": kwargs.get("hard_mode"),
        },
        "searcher": {
            "retriever_name": kwargs.get("retriever_name", "e5"),
            "top_k": kwargs.get("top_k"),
            "seen_top_k": kwargs.get("seen_top_k"),
            "rerank_top_k": kwargs.get("rerank_top_k"),
            "post_retrieval_reranker_name": kwargs.get("post_retrieval_reranker_name", "null"),
            "post_fusion_reranker_name": kwargs.get("post_fusion_reranker_name", "null"),
            "retrieval_input": kwargs.get("retrieval_input", "subquery"),
            "post_fusion_reranker_input": kwargs.get("post_fusion_reranker_input", "original_query"),
        },
        # The OpenRouter hosts the agent's calls are pinned to (API runs;
        # information, not a locked section: the pin is code).  The hosts
        # that served each query: its trajectory meta line (served_by).
        "openrouter_provider": _openrouter_provider(agent_model, backend),
        # The software and the agent server's settings (locked; the weights'
        # revision is information).
        "environment": run_environment(agent_model, llm_model, backend),
        "evaluation": {
            "judge_model": kwargs.get("judge_model"),
        },
    }


def _openrouter_provider(agent_model: str, backend: str) -> Optional[Dict[str, Any]]:
    """The host pin of the agent's OpenRouter calls, None when it has none
    (an agent without one, or served by vLLM)."""
    from utils.models import AGENT_OPENROUTER_PROVIDER, AGENT_MODEL_ALIAS
    pin = AGENT_OPENROUTER_PROVIDER.get(AGENT_MODEL_ALIAS.get(agent_model, agent_model))
    return dict(pin) if backend == "api" and pin else None


def run_environment(agent_model: str, llm_model: str, backend: str) -> Dict[str, Any]:
    """The ``environment`` section: the versions of :data:`RECORDED_PACKAGES`
    (and vLLM's for a vLLM run, the Harmony parser's for gpt-oss), and the
    agent server's settings (a vLLM run: its registry spec and the weights'
    revision)."""
    from reasoner_component.vllm_server.registry import server_spec, weights_revision
    from utils.models import AGENT_MODEL_ALIAS, agent_server_model

    agent = AGENT_MODEL_ALIAS.get(agent_model, agent_model)
    names = list(RECORDED_PACKAGES)
    server = None
    revision = None
    if backend == "vllm":
        names.append("vllm")
        if agent == "oss":
            # The Harmony parser (module openai_harmony); its package is
            # oss-harmony since vLLM 0.34 (openai-harmony before).
            names.append("oss-harmony")
        spec = server_spec(agent_server_model(agent, llm_model))
        if spec is not None:
            server = {"model": spec.model, "max_model_len": spec.max_model_len, "max_num_seqs": spec.max_num_seqs,
                      "enable_prefix_caching": spec.enable_prefix_caching, "enforce_eager": spec.enforce_eager,
                      "dtype": spec.dtype, "tool_parser": spec.tool_parser,
                      "reasoning_parser": spec.reasoning_parser, "tool_strict_level": spec.tool_strict_level,
                      "extra_args": list(spec.extra_args)}
            revision = weights_revision(spec.model)
    return {"packages": {name: _package_version(name) for name in names},
            "agent_server": server, "weights_revision": revision}


def _package_version(name: str) -> Optional[str]:
    """The installed version of the package *name*; None when it is not installed."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def prompt_date(run_dir: Union[str, Path], agent_model: str, agent_backend: str) -> Optional[str]:
    """The date gpt-oss's prompt states on the run's vLLM server
    (``VLLM_SYSTEM_START_DATE``): the saved run's, else today; None when the
    run is not gpt-oss on vLLM (its prompt states no date, or the API host
    states its own)."""
    import datetime
    from utils.models import AGENT_MODEL_ALIAS, resolve_agent_backend
    if (AGENT_MODEL_ALIAS.get(agent_model, agent_model) != "oss"
            or resolve_agent_backend(agent_model, agent_backend)[0] != "vllm"):
        return None
    saved = (read_run_config(run_dir).get("agent") or {}).get("prompt_date")
    return saved or datetime.date.today().isoformat()


def add_generate_session(run_dir: Union[str, Path], session: Dict[str, Any]) -> None:
    """Append *session* (``pipeline.resources.GeneratePlan.session``) with
    its start time to the run's :data:`GENERATE_SESSIONS_KEY` list."""
    import datetime
    path = Path(run_dir) / RUN_CONFIG_FILE
    with file_lock(path):
        saved = _require_run_config(run_dir)
        saved.setdefault(GENERATE_SESSIONS_KEY, []).append(
            {"started": datetime.datetime.now().isoformat(timespec="seconds"), **session})
        _write(path, saved)


def run_config_diffs(old: Dict[str, Any], new: Dict[str, Any],
                     sections=LOCKED_RUN_CONFIG_SECTIONS) -> List[str]:
    """``section.key: old -> new`` for every key of *sections* that differs
    (the keys of ``UNLOCKED_RUN_CONFIG_KEYS`` left out)."""
    diffs = []
    for section in sections:
        a, b = old.get(section) or {}, new.get(section) or {}
        skip = UNLOCKED_RUN_CONFIG_KEYS.get(section, ())
        diffs += [f"{section}.{k}: {a.get(k)!r} -> {b.get(k)!r}"
                  for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]
    return diffs


def print_moved_paths(old: Dict[str, Any], new: Dict[str, Any]) -> None:
    """Print each key of ``UNLOCKED_RUN_CONFIG_KEYS`` whose saved value
    (*old*, when it has one) differs from this call's (*new*)."""
    for section, keys in UNLOCKED_RUN_CONFIG_KEYS.items():
        a, b = old.get(section) or {}, new.get(section) or {}
        for k in keys:
            if a.get(k) is not None and a.get(k) != b.get(k):
                print(f"[WARN] {section}.{k} of the run: {a.get(k)!r}; this call has {b.get(k)!r}."
                      + (" It must hold the same documents." if k == "corpus_path" else ""))


def _write(path: Path, config: Dict[str, Any]) -> None:
    atomic_write_text(path, _json.dumps(config, indent=2))


def check_run_config(run_dir: Union[str, Path], config: Dict[str, Any]) -> None:
    """Write *config* (:func:`build_run_config`) to ``run_dir/run_config.json``,
    keeping its uq section and its generate sessions; when the run directory already has one (a
    resumed run), first check that the locked sections
    (:data:`LOCKED_RUN_CONFIG_SECTIONS`) are unchanged, so every query of
    the directory ran with the same settings.  Raises SystemExit with the
    differences otherwise.  Every writer of the file holds its lock
    (``utils.io.file_lock``), so stages running at once lose no update."""
    path = Path(run_dir) / RUN_CONFIG_FILE
    with file_lock(path):
        saved = read_run_config(run_dir)
        if saved:
            print_moved_paths(saved, config)
            diffs = run_config_diffs(saved, config)
            if diffs:
                raise SystemExit(
                    f"{path} was written with other settings than this run's: {'; '.join(diffs)}. "
                    "Its queries would mix both; use the same settings, another --output, or remove the run directory."
                )
        for key in (UQ_CONFIG_SECTION, GENERATE_SESSIONS_KEY):
            if key in saved:
                config = {**config, key: saved[key]}
        _write(path, config)


def uq_config_diffs(run_dir: Union[str, Path], run: str, section: Dict[str, Any]) -> List[str]:
    """How *section* (``UQMethod.settings``) differs from the saved entry of
    the uq run *run* (``key: old -> new``), empty when it is the same or the
    run has none.  Reads only."""
    old = uq_config_of(read_run_config(run_dir), run)
    if old is None:
        return []
    return run_config_diffs({run: old}, {run: section}, sections=(run,))


def _require_run_config(run_dir: Union[str, Path]) -> Dict[str, Any]:
    """The run's ``run_config.json``; SystemExit when it has none."""
    saved = read_run_config(run_dir)
    if not saved:
        raise SystemExit(f"No run in {run_dir} (no run_config.json): run --stage generate first.")
    return saved


def set_uq_config(run_dir: Union[str, Path], run: str, section: Dict[str, Any]) -> None:
    """Set the entry of the uq run *run* in the run's ``run_config.json`` to
    *section* (``UQMethod.settings``); the other runs' entries are kept.
    The run must have a ``run_config.json`` (the generate stage's).  The uq
    stage calls it after removing the run's files of other settings
    (:func:`uq_config_diffs`), so an entry never names settings its files
    were not made with."""
    path = Path(run_dir) / RUN_CONFIG_FILE
    with file_lock(path):
        saved = _require_run_config(run_dir)
        runs = saved.setdefault(UQ_CONFIG_SECTION, {})
        if runs.get(run) != section:
            runs[run] = section
            _write(path, saved)


def check_run_dataset(run_dir: Union[str, Path], config: Dict[str, Any]) -> None:
    """The uq and eval stages: stop when the ``dataset`` section of
    *config* (:func:`build_run_config`, from this call's settings) differs
    from the run's.  These stages read the saved run with this call's
    qrels and corpus, which must be the generate stage's (a moved corpus
    path is printed, :func:`print_moved_paths`)."""
    saved = _require_run_config(run_dir)
    print_moved_paths(saved, config)
    diffs = run_config_diffs(saved, config, sections=("dataset",))
    if diffs:
        raise SystemExit(f"{Path(run_dir) / RUN_CONFIG_FILE} was generated with other dataset settings than "
                         f"this call's: {'; '.join(diffs)}. Use the generate stage's settings.")


def update_run_config_evaluation(run_dir: Union[str, Path], config: Dict[str, Any]) -> None:
    """Set the ``evaluation`` section of the run's ``run_config.json`` to
    *config*'s (the uq and eval stages: the section that may change
    between calls); the other sections are left as they are.  A run without
    the file is left alone."""
    path = Path(run_dir) / RUN_CONFIG_FILE
    if not path.exists():
        return
    with file_lock(path):
        saved = read_run_config(run_dir)
        if saved.get("evaluation") != config["evaluation"]:
            saved["evaluation"] = config["evaluation"]
            _write(path, saved)
