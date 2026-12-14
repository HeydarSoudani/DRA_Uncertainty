"""dra_inference calls of the stages generate, teacher and evaluate: the inference pipeline itself, run
as a child process with the training's settings as its flags (nothing of
the pipeline is repeated here).

The stages teacher and evaluate run dra_inference's uq stage with the
belief model (:data:`UQ_METHOD`), the method training trains, and the
agent's verbalized confidence (:data:`BASELINE_UQ_METHODS`), a baseline
with no LLM call, scored in the same ``eval/metrics.md`` for comparison.
Training reads the belief model's files only, those of the uq run
``belief_model/{label}_{source}`` (:func:`belief_uq_run`; *label*: the model
on its backend, ``utils.models.uq_model_label``, e.g. ``qwen3.8_27b_vllm``;
*source*: the effective belief source, gold or silver).
"""

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from .config import REPO_ROOT, TrainingConfig

DRA_INFERENCE = REPO_ROOT / "experiments" / "inference" / "dra_inference.py"

#: The uncertainty method training trains: the belief model (run by the
#: stages teacher and evaluate, dra_inference ``--uq-method``).
UQ_METHOD = "belief_model"

#: The baselines the stages teacher and evaluate run next to :data:`UQ_METHOD`
#: in the same uq call, for comparison (no LLM call; skipped by dra_inference
#: on a dataset not of their task).  Nothing of training reads their files.
BASELINE_UQ_METHODS = ("verbalized_confidence",)


def belief_uq_run(model: str, dataset: str, belief_source: str) -> str:
    """The uq run of the belief model on *model* (a uq model label,
    ``{--uq-model}_{backend}``) with *belief_source* beliefs on *dataset*
    (``BeliefModelUQ.run_name``, e.g. ``belief_model/qwen3.8_27b_vllm_gold``):
    its folder under the run's ``uq/``, its key in ``run_config.json``'s
    ``uq_methods`` and its ``uq_method`` in ``eval/metrics.md``."""
    from uncertainty_quantification import method_class
    return method_class(UQ_METHOD).run_name(model, dataset, {"belief_source": belief_source})


def belief_uq_dir(run_dir: Path, model: str, dataset: str, belief_source: str) -> Path:
    """The folder of :func:`belief_uq_run` in *run_dir*."""
    from utils.run_files import uq_dir
    return uq_dir(run_dir, belief_uq_run(model, dataset, belief_source))


def belief_schema_version() -> int:
    """The schema of the belief model's files (``BeliefModelUQ.schema_version``)."""
    from uncertainty_quantification import method_class
    return method_class(UQ_METHOD).schema_version


def check_belief_source(run_dir: Optional[Path], dataset: str, model: str, belief_source: str) -> None:
    """Stop when the run's belief model files on *model* were made from
    other beliefs than *belief_source* gives on *dataset* (the effective
    source: on a dataset without the choice both give its own beliefs):
    the uq stage would remove them (other settings of a uq run replace its
    files) and the other source's results would be lost.  Nothing to
    check without a run or files."""
    from indexing_corpus_dataset.shared.layout import effective_belief_source
    from utils.run_files.run_config import read_run_config, uq_config_of

    if run_dir is None:
        return
    saved = uq_config_of(read_run_config(run_dir), belief_uq_run(model, dataset, belief_source)) or {}
    old = saved.get("belief_source_effective")
    new = effective_belief_source(belief_source, dataset)
    if old is not None and old != new:
        raise SystemExit(
            f"{belief_uq_dir(run_dir, model, dataset, belief_source)}: made from {old} beliefs; a run with {new} beliefs "
            f"would remove those files (one belief source per model and run). Move or remove the folder "
            f"and its entry {belief_uq_run(model, dataset, belief_source)!r} in run_config.json uq_methods first.")


def run_dra_inference(cfg: TrainingConfig, *, stage: str, dataset: str, subset: Optional[str], agent_model: str,
                      uq_model: Optional[str] = None, belief_source: Optional[str] = None,
                      limit: Optional[int] = None, query_ids: Optional[List[str]] = None) -> None:
    """``dra_inference.py --stage {stage}`` (generate or uq) on *subset*
    of *dataset* with *agent_model*'s run.  The uq stage runs
    ``--uq-method belief_model,verbalized_confidence`` (:data:`UQ_METHOD`
    and :data:`BASELINE_UQ_METHODS`), the belief model on *uq_model* (a
    label: ``--uq-model`` and the backend of
    ``utils.models.split_uq_model_label``, passed as dra_inference's hidden
    ``uq_backend`` override, so every method of the call runs there), with ``--belief-source {belief_source}`` when given, so
    the inference config's ``belief_source`` does not decide it.  The
    generate stage takes the ``generate`` settings, the uq stage the
    ``uq_stage`` ones.  *query_ids*: only these queries (``--query-ids-file``,
    a temporary file; None: every query of the split).  Stops when it fails."""
    cmd = [sys.executable, str(DRA_INFERENCE), "--stage", stage, "--config", str(cfg.inference_config_path),
           "--dataset", dataset, "--agent-model", agent_model, "--agent-backend", cfg.shared.agent_backend,
           "--retriever", cfg.shared.retriever]
    if subset is not None:
        cmd += ["--subset", subset]
    if stage == "generate":
        if cfg.generate.workers is not None:
            cmd += ["--workers", str(cfg.generate.workers)]
        quiet = cfg.generate.quiet
    elif stage == "uq":
        if uq_model is None:
            raise ValueError("the uq stage needs a belief model (--uq-model)")
        from utils.models import split_uq_model_label
        name, backend = split_uq_model_label(uq_model)
        cmd += ["--uq-method", ",".join((UQ_METHOD,) + BASELINE_UQ_METHODS), "--uq-model", name,
                "--uq-backend", backend]
        if belief_source is not None:
            cmd += ["--belief-source", belief_source]
        if cfg.uq_stage.workers is not None:
            cmd += ["--workers", str(cfg.uq_stage.workers)]
        quiet = cfg.uq_stage.quiet
    else:
        raise ValueError(f"stage {stage!r}: expected generate or uq")
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if quiet:
        cmd += ["--quiet"]
    ids_file = None
    if query_ids is not None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", prefix="query_ids_", delete=False) as f:
            f.write("".join(f"{qid}\n" for qid in query_ids))
        ids_file = Path(f.name)
        cmd += ["--query-ids-file", str(ids_file)]
    print(f"[train_belief_model] {' '.join(cmd[1:])}", flush=True)
    try:
        done = subprocess.run(cmd, cwd=str(REPO_ROOT))
    finally:
        if ids_file is not None:
            ids_file.unlink(missing_ok=True)
    if done.returncode != 0:
        raise SystemExit(f"dra_inference --stage {stage} failed (exit {done.returncode})")
