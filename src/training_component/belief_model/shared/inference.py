"""The dra_inference call of stage teacher: the inference pipeline itself,
run as a child process with the training's settings as its flags
(``data_component.training_runs.inference.run_dra_inference``; nothing of the pipeline is
repeated here).

Stage teacher runs dra_inference's uq stage with the
belief model (:data:`UQ_METHOD`), the method training trains, and the
agent's verbalized confidence (:data:`BASELINE_UQ_METHODS`), a baseline
with no LLM call, scored in the same ``eval/metrics.md`` for comparison.
Training reads the belief model's files only, those of the uq run
``belief_model/{label}_{source}`` (:func:`belief_uq_run`; *label*: the model
on its backend, ``utils.models.uq_model_label``, e.g. ``qwen3.8_27b_vllm``;
*source*: the effective belief source, gold or silver).
"""

from pathlib import Path
from typing import List, Optional

from data_component.training_runs.inference import run_dra_inference

from .config import TrainingConfig

#: The uncertainty method training trains: the belief model (run by the
#: stage teacher, dra_inference ``--uq-method``).
UQ_METHOD = "belief_model"

#: The baselines stage teacher runs next to :data:`UQ_METHOD`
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


def run_uq_stage(cfg: TrainingConfig, *, dataset: str, subset: str, agent_model: str, uq_model: str,
                 belief_source: Optional[str] = None, limit: Optional[int] = None,
                 query_ids: Optional[List[str]] = None) -> None:
    """``dra_inference.py --stage uq`` on *subset* of *dataset* over
    *agent_model*'s generated run: ``--uq-method
    belief_model,verbalized_confidence`` (:data:`UQ_METHOD` and
    :data:`BASELINE_UQ_METHODS`), the belief model on *uq_model* (a label:
    ``--uq-model`` and the backend of ``utils.models.split_uq_model_label``,
    passed as dra_inference's hidden ``uq_backend`` override, so every
    method of the call runs there), with ``--belief-source {belief_source}``
    when given, so the inference config's ``belief_source`` does not decide
    it.  The ``uq_stage`` settings are its workers and logs.  *query_ids*:
    only these queries (None: every query of the split).  Stops when it
    fails."""
    from utils.models import split_uq_model_label

    name, backend = split_uq_model_label(uq_model)
    extra = ["--uq-method", ",".join((UQ_METHOD,) + BASELINE_UQ_METHODS), "--uq-model", name, "--uq-backend", backend]
    if belief_source is not None:
        extra += ["--belief-source", belief_source]
    run_dra_inference(cfg.runs, stage="uq", dataset=dataset, subset=subset, agent_model=agent_model,
                      workers=cfg.uq_stage.workers, quiet=cfg.uq_stage.quiet, extra=extra, limit=limit,
                      query_ids=query_ids, tag="[train_belief_model]")
