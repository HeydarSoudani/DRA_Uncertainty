"""Stage evaluate: a belief model on saved runs.

``dra_inference --stage uq --uq-method belief_model,verbalized_confidence
--uq-model {name}`` on the generated run of each agent (``--agent-model``,
a comma list; empty: ``shared.agent_models``): the belief model
over the saved trajectories (``uq/belief_model/{name}_{source}/``, source gold or silver), then its
evaluation, added to the run's ``eval/metrics.md`` next to the other uq
runs (``uq_method`` ``belief_model/{name}_{source}``: s_T AUROC, Brier and ECE
against y, the belief measures), with the agent's verbalized confidence
as the baseline (``shared.inference.BASELINE_UQ_METHODS``; no LLM call,
skipped once done).  *name* is any ``--uq-model`` of dra_inference: a
trained one (``{student}_sft_{run}``: a finished SFT sweep run;
``{student}_rl``, ``{student}_rl_own_init``; served from its checkpoint on
local vLLM) or a prompted one (the
baselines).  The runs must be generated (stage generate for the training
datasets' val split; the test sets' own runs otherwise).  Several
--subset splits run one after the other, in the given order, all
checked before any runs.  On a training
dataset without --subset the val split is evaluated; a training dataset
not built yet is skipped with a warning.

The beliefs are pinned (``--belief-source``) to the ones the model was
trained from: gold (the starting beliefs of the teacher's replies, of
SFT and of RL run ``rl``), silver for the RL run ``rl_own_init`` (its own
init call on the question, which is the silver extraction at inference).
The choice matters on trqa_test and the training datasets only; elsewhere
dra_inference uses the dataset's own beliefs.  A model's files of a run
made from the other source stop the stage (``check_belief_source``): the
uq stage would replace them.
"""

from typing import List, Optional

from indexing_corpus_dataset.shared.layout import (
    BUILT_DATASETS, DATASET_SPECS, GOLD_BELIEFS, SILVER_BELIEFS, resolve_split_id,
)
from utils.models import TRAINED_BELIEF_RUNS, UQ_MODEL_ROUTES, resolve_uq_model, trained_belief_checkpoint, uq_model_label

from ..shared.config import OWN_INIT, RL_RUNS, TrainingConfig
from ..shared.inference import check_belief_source, run_dra_inference
from ..shared.runs import dataset_built, find_run, not_built_message

#: The split stage evaluate takes on a training dataset when --subset is not given.
EVAL_SPLIT = "val"


def run_evaluation(cfg: TrainingConfig, belief_model: str, dataset: str, subsets: Optional[List[str]],
                   agent_models: List[str], limit: Optional[int]) -> None:
    if dataset in BUILT_DATASETS:
        if not dataset_built(dataset):
            print(f"[stage evaluate] WARNING {not_built_message(dataset)}")
            return
        if subsets is None:
            subsets = [EVAL_SPLIT]
            print(f"[stage evaluate] {dataset}: no --subset, evaluating the {EVAL_SPLIT} split")
    if belief_model not in UQ_MODEL_ROUTES:
        raise SystemExit(f"--belief-model {belief_model}: expected a --uq-model of dra_inference, "
                         f"one of {sorted(UQ_MODEL_ROUTES)}")
    backend = cfg.uq_stage.eval_backend
    try:
        resolve_uq_model(belief_model, backend)
    except ValueError as exc:
        raise SystemExit(f"--belief-model {belief_model} on uq_stage.eval_backend {backend}: {exc}")
    label = uq_model_label(belief_model, backend)
    if belief_model in TRAINED_BELIEF_RUNS:
        checkpoint = trained_belief_checkpoint(*TRAINED_BELIEF_RUNS[belief_model])
        if not (checkpoint / "config.json").exists():
            raise SystemExit(f"--belief-model {belief_model}: no checkpoint at {checkpoint}; train it first "
                             "(--stage sft for the sft runs, --stage rl for rl)")
    own_init = TRAINED_BELIEF_RUNS.get(belief_model, (None, None))[1] == RL_RUNS[OWN_INIT]
    belief_source = SILVER_BELIEFS if own_init else GOLD_BELIEFS
    splits = []
    for subset in subsets or [None]:
        try:
            splits.append((subset, resolve_split_id(dataset, DATASET_SPECS[dataset].dataset_year, subset)))
        except ValueError as exc:
            raise SystemExit(f"--subset {subset}: {exc}")
    for subset, split in splits:
        for agent_model in agent_models:
            print(f"\n[stage evaluate] {label} on {dataset}" + (f"/{subset}" if subset else "") + f", agent {agent_model}, "
                  f"{belief_source} beliefs")
            check_belief_source(find_run(cfg.inference_output, dataset, split, cfg.shared.retriever, agent_model,
                                      cfg.shared.agent_backend),
                                dataset, label, belief_source)
            run_dra_inference(cfg, stage="uq", dataset=dataset, subset=subset, agent_model=agent_model,
                              uq_model=label, belief_source=belief_source, limit=limit)
