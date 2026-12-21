"""Stage teacher: the teacher agent's trajectories on the training datasets.

``dra_inference --stage generate --agent-model {shared.dra_teacher}
--agent-backend {shared.teacher_backend} --belief-model {shared.belief_model}``
on the ``train`` or ``val`` split of a training dataset (several splits: one
after the other, in the given order, all checked before any runs).  The run
is the inference pipeline itself (``data_component.training_runs.inference.
run_dra_inference``): the teacher thinks, searches and reads the belief the
frozen belief model holds after every search (its server beside the
agent's, or OpenRouter with ``shared.belief_backend: api``), and its answers
are judged (the run's ``eval/generation/accuracy.jsonl``: y).  With
``shared.belief_model: none`` it runs without the block (the control).

Per query the run saves the trajectory, the conversation as sent
(``chat/{qid}.json``: the SFT sample of stage samples_prepare) and, with a
belief model, its records (``belief_live/{qid}.jsonl``).  The stage resumes
(finished queries are skipped); ``limit`` caps the queries it runs (the next
N not done yet).  A training dataset not built yet is skipped with a warning.
"""

from typing import List, Optional

from data_component.training_runs.inference import run_dra_inference
from data_component.training_runs.runs import dataset_built, not_built_message

from ..shared.config import NO_BELIEF, TrainingConfig
from ..shared.runs import teacher_run_dir

TAG = "[train_dra_model]"


def belief_flags(cfg: TrainingConfig) -> List[str]:
    """The dra_inference flags of the agent's belief model: ``--belief-model``
    and, with one, its backend (the hidden ``uq_backend`` override)."""
    if not cfg.with_belief:
        return ["--belief-model", NO_BELIEF]
    return ["--belief-model", cfg.shared.belief_model, "--uq-backend", cfg.shared.belief_backend]


def run_teacher(cfg: TrainingConfig, dataset: str, splits: List[str], limit: Optional[int]) -> None:
    from data_component.layout import BUILT_DATASETS, TRAINING_SPLITS

    if dataset not in BUILT_DATASETS:
        raise SystemExit(f"--dataset {dataset}: stage teacher runs on a training dataset ({sorted(BUILT_DATASETS)})")
    for split in splits:
        if split not in TRAINING_SPLITS:
            raise SystemExit(f"--subset {split}: the teacher runs on {list(TRAINING_SPLITS)} only")
    if not dataset_built(dataset):
        print(f"[stage teacher] WARNING {not_built_message(dataset)}")
        return
    for split in splits:
        run_dir = teacher_run_dir(cfg, dataset, split)
        print(f"\n[stage teacher] {dataset}/{split}: teacher {cfg.shared.dra_teacher} "
              f"({cfg.shared.teacher_backend}), belief model {cfg.belief_label} -> {run_dir}", flush=True)
        run_dra_inference(cfg.teacher_runs, stage="generate", dataset=dataset, subset=split,
                          agent_model=cfg.shared.dra_teacher, workers=cfg.generate_stage.workers,
                          quiet=cfg.generate_stage.quiet, extra=belief_flags(cfg), limit=limit, tag=TAG)
        print(f"[stage teacher] {dataset}/{split}: trajectories, conversations (chat/) and y "
              f"(eval/generation/accuracy.jsonl) in {run_dir}", flush=True)
