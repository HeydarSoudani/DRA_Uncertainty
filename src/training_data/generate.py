"""Stage generate: the frozen agents' trajectories on a training dataset split.

Per split (``train`` or ``val``, in the given order; all checked before any
runs) and per agent (``--agent-model``, a comma list; empty:
``runs.agent_models``), ``dra_inference --stage generate`` on the split:
the agent's trajectories and the judged correctness of its answers
(``eval/generation/``), the y of training.  The stage resumes (the queries
already done are skipped); ``limit`` caps the queries it runs (the next N
not generated yet).  Then the statistics of the runs of the split
(``stats``).  The runs are what every training pipeline reads: belief
model training runs its teacher over them and trains on both (its stages
teacher and samples_prepare).  A training dataset not built yet is skipped
with a warning.
"""

from typing import List, Optional

from .config import TrainingDataConfig
from .inference import run_dra_inference
from .runs import dataset_built, not_built_message
from .stats import run_stats


def run_generate(cfg: TrainingDataConfig, dataset: str, splits: List[str], agent_models: List[str],
                 limit: Optional[int]) -> None:
    from indexing_corpus_dataset.shared.layout import BUILT_DATASETS, TRAINING_SPLITS

    if dataset not in BUILT_DATASETS:
        raise SystemExit(f"--dataset {dataset}: stage generate runs on a training dataset ({sorted(BUILT_DATASETS)})")
    for split in splits:
        if split not in TRAINING_SPLITS:
            raise SystemExit(f"--subset {split}: expected one of {list(TRAINING_SPLITS)}")
    if not dataset_built(dataset):
        print(f"[stage generate] WARNING {not_built_message(dataset)}")
        return
    for split in splits:
        for agent_model in agent_models:
            print(f"\n[stage generate] {dataset}/{split}/{agent_model}: generate")
            run_dra_inference(cfg.runs, stage="generate", dataset=dataset, subset=split, agent_model=agent_model,
                              workers=cfg.generate.workers, quiet=cfg.generate.quiet, limit=limit)
        run_stats(cfg, [dataset], split, agent_models)
