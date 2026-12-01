"""Stage teacher: the teacher's beliefs over the generated trajectories.

Per agent (``shared.policy_models``, or the one given),
``dra_inference --stage uq --uq-method belief_model --uq-model {teacher}``
(``shared.belief_teacher`` or --belief-teacher) on the ``sft`` or ``val``
split: the teacher belief model over the saved trajectories (the uq run
``belief_model/{teacher}``, ``uq/belief_model/{teacher}/`` of the run), the
SFT samples of stage filter, and its evaluation (s_T against y) in the
run's ``eval/metrics.md`` (``uq_method`` ``belief_model/{teacher}``).  The
uq stage is pinned to the gold beliefs
(``--belief-source gold``), the beliefs every chain of training starts
from (``chain.gold_belief_source``).  The ``rl`` split needs no teacher.
The stage resumes (the queries already done are skipped) and runs only
over finished trajectories; ``limit`` caps the queries it runs.  A
training dataset not built yet is skipped with a warning.

The stage first banks the gold beliefs of every query of the dataset,
every split (``bank_teacher_beliefs``): made from the dataset's
annotation with the teacher's texts, as trqa_test's at inference (the
TRQA datasets: their members; infoseek_hard, frames, webshaper: their facts).  They are
the gold beliefs of training (``runs.read_gold_rows``), the rl split's
included, which gets no teacher run; the uq stage then reads them
from the bank (the same bank and keys).  On the datasets of ``filter.sft_init_datasets`` it also
banks the teacher's silver init beliefs (from the question alone) of the
sft and val queries, the targets of the init samples.
"""

from typing import List, Optional

from ..shared.config import TrainingConfig
from ..shared.inference import belief_uq_dir, check_belief_source, run_dra_inference
from ..shared.runs import dataset_built, find_run, not_built_message

#: The splits whose trajectories get the teacher's beliefs (and whose
#: queries give the init samples: ``filtering.samples.SETS``).
TEACHER_SPLITS = ("sft", "val")


def bank_teacher_beliefs(dataset: str, teacher: str, with_silver: bool) -> None:
    """Bank the beliefs of the queries of *dataset* as the uq stage's belief
    model on the *teacher* makes them; the ones banked already are kept
    (``prepare_beliefs``).  Gold: made from the dataset's annotation with
    the teacher's texts, for the queries of every split with an annotation
    line holding facts.  *with_silver*: also the teacher's silver init
    beliefs (from the question alone) of the sft and val queries, the
    targets of the init samples (``filter.sft_init_datasets``)."""
    from uncertainty_quantification.methods.belief_model import build_belief_source, prepare_beliefs
    from indexing_corpus_dataset.shared.dataset_loaders import load_queries
    from indexing_corpus_dataset.shared.layout import (
        ALL_SPLIT, DATASET_SPECS, SILVER_BELIEFS, annotations_path, dataset_root,
    )
    from indexing_corpus_dataset.training_datasets.annotation.facts import read
    from utils.models import BELIEF_MODEL_TO_LLM

    spec = DATASET_SPECS[dataset]
    model = BELIEF_MODEL_TO_LLM[teacher]
    every = load_queries(dataset_root(dataset), ALL_SPLIT, spec.query_key, dataset=dataset)
    runs = []
    annotated = {qid for qid, item in read(annotations_path(dataset)).items() if item.get("facts")}
    gold = {qid: q for qid, q in every.items() if qid in annotated}
    if gold:
        runs.append(("gold beliefs", "every split", gold, build_belief_source(
            dataset, ALL_SPLIT, belief_model=model, max_beliefs=spec.max_beliefs, fallback=False)))
    if with_silver:
        init_queries = {qid: q for split in TEACHER_SPLITS
                        for qid, q in load_queries(dataset_root(dataset), split, spec.query_key,
                                                   dataset=dataset).items()}
        runs.append(("silver init beliefs", "/".join(TEACHER_SPLITS), init_queries, build_belief_source(
            dataset, ALL_SPLIT, belief_model=model, max_beliefs=spec.max_beliefs, belief_source=SILVER_BELIEFS)))
    for what, splits, queries, source in runs:
        print(f"\n[stage teacher] {dataset}: the teacher's {what} of {len(queries)} queries ({splits})")
        result = prepare_beliefs(source, queries)
        if result["failed"]:
            print(f"[stage teacher] {dataset}: {len(result['failed'])} queries without {what} (asked again by "
                  "the next run); training leaves them out")


def run_teacher(cfg: TrainingConfig, dataset: str, split: str, policy_models: List[str],
                limit: Optional[int]) -> None:
    from indexing_corpus_dataset.shared.dataset_loaders import load_queries
    from indexing_corpus_dataset.shared.layout import BUILT_DATASETS, DATASET_SPECS, GOLD_BELIEFS, dataset_root
    from utils.run_files import scan_queries
    from evaluation.shared.files import METRICS_FILE

    if dataset not in BUILT_DATASETS:
        raise SystemExit(f"--dataset {dataset}: stage teacher runs on a training dataset ({sorted(BUILT_DATASETS)})")
    if split not in TEACHER_SPLITS:
        raise SystemExit(f"--subset {split}: the teacher runs on {list(TEACHER_SPLITS)} only "
                         "(the rl split needs the trajectories only)")
    if not dataset_built(dataset):
        print(f"[stage teacher] WARNING {not_built_message(dataset)}")
        return
    teacher = cfg.shared.belief_teacher
    bank_teacher_beliefs(dataset, teacher, with_silver=dataset in cfg.filter.sft_init_datasets)
    queries = load_queries(dataset_root(dataset), split, DATASET_SPECS[dataset].query_key, dataset=dataset)
    for policy in policy_models:
        run_dir = find_run(cfg.inference_output, dataset, split, cfg.shared.retriever, policy)
        if run_dir is None:
            print(f"\n[stage teacher] {dataset}/{split}/{policy}: no run; run --stage generate on this split first")
            continue
        finished = len(set(scan_queries(run_dir)[0]) & set(queries))
        print(f"\n[stage teacher] {dataset}/{split}/{policy}: teacher {teacher} over {finished} finished "
              f"trajectories ({len(queries) - finished} of {len(queries)} queries without one)")
        check_belief_source(run_dir, dataset, teacher, GOLD_BELIEFS)
        run_dra_inference(cfg, stage="uq", dataset=dataset, subset=split, policy_model=policy,
                          uq_model=teacher, belief_source=GOLD_BELIEFS, limit=limit)
        print(f"[stage teacher] {dataset}/{split}/{policy}: teacher beliefs in "
              f"{belief_uq_dir(run_dir, teacher).relative_to(run_dir)}/, s_T against y in {run_dir / METRICS_FILE}")
