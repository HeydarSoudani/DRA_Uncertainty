"""Stage teacher: the teacher's beliefs over the generated trajectories.

Per agent (``--agent-model``, a comma list; empty: ``shared.agent_models``),
``dra_inference --stage uq --uq-method belief_model,verbalized_confidence
--uq-model {name} --uq-backend {backend}`` (``shared.belief_teacher`` or --belief-teacher, on
``shared.teacher_backend``, passed as dra_inference's hidden uq_backend) on the ``sft``, ``rl`` or ``val``
split (several: one after the other, in the given order, all checked before any runs): the teacher belief model over the saved trajectories (the uq run
``belief_model/{teacher}_gold``, ``uq/belief_model/{teacher}_gold/`` of the run;
*teacher*: its label ``{name}_{backend}``, ``TrainingConfig.teacher``), the
SFT samples of stage filter (sft, val; stage filter does not read it on
rl), and its evaluation (s_T against y) in the
run's ``eval/metrics.md`` (``uq_method`` ``belief_model/{teacher}_gold``), next
to the agent's verbalized confidence (``uq/verbalized_confidence/``, uq_method
``verbalized_confidence``; no LLM call), the baseline it is compared with
(``shared.inference.BASELINE_UQ_METHODS``).  The
uq stage is pinned to the gold beliefs
(``--belief-source gold``), the beliefs every chain of training starts
from (``chain.gold_belief_source``).  On the ``rl`` split the teacher is
optional: only its evaluation reads it.
The stage resumes (the queries already done are skipped, except those
saved on silver beliefs whose gold beliefs can now be had: banked since,
or a rejection asked again with retries, ``redo_silver_fallbacks``; not with ``limit``) and runs only
over finished trajectories of the queries with facts (``runs.gold_annotated``,
passed as ``--query-ids-file``: a query without them would run on silver
beliefs, which no training stage uses); ``limit`` caps the queries it
runs.  A training dataset not built yet is skipped with a warning.

Belief init runs per query inside the uq stage, right before the
query's updates: the gold beliefs (made from the dataset's annotation
with the teacher's texts, as trqa_test's at inference; the TRQA datasets:
their members; infoseek_hard, frames, webshaper, openresearcher: their facts) are read
from the dataset's gold bank, or made and added to it.  So ``limit``
queries make at most ``limit`` belief lists; they are also the targets
of the init samples.  The gold beliefs of the rl and val episodes no
teacher run reached are made by stage filter, for what it selects
(``runs.bank_teacher_beliefs``).
"""

from typing import List, Optional

from ..shared.config import TrainingConfig
from ..shared.inference import (
    BASELINE_UQ_METHODS, belief_uq_dir, belief_uq_run, check_belief_source, run_dra_inference,
)
from ..shared.runs import dataset_built, find_run, gold_annotated, not_built_message, read_gold_rows, teacher_bank

#: The splits whose trajectories get the teacher's beliefs (the SFT
#: sample sets, ``filtering.sample_files.SETS``, and the RL episode sets,
#: ``filtering.run.RL_SETS``).
TEACHER_SPLITS = ("sft", "rl", "val")


def run_teacher(cfg: TrainingConfig, dataset: str, splits: List[str], agent_models: List[str],
                limit: Optional[int]) -> None:
    from indexing_corpus_dataset.shared.layout import BUILT_DATASETS

    if dataset not in BUILT_DATASETS:
        raise SystemExit(f"--dataset {dataset}: stage teacher runs on a training dataset ({sorted(BUILT_DATASETS)})")
    for split in splits:
        if split not in TEACHER_SPLITS:
            raise SystemExit(f"--subset {split}: the teacher runs on {list(TEACHER_SPLITS)} only")
    if not dataset_built(dataset):
        print(f"[stage teacher] WARNING {not_built_message(dataset)}")
        return
    for split in splits:
        _teacher_split(cfg, dataset, split, agent_models, limit)


def redo_silver_fallbacks(run_dir, dataset: str, teacher: str, queries: List[str]) -> List[str]:
    """Removes from the teacher's uq run in *run_dir* the *queries* saved on
    silver beliefs (their gold beliefs were rejected, ``gold_missing``)
    whose gold beliefs can now be had: banked since, or a final failure
    banked with fewer calls than the writer now makes (asked again,
    ``BankedBeliefSource``).  The uq stage then runs them again on gold
    beliefs.  Returns the queries removed."""
    from indexing_corpus_dataset.shared.layout import GOLD_BELIEFS
    from utils.run_files import drop_uq_queries, load_uq_queries

    run = belief_uq_run(teacher, dataset, GOLD_BELIEFS)
    saved = load_uq_queries(run_dir, run, queries)
    fallbacks = [qid for qid, q in saved.items() if (q.meta.get("belief_info") or {}).get("gold_missing")]
    if not fallbacks:
        return []
    texts = read_gold_rows(dataset, None)
    bank = teacher_bank(dataset, teacher, GOLD_BELIEFS)
    redo = [qid for qid in fallbacks if qid in texts and bank.status(qid, texts[qid]["text"]) in ("beliefs", "redo")]
    drop_uq_queries(run_dir, run, redo)
    return redo


def _teacher_split(cfg: TrainingConfig, dataset: str, split: str, agent_models: List[str],
                   limit: Optional[int]) -> None:
    """The teacher on one split, for each agent."""
    from indexing_corpus_dataset.shared.dataset_loaders import load_queries
    from indexing_corpus_dataset.shared.layout import DATASET_SPECS, GOLD_BELIEFS, dataset_root
    from utils.run_files import scan_queries
    from evaluation.shared.files import METRICS_FILE

    teacher = cfg.teacher
    every = load_queries(dataset_root(dataset), split, DATASET_SPECS[dataset].query_key, dataset=dataset)
    annotated = gold_annotated(dataset)
    queries = sorted(qid for qid in every if qid in annotated)
    if len(queries) < len(every):
        print(f"[stage teacher] {dataset}/{split}: {len(every) - len(queries)} of {len(every)} queries have no "
              "facts to make gold beliefs from; left out (training uses gold beliefs only)")
    if not queries:
        return
    for agent_model in agent_models:
        run_dir = find_run(cfg.inference_output, dataset, split, cfg.shared.retriever, agent_model, cfg.shared.agent_backend)
        if run_dir is None:
            print(f"\n[stage teacher] {dataset}/{split}/{agent_model}: no run; run --stage generate on this split first")
            continue
        finished = len(set(scan_queries(run_dir)[0]) & set(queries))
        print(f"\n[stage teacher] {dataset}/{split}/{agent_model}: teacher {teacher} over {finished} finished "
              f"trajectories ({len(queries) - finished} of {len(queries)} queries with facts without one)")
        check_belief_source(run_dir, dataset, teacher, GOLD_BELIEFS)
        # Not with --limit: the uq stage would run only part of the queries removed.
        redo = redo_silver_fallbacks(run_dir, dataset, teacher, queries) if limit is None else []
        if limit is not None:
            print(f"[stage teacher] {dataset}/{split}/{agent_model}: --limit: the queries saved on silver beliefs "
                  "are kept as they are (run without --limit to make them again on gold beliefs)")
        if redo:
            print(f"[stage teacher] {dataset}/{split}/{agent_model}: {len(redo)} queries saved on silver beliefs "
                  "(gold beliefs rejected) run again: their gold beliefs are asked again")
        run_dra_inference(cfg, stage="uq", dataset=dataset, subset=split, agent_model=agent_model,
                          uq_model=teacher, belief_source=GOLD_BELIEFS, limit=limit, query_ids=queries)
        print(f"[stage teacher] {dataset}/{split}/{agent_model}: teacher beliefs in "
              f"{belief_uq_dir(run_dir, teacher, dataset, GOLD_BELIEFS).relative_to(run_dir)}/, s_T against y in {run_dir / METRICS_FILE} "
              f"(next to {', '.join(BASELINE_UQ_METHODS)})")
