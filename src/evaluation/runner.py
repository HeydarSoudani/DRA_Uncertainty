"""Evaluation of an inference run, used by ``experiments/inference/dra_inference.py``.

    build_evaluators    the evaluators that apply to a dataset (:data:`EVALUATORS`)
    load_run_results    the run's queries, read back from their saved files
    evaluate_and_save   run the evaluators of a scope, print the log block and
                        write ``eval/metrics.md`` and ``eval/per_query.csv``,
                        keeping what is out of the scope

Scopes: the generation's evaluators run once per run; the uq ones once per
uq run of the run directory (``uq/{run}/``: one uncertainty method, and its
LLM for a method calling one), their rows tagged with the run.  A uq
evaluator scores every method (``methods = None``: the uncertainty group,
from the method's declared scores) or the methods it names (the belief
groups: ``belief_model``).  Each stage (``--stage``) scores its own scope:
generate the generation, uq the runs of its methods, eval and all
everything.  The groups,
their files and how to add an evaluator: ``evaluation/README.md``.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from data_component.dataset_loaders import load_answer_aliases
from data_component.layout import DATASET_SPECS
from utils.run_files import load_result_from_saved_files, load_uq_queries, uq_runs
from utils.run_files.run_config import read_run_config, uq_config_of
from utils.progress import step_iter

from . import generation, retrieval, trajectory, uq
from .generation import AccuracyEvaluator, ArgueReportEvaluator, NumericMatchEvaluator
from .retrieval import SeenDocEvaluator, load_entities, load_entity_aliases
from .shared.context import GENERATION, EvalContext, EvalSetup
from .shared.files import (EVAL_DIR, GENERATION_EVAL_DIR, METRICS_FILE, PER_QUERY_FILE, fmt, read_header,
                           read_metrics, read_per_query, read_sections, write_metrics, write_per_query)
from .shared.log import RULE, log_lines
from .shared.result import NO_RUN, GroupResult, Row, Section
from .trajectory import TrajectoryEvaluator
from .uq import (CostEvaluator, DogCalibrationEvaluator, EvidenceUptakeEvaluator, InitEntityEvaluator, IssueEvaluator,
                 ReportUncertaintyEvaluator, RupaEvaluator, ScoreGoldEvaluator, SufficientContextEvaluator,
                 TracerEvaluator, UncertaintyEvaluator)

logger = logging.getLogger(__name__)

#: Every evaluator, in run order: the order of ``per_query.csv``'s columns.
#: An evaluator that reads another's raw output (``provides``) comes after it.
EVALUATORS = (
    # once per run (scope GENERATION)
    SeenDocEvaluator,             # retrieval
    AccuracyEvaluator,            # generation (QA, LLM judge)       -> ctx.accuracy
    NumericMatchEvaluator,        # generation (QA, numeric match)   -> ctx.accuracy
    ArgueReportEvaluator,         # generation (reports)             -> ctx.report
    TrajectoryEvaluator,          # trajectory
    # once per uq run (scope UQ_RUN; evaluation/uq/)
    UncertaintyEvaluator,         # uncertainty (QA, reads ctx.accuracy), every method
    ReportUncertaintyEvaluator,   # uncertainty (reports, reads ctx.report), every method
    DogCalibrationEvaluator,      # uncertainty (QA, reads ctx.accuracy), dog: nested CV
    SufficientContextEvaluator,   # uncertainty (QA, reads ctx.accuracy), sufficient_context: CV logistic
    TracerEvaluator,              # uncertainty (QA, reads ctx.accuracy), tracer_text: DoG grid; tracer: its own search; out of fold
    RupaEvaluator,                # uncertainty (QA, reads ctx.accuracy), rupa: RUPA's search, out of fold
    CostEvaluator,                # cost, every method recording tokens
    InitEntityEvaluator,          # belief init (gold entities: TRQA), belief_model: silver inits
    EvidenceUptakeEvaluator,      # belief update (QA), belief_model
    IssueEvaluator,               # belief update, belief_model
    ScoreGoldEvaluator,           # belief score (QA, reads ctx.accuracy), belief_model: rows only
)

#: The log block: the generation's lines, then each uq run's (its uncertainty
#: line only: the cost and belief groups are in ``metrics.md`` only).
GENERATION_LOG_LINES = (retrieval.metrics.log_line, generation.metrics.log_line, trajectory.metrics.log_line)
RUN_LOG_LINES = (uq.metrics.run_log_line,)


@dataclass
class Evaluators:
    """The evaluators that apply to one run (:func:`build_evaluators`), by scope."""
    setup: EvalSetup
    dataset: str
    generation: List[Any] = field(default_factory=list)
    uq: List[Any] = field(default_factory=list)


def build_evaluators(
    qrels: Dict,
    kwargs: Dict[str, Any],
    *,
    dataset: str,
    answers: Optional[Dict[str, str]] = None,
    questions: Optional[Dict[str, str]] = None,
    data_path: Optional[Union[str, Path]] = None,
    split: Optional[str] = None,
) -> Evaluators:
    """The evaluators of :data:`EVALUATORS` that apply to the dataset (each
    one's ``from_setup``).

    Args:
        qrels:      Qrels at the run's ``min_relevance_score`` (the seen-doc
                    retrieval, the belief evidence uptake and score).
        kwargs:     Pipeline configuration (read: ``judge_model``, ``corpus_path``).
        dataset:    Dataset name (``layout.DATASET_SPECS``).
        answers:    ``query_id -> ground-truth answer``; the dataset's
                    ``answer_eval`` picks the accuracy evaluator.
        questions:  ``query_id -> question text``, for the judges.
        data_path:  Dataset directory, the nuggets of a report dataset are
                    read from (with *split*).
        split:      The split's name in *data_path* (the nuggets file).
    """
    entities = load_entities(dataset, data_path, split)
    aliases = load_answer_aliases(data_path, split, dataset) if answers and data_path and split else None
    setup = EvalSetup(spec=DATASET_SPECS[dataset], qrels=qrels, answers=answers, answer_aliases=aliases,
                      questions=questions, judge_model=kwargs.get("judge_model") or None,
                      corpus_path=kwargs.get("corpus_path"), data_path=data_path, split=split,
                      entities=entities,
                      entity_aliases=load_entity_aliases(dataset, data_path, split) if entities else None)
    out = Evaluators(setup=setup, dataset=dataset)
    for cls in EVALUATORS:
        evaluator = cls.from_setup(setup)
        if evaluator is not None:
            (out.generation if cls.scope == GENERATION else out.uq).append(evaluator)
    return out


def load_run_results(run_dir: Union[str, Path], query_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """``{query_id: result}`` read back from the run's saved files
    (``utils.run_files.load_result_from_saved_files``); a query without files
    is left out."""
    run_dir = Path(run_dir)
    query_ids = sorted(query_ids)
    if not query_ids:
        return {}
    start = time.time()
    with ThreadPoolExecutor(max_workers=min(8, len(query_ids))) as pool:
        loaded = list(step_iter(pool.map(lambda qid: load_result_from_saved_files(run_dir, qid), query_ids),
                                total=len(query_ids), desc="Loading results", unit="query"))
    results = {qid: r for qid, r in zip(query_ids, loaded) if r}
    print(f"Loaded {len(results)} queries from {run_dir} in {time.time() - start:.1f}s")
    return results


def _method_of(run: str):
    """The method class of the uq run *run*, None when it is not registered
    (a folder of a removed method)."""
    from uncertainty_quantification import method_of_run
    try:
        return method_of_run(run)
    except KeyError:
        return None


def _header(run_dir: Optional[Path], dataset: Optional[str], num_queries: int, runs: List[str],
            num_unfinished: Optional[int] = None) -> Dict[str, Any]:
    """The run's identity for the header of ``metrics.md`` and the log
    (``run_config.json``); ``uq`` names each uq run of *runs* (its LLM, its
    belief source for the belief model; its schema when it is not its
    method's current one), ``queries`` counts the finished (evaluated) ones,
    ``unfinished`` those of the split not finished yet."""
    config = read_run_config(run_dir) if run_dir is not None else {}
    data, agent = config.get("dataset") or {}, config.get("agent") or {}

    def run_line(run: str) -> str:
        section = uq_config_of(config, run) or {}
        method = _method_of(run)
        schema = section.get("schema_version")
        details = [section.get("uq_model")] if section.get("uq_model") else []
        if section.get("belief_source_effective"):
            details.append(f"{section['belief_source_effective']} beliefs")
        if method is not None and schema != method.schema_version:
            details.append(f"schema {schema}, current {method.schema_version}")
        return f"{run} ({', '.join(details)})" if details else run

    return {
        "run": str(run_dir) if run_dir else "-",
        "dataset": f"{data.get('dataset') or dataset} / {data.get('split') or '-'}",
        "agent": agent.get("model") or "-",
        "uq": "; ".join(run_line(r) for r in runs) or "-",
        "queries": num_queries,
        **({"unfinished": num_unfinished} if num_unfinished is not None else {}),
        "evaluated": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def evaluate_and_save(
    results: Dict[str, Any],
    evaluators: Evaluators,
    run_dir: Optional[Union[str, Path]],
    num_unfinished: Optional[int] = None,
    generation: bool = True,
    runs: Optional[List[str]] = None,
) -> None:
    """Run the evaluators of the scope, print the log block and write
    ``metrics.md`` and ``per_query.csv`` (``shared.files``) under ``eval/``.

    The scope: the generation's evaluators (*generation*) and the uq runs
    *runs*.  A uq run's rows are tagged with it, its per-query columns
    prefixed ``{run}/`` and its section titles suffixed `` ({run})``.  What
    is out of the scope is kept from the run's files, so the generate stage
    scores the generation only and the uq stage adds its own runs only.  A
    uq run reads the answer verdicts from ``eval/generation/`` (the
    evaluators that ``provide`` them run again on their saved verdicts, with
    no judge call, and add no row).  The generation is scored too when its
    saved rows cannot be kept (:func:`_saved_generation_stale`), when a
    verdict is missing from ``eval/generation/`` (a judge failure of the
    generation's evaluation, judged again now), or when the verdicts read
    now differ from the saved ``per_query.csv`` (:func:`_verdicts_changed`:
    an evaluator without a judge, e.g. the numeric match, scores again on
    every evaluation, so a change of its rule changes them): the verdicts the
    uq runs are scored against are then always those of the generation's
    rows.  A uq
    run without any file to read, or of a method no longer registered,
    keeps its saved rows.

    Args:
        results:    ``{query_id: result}`` (:func:`load_run_results`).
        evaluators: From :func:`build_evaluators`.
        run_dir:    Run directory; None skips every file (and the uq runs,
                    whose files are read from it).
        num_unfinished: Queries of the split not finished yet (the
                    header's ``unfinished``); None: not recorded.
        generation: Score the generation's evaluators.
        runs:       The uq runs to score; None: every uq run of the run
                    directory (``utils.run_files.uq_runs``).
    """
    ev = evaluators
    run_dir = Path(run_dir) if run_dir else None
    run_runs = uq_runs(run_dir) if run_dir is not None else []
    runs = run_runs if runs is None else [r for r in run_runs if r in runs]
    config = read_run_config(run_dir) if run_dir is not None else {}
    ctx = EvalContext(results=results, run_dir=run_dir, qrels=ev.setup.qrels or {}, run_config=config)
    timings: Dict[str, float] = {}
    # Rows, sections and per-query values by scope: the generation (NO_RUN) or a uq run.
    rows: Dict[str, List[Row]] = {}
    sections: Dict[str, List[Section]] = {}
    per_query: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def timed(name: str, fn, *args):
        start = time.time()
        out = fn(*args)
        timings[name] = time.time() - start
        return out

    def collect(name: str, fn, ctx: EvalContext, run: str = NO_RUN) -> GroupResult:
        res = timed(name if run == NO_RUN else f"{name} [{run}]", fn, ctx)
        prefix = "" if run == NO_RUN else f"{run}/"
        scope = per_query.setdefault(run, {})
        for qid, rec in res.per_query.items():
            scope.setdefault(qid, {}).update({prefix + k: v for k, v in rec.items()})
        for r in res.rows:
            r.uq_method = run
        rows.setdefault(run, []).extend(res.rows)
        sections.setdefault(run, []).extend(
            res.sections if run == NO_RUN
            else [(f"{title} ({run})", cols, cells) for title, cols, cells in res.sections])
        return res

    # The verdicts of the evaluators that provide them, read for the uq runs
    # when the generation is not scored (none pending, so no judge call).
    saved_verdicts: Dict[str, GroupResult] = {}
    if not generation:
        stale = _saved_generation_stale(run_dir, results)
        if not stale and runs:
            pending = sum(e.pending(ctx) for e in ev.generation if e.provides)
            if pending:
                stale = f"{pending} verdict(s) missing from {GENERATION_EVAL_DIR}/ (judge failures)"
            else:
                for e in ev.generation:
                    if e.provides:
                        saved_verdicts[e.name] = timed(f"{e.name} (saved verdicts)", e.evaluate, ctx)
                stale = _verdicts_changed(run_dir, saved_verdicts.values())
        if stale:
            print(f"  {stale}: the generation is evaluated too.")
            generation = True

    for e in ev.generation:
        if generation:
            res = collect(e.name, e.evaluate, ctx)
        elif e.provides and runs:
            # y only (read above): no rows.
            res = saved_verdicts[e.name]
        else:
            continue
        if e.provides:
            setattr(ctx, e.provides, res.raw or {})

    # Per uq run: its summary is read once, for every evaluator of its
    # method below; a run of another schema than its method's is not scored.
    not_scored: List[str] = []
    for run in runs:
        method = _method_of(run)
        if method is None:
            print(f"  {run}: no registered uncertainty method; its saved rows are kept.")
            not_scored.append(run)
            continue
        schema = (uq_config_of(config, run) or {}).get("schema_version")
        if schema != method.schema_version:
            print(f"  {run}: saved with schema {schema}, not {method.schema_version}: not scored (its saved rows "
                  f"are kept); run the uq stage again.")
            not_scored.append(run)
            continue
        uq_files = timed(f"uq files [{run}]", load_uq_queries, run_dir, run, list(results))
        if not uq_files:
            print(f"  {run}: no file to evaluate; its saved rows are kept.")
            not_scored.append(run)
            continue
        rows.setdefault(run, [])
        run_ctx = replace(ctx, run=run, method=method, uq_files=uq_files)
        for e in ev.uq:
            if e.methods is None or method.name in e.methods:
                collect(e.name, e.evaluate, run_ctx, run=run)
    runs = [r for r in runs if r not in not_scored]

    # ── Keep what is out of the scope from the run's files ─────────────────
    scopes = [NO_RUN] + run_runs
    kept = [r for r in scopes if (r == NO_RUN and not generation) or (r != NO_RUN and r not in runs)]
    if kept and run_dir is not None:
        _keep_saved(run_dir, kept, run_runs, rows, sections, per_query)

    all_rows = [r for m in scopes for r in rows.get(m, [])]
    all_sections = [sec for m in scopes for sec in sections.get(m, [])]
    merged: Dict[str, Dict[str, Any]] = {qid: {} for qid in results}
    for m in scopes:
        for qid, rec in per_query.get(m, {}).items():
            merged.setdefault(qid, {}).update(rec)

    # ── Log and files ────────────────────────────────────────────────────
    header = _header(run_dir, ev.dataset, len(results), run_runs, num_unfinished)
    scored = (["generation"] if generation else []) + runs
    title = (f"EVALUATION  {header['dataset']} / {header['agent']} / uq runs: {', '.join(run_runs) or '-'}"
             f"  (n={len(results)}; scored now: {', '.join(scored) or '-'})")
    print(f"\n{RULE}")
    print("\n".join(log_lines(title, all_rows, GENERATION_LOG_LINES, RUN_LOG_LINES)))
    print(RULE)
    print("  Evaluation time: " + ", ".join(f"{k} {v:.1f}s" for k, v in timings.items()))
    if run_dir is None:
        return
    (run_dir / EVAL_DIR).mkdir(parents=True, exist_ok=True)
    write_metrics(run_dir / METRICS_FILE, header, all_rows, all_sections)
    write_per_query(run_dir / PER_QUERY_FILE, merged)
    print(f"  Saved {run_dir / EVAL_DIR}/: metrics.md, per_query.csv")


def _saved_generation_stale(run_dir: Optional[Path], results: Dict[str, Any]) -> Optional[str]:
    """Why the generation's rows of the run's ``metrics.md`` cannot be kept
    (an interrupted generate stage left them behind its saved queries, the
    run's queries changed, or the file is of another layout: e.g. the
    uncertainty rows the generation had before the uq stage), None when
    they can."""
    path = run_dir / METRICS_FILE if run_dir is not None else None
    if path is None or not path.exists():
        return "No eval/metrics.md yet"
    saved_rows = read_metrics(path)
    if not any(r.uq_method == NO_RUN for r in saved_rows):
        return "No generation row in eval/metrics.md"
    if any(r.uq_method == NO_RUN and r.group == uq.metrics.GROUP for r in saved_rows):
        # The layout before the uq stage: the verbalized confidence was a row of
        # the generation; it is a uq run now.
        return "eval/metrics.md has uncertainty rows of the generation (the layout before the uq stage)"
    saved = read_header(path).get("queries")
    if saved != str(len(results)):
        return f"eval/metrics.md scored {saved} queries, the run has {len(results)}"
    per_query_path = run_dir / PER_QUERY_FILE
    if not per_query_path.exists():
        return "No eval/per_query.csv yet"
    missing = set(results) - set(read_per_query(per_query_path))
    if missing:
        return f"{len(missing)} of the run's queries are not in eval/per_query.csv"
    return None


def _verdicts_changed(run_dir: Path, verdicts: Iterable[GroupResult]) -> Optional[str]:
    """Why the saved generation rows no longer match *verdicts* (the
    evaluators that provide them, read now): the queries whose per-query
    value differs from the saved ``per_query.csv`` cell; None when every
    one matches."""
    saved = read_per_query(run_dir / PER_QUERY_FILE)
    changed = sorted({qid for res in verdicts for qid, rec in res.per_query.items()
                      for k, v in rec.items() if fmt(v) != saved.get(qid, {}).get(k)})
    if not changed:
        return None
    return f"{len(changed)} verdict(s) differ from eval/per_query.csv (e.g. {changed[0]})"


def _keep_saved(run_dir: Path, kept: List[str], run_runs: List[str], rows: Dict[str, List[Row]],
                sections: Dict[str, List[Section]], per_query: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
    """Fill the scopes *kept* (NO_RUN for the generation, or uq runs) of
    *rows*, *sections* and *per_query* from the run's ``metrics.md`` and
    ``per_query.csv``: a row by its ``uq_method``, a section by its
    `` ({run})`` title suffix, a column by its ``{run}/`` prefix.  The runs
    are those of the run directory and those the saved rows name, so what a
    run without a folder left (its files removed) is dropped, never taken
    for the generation's.  The longest matching run wins, so ``verbalized_confidence`` and
    a run named ``verbalized_confidence/...`` stay apart."""
    metrics_path, per_query_path = run_dir / METRICS_FILE, run_dir / PER_QUERY_FILE
    saved_rows = read_metrics(metrics_path) if metrics_path.exists() else []
    owners = sorted(set(run_runs + [r.uq_method for r in saved_rows if r.uq_method != NO_RUN]),
                    key=len, reverse=True)

    def run_of_column(column: str) -> str:
        return next((m for m in owners if column.startswith(f"{m}/")), NO_RUN)

    def run_of_section(title: str) -> str:
        return next((m for m in owners if title.endswith(f" ({m})")), NO_RUN)

    for r in saved_rows:
        if r.uq_method in kept:
            rows.setdefault(r.uq_method, []).append(r)
    if metrics_path.exists():
        for sec in read_sections(metrics_path):
            if run_of_section(sec[0]) in kept:
                sections.setdefault(run_of_section(sec[0]), []).append(sec)
    if per_query_path.exists():
        for qid, rec in read_per_query(per_query_path).items():
            for column, value in rec.items():
                run = run_of_column(column)
                if run in kept:
                    per_query.setdefault(run, {}).setdefault(qid, {})[column] = value
