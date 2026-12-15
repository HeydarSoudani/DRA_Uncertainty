# `evaluation`: scoring a run

The evaluation reads a run back from its saved files (`utils.run_files`) and writes `eval/metrics.md` and
`eval/per_query.csv`. It only scores: it never runs the agent or an uncertainty method.
`experiments/inference/dra_inference.py` calls it at the end of every stage through `runner.py`.

## Layout

The generation's evaluators (scope `GENERATION`, scored once per run) have one directory per **group** of
`metrics.md`. Everything scored per uq run (scope `UQ_RUN`) is under `uq/`, which mirrors
`src/uncertainty_quantification`: what every method is scored on at its top (groups `uncertainty` and `cost`), a
method's own diagnostics in its directory (`uq/belief_model/`, groups `belief init`, `belief update`, `belief score`:
one per component of the belief model, in their own table of `metrics.md`, `## Belief model`, whose `component`
column is the group without `belief `). A row's `group` and `uq_method` cells tell you which file produced it.

```
evaluation/
├── runner.py          EVALUATORS (the registry, in run order), build_evaluators, load_run_results, evaluate_and_save
├── shared/            what every group uses; it imports no group
│   ├── result.py      Row, Section, GroupResult, NO_RUN
│   ├── context.py     EvalSetup (what evaluators are built from), EvalContext (what they read), scopes
│   ├── files.py       eval/ paths; write/read metrics.md and per_query.csv
│   ├── log.py         the terminal block, and the get/val/n/ci helpers the log lines use
│   ├── measures.py    auroc, prr, brier, ece, tau_b, mean, mean_or_none, bootstrap_ci
│   └── judge.py       the LLM judge: free-text grader, YesNoJudge, verdict_key
├── retrieval/         seen_docs.py      SeenDocEvaluator
│                      entities.py       relevant_docs, the gold entities of TRQA and their aliases (load_entities, load_entity_aliases, group_recall)
├── generation/        llm_judge.py      AccuracyEvaluator          (answer_eval "llm_judge")
│                      numeric_match.py  NumericMatchEvaluator      (answer_eval "numeric_match", TRQA)
│                      accuracy.py       the accuracy rows both produce
│                      argue.py          ArgueReportEvaluator       (report_eval "argue": NeuCLIR, RAGTIME)
│                      references.py     the References block of a generation
│                      report_sentences.py  a report as cited sentences (Auto-ARGUE's input)
├── trajectory/        agent.py          TrajectoryEvaluator        (once per run)
└── uq/                scores.py         UncertaintyEvaluator       (uncertainty; QA, every uq run: its method's scores)
                       report.py         ReportUncertaintyEvaluator (uncertainty; reports, methods scoring reports)
                       cost.py           CostEvaluator              (cost; every uq run recording tokens: tokens, calls)
                       cv.py             what the calibrated scores share: DoG's repeats/folds/class minimum, label pairing
                       metrics.py        names of uncertainty and cost, log line of uncertainty
                       belief_model/     init.py    InitEntityEvaluator     (belief init; TRQA, silver belief_model runs:
                                         entity precision / recall / F1 of the init's members, with aliases;
                                         init failed; one-hop / two-hop rows)
                                         update.py  EvidenceUptakeEvaluator (belief update; QA, belief_model runs)
                                         update_issues.py  IssueEvaluator   (belief update; belief_model runs)
                                         score.py   ScoreGoldEvaluator      (belief score; QA, belief_model runs: each
                                         belief score's PRR@0.5 with g_last / g_traj as the graded quality)
                       dog/              calibration.py  DogCalibrationEvaluator (uncertainty; QA, dog runs: nested CV)
                       sufficient_context/  selective.py SufficientContextEvaluator (uncertainty; QA, sufficient_context
                                         runs: CV logistic on label + confidence, and on confidence alone)
                       tracer/           tuned.py   TracerEvaluator         (uncertainty; QA, tracer_text runs: DoG's grid by
                                         Brier, out of fold)
                       rupa/             tuned.py   RupaEvaluator           (uncertainty; QA, rupa runs: RUPA's search by
                                         AUROC then AUPRC, out of fold)
```

Every group directory (and `uq/`, `uq/<method>/`) has the same files:

- `__init__.py` lists the group's modules and exports its evaluators.
- `metrics.py` holds the group's `GROUP` name, its metric names, and its log line when it has one
  (`log_line` for the generation's scope, `run_log_line` for a uq run's; the log block shows retrieval,
  generation, trajectory and uncertainty only: cost and belief are in `metrics.md` only). No other file writes a metric name of the group as
  a literal. A `uq/<method>/` directory whose rows are all named by its method's declared scores (`dog/`,
  `tracer/`, `rupa/`) has none; `sufficient_context/metrics.py` names its baseline only.
- One file per evaluator. Its module docstring defines what it measures: the definitions, the **Rows** it adds
  to `metrics.md`, its **per-query** columns, and whether it calls an LLM.

## The evaluator interface

Every evaluator class has the same shape (`shared/context.py`):

```python
class XEvaluator:
    name = "x"                 # its label in the timing line
    scope = GENERATION         # or UQ_RUN: scored once per uq run (uq/{run}/) of the run directory
    methods = None             # UQ_RUN only: the uq methods it scores, e.g. ("belief_model",); None: every one
    provides = None            # or "accuracy" / "report": the EvalContext field its raw output fills

    @classmethod
    def from_setup(cls, setup: EvalSetup) -> Optional["XEvaluator"]:
        ...                    # None when it does not apply to the dataset

    def evaluate(self, ctx: EvalContext) -> GroupResult:
        ...                    # empty GroupResult when its inputs are missing

    def pending(self, ctx: EvalContext) -> int:
        ...                    # only with `provides`: verdicts not saved yet, which
                               # evaluate would judge now (no LLM call)
```

Each evaluator module also has a plain function with explicit inputs that does the work, so the evaluator can be
used outside a run (for example in a notebook): `seen_doc_scores(results, qrels)`, `trajectory_stats(results)`,
`uq_cost(files)`, `init_entities(metas, entities, aliases)`, `evidence_uptake(files, qrels)`, `issue_summary(files)`,
`uq_scores(finals, accuracy_per_query, scores, headline)`, `report_scores(finals, report_per_query, field)`,
`dog_calibration(finals, accuracy_per_query, scores)`,
`sufficient_context_scores(finals, accuracy_per_query, confidences, scores)`,
`tracer_scores(finals, accuracy_per_query, scores)` and `rupa_scores(finals, accuracy_per_query, scores)`. The judged evaluators expose `score(results, run_dir)` instead, which
returns their raw verdicts.

A `GroupResult` carries:

- `rows`: rows of `metrics.md`.
- `per_query`: columns of `per_query.csv`.
- `sections`: extra titled tables, such as the belief issue table.
- `raw`: output that a later evaluator reads.

The runner tags a uq run's rows with the run (`verbalized_confidence`, `belief_model/qwen3.8_27b_vllm_gold`), prefixes its per-query columns
with `{run}/`, and adds ` ({run})` to its section titles. A uq evaluator reads the run's method
(`ctx.method`, a `uncertainty_quantification.UQMethod` class): the uncertainty group scores the fields the method
declares (`scores`, `report_field`) and the cost group its `tokens` meta key (`UQOutput`), so a new method needs
no new evaluator. A uq evaluator for one method's own diagnostics names it in `methods` and goes to
`uq/<method>/`; so does the evaluator fitting a method's `calibrated_scores` per run (out of fold, on the saved
final lines and the answers' correctness, with `uq/cv.py`): it reads their labels and fields from
`ctx.method.calibrated_scores` and adds nothing when the method declares none.

## A run's evaluation

`evaluate_and_save` follows the registry order:

1. **The generation** (`scope == GENERATION`) is scored once: retrieval, accuracy or the report evaluation,
   then trajectory. The evaluators with `provides` fill `ctx.accuracy` / `ctx.report`.
2. **Each uq run** (`scope == UQ_RUN`) is scored with its files loaded once into `ctx.uq_files`
   (`utils.run_files.load_uq_queries`: the summary lines; a run saved with another schema than its method's
   is not scored): uncertainty, cost, then the evaluators of its method (the belief model: init entities,
   evidence uptake, update issues and the score vs gold; the last three read the detail files: the step records, `EvalContext.uq_steps`, and
   the final record's detail fields, `EvalContext.uq_final_details`).
3. **Rows, columns and sections out of the scope are kept** from the existing `metrics.md` and
   `per_query.csv`. The generate stage scores only the generation; the uq stage adds only its own runs, and
   re-reads the answer verdicts from `eval/generation/` without making a judge call. The uq stage scores the
   generation too when its saved rows cannot be kept (no `metrics.md`, another query count, a query missing from
   `per_query.csv`, the layout before the uq stage) or when a verdict is pending (`pending > 0`: a judge failure
   of the generation's evaluation, judged again now), so the uq runs are always scored against the verdicts of the
   generation's rows. A uq run without any file to read, or of a method no longer registered, keeps its saved rows.

The judged evaluators cache their verdicts under `eval/generation/`, keyed by `shared.judge.verdict_key` over
everything a verdict depends on. Re-evaluating an unchanged run makes no LLM call; a failed judgment is retried
on the next evaluation.

| File | Contents |
|---|---|
| `eval/metrics.md` | header, then the main table `group \| uq_method \| metric \| value \| ci_low \| ci_high \| n` (groups in `shared.files.GROUPS` order; `uq_method` "-" for the generation), then `## Belief model`, the same table with `component` (init, update, score: groups `shared.files.BELIEF_GROUPS`) for `group`, then the extra sections |
| `eval/per_query.csv` | one row per query, every per-query value of every group |
| `eval/generation/accuracy.jsonl` | the answer verdicts (QA) |
| `eval/generation/{judgments/, nuggets/, scores.tsv, ...}` | the Auto-ARGUE cache and scores (reports) |

The measures and their definitions per dataset are described in `experiments/inference/README.md` ("Evaluation").

## Adding an evaluator

1. Put the file in the directory of the group its rows belong to (`metrics.md`'s `group` cell): a generation
   group's directory, `uq/` for every uq run, or `uq/<method>/` for one method's diagnostics. Add its metric
   names to that directory's `metrics.py`, and its log text there too if it has any.
2. Write the plain function, then the class with `name`, `scope`, `provides`, `from_setup` and `evaluate`
   (and `pending` when it has `provides`).
   The module docstring lists its rows and per-query columns.
3. Export it from the group's `__init__.py`, and add it to `runner.EVALUATORS` after any evaluator whose raw
   output it reads. Its position fixes its columns' place in `per_query.csv`.
4. For a new group, also add it to `shared.files.GROUPS`, and its log line, if it should show in the log block,
   to `runner.GENERATION_LOG_LINES` or `runner.RUN_LOG_LINES`.

Renaming a metric changes `metrics.md`: older runs keep the old name until they are evaluated again.
