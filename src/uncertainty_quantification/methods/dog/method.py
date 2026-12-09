"""DoG, a DAG of grounds built from the agent's trajectory (``--uq-method dog``).

Paper:        "Sniffing Out Overconfidence" (DoG), NeurIPS 2026
              (papers/20545_DoG_Sniffing_Out_Overcon.pdf): Section 3,
              Appendices B, H (features), I (calibration), M.2 (prompt).
Code:         no repository.  Reference implementation: the paper's
              playground, https://calibration-playground.vercel.app/ (its JS
              bundle ``/assets/index-DleNUVks.js``, fetched 2026-12-01),
              ported here: the Stage-1 prompt and its serialization
              (``serialize``), the reply parser (``parse``), the 8 features
              (``features``), the calibrator and its bundled prior
              (``calibrator``).  Re-checked against the same bundle
              2026-12-07: ``Zf`` and ``Qf`` byte-identical; ``ip``, ``ap``,
              ``op``, ``sp``, ``ei`` (with ``Qr``, ``Xr``, ``Br``, ``$r``),
              the calibrator (``gi``, ``hi``, ``ci``, ``Ci``, ``wi``,
              ``Ti``, ``Ei``, ``bi``, ``si``), its prior ``li`` and ``_p``
              read line by line against the port; the port's MT19937
              equals numpy's.

What it does.  An LLM reads the question, the agent's answer and its
trajectory and writes a DAG of grounds as JSON: constraint, retrieved fact,
failed retrieval, inference and answer nodes, each with its parents
(supports / refutes / derives_from), the steps it cites, its evidence
quality, hedging and plausibility, and graph-level judgments (answer
consistency, every constraint addressed).  Eight features of the DAG
(``features``) go into a logistic calibrator (``calibrator``).

This stage (one builder call per query, no labels):
1. The trajectory as DoG's code records it (``shared.tool_steps``: one step
   per search call, then the ``final_answer`` step), serialized and put in
   the "v5" Stage-1 prompt as DoG's code does (``serialize``), with its
   system prompt; both verbatim from the bundle (``prompts/``).
2. The reply parsed as DoG's code does (``parse``); a reply without a JSON
   object with ``nodes`` and ``answer_node_id`` gives no DAG and no score
   (DoG: the task has no DAG and no confidence).
3. The 8 features of the DAG and its confidence under DoG's bundled prior
   calibrator (``calibrator.PRIOR``, fitted on gpt-5.4-nano GAIA+GPQA runs):
   the label-free DoG score, ``confidence``.

The supervised score is DoG's per-cell calibration (the bundle's ``_p``):
nested cross-validated predictions of a calibrator fitted on the cell's
correctness labels, or the prior when the cell has fewer than 10 correct
or 10 wrong answers.  It needs every query's label, so the evaluation runs
it on the saved features (``evaluation.uq.dog``); a cell is one uq run
(one dataset, one agent; DoG: dataset × model × tool regime).

Where it departs from DoG's code, and why:
* The builder is one backbone for every baseline (``--uq-model`` on
  its backend, ``shared.uq_llm.method_route``: OpenRouter with its provider pin, or local vLLM), not the agent's own model:
  every method is compared on the same model.
* Reasoning off and temperature 0, as for every baseline call (DoG: the
  provider's default temperature, ``reasoning_effort`` low).
* Output cap 16,000 tokens: the bundle's only stated cap (its Anthropic
  calls); it sends none to other providers.
* Our agents have no ``final_answer`` tool: its step is built from the
  answer turn (``shared.tool_steps``).
* Nothing departs in the cuts, but they weigh more here: DoG cuts each
  observation at 1,500 characters (App. M.2; ``serialize``), and our
  search observations (5 documents of up to 512 tokens) are far longer
  than its web-search snippets.  On 3 queries per dataset (2026-12-07)
  no search observation escaped the cut; about 1 of 5 documents per
  BrowseComp-Plus search and 2 of 4 per TRQA search start inside it, so
  the builder grounds its facts mostly on each search's top results.
  Kept, as DoG's stated limit.
* A prompt past the context window is saved with ``error`` and no DAG;
  any other API error is not a missing DAG: the query is not saved and the
  next uq stage runs it again, as for every uq method.

What to expect on our runs (trqa_test wiki1, oss_20b, qwen3.8-27b on
vLLM, 169 queries, 2026-12-09):
* Unparsed replies are the builder's own slips, left out as DoG leaves
  them (no retry, no JSON repair): 2 of 169, a stray quote inside the JSON
  (``, " "evidence_quality"``) and a repetition loop (the same nodes
  written again until the reply stopped inside the JSON, finish reason
  "stop", 9k tokens).
* ``log_min_obs_in_chain`` often measures the answer's length: the
  ``final_answer`` step's observation is the answer (DoG's code records
  the tool's output, the answer, there; ``shared.tool_steps``), and when
  the answer chain cites that step, a short answer (TRQA's numbers) is
  the chain's shortest observation: 89 of 167 DAGs at 3 characters or
  fewer (median log1p 1.1, i.e. 2 characters).  Kept, as DoG's
  feature; the bundled prior was fitted on GAIA and GPQA answers, whose
  lengths differ, which the per-run calibration (``evaluation.uq.dog``)
  refits.

Its line of ``uq/dog/{model}/queries.jsonl`` (``utils.run_files.uq``), schema_version 4::

    {"query_id": "q1",
     "meta": {"tool_steps": 13, "prompt_chars": 25120,
              "tokens": {"input_tokens": 7034, "output_tokens": 2210, "total_tokens": 9244, "num_calls": 1}},
     "final": {"confidence": 0.62, "parsed": true, "finish_reason": "stop", "error": null,
               "features": {"v3_consistency": 1.0, ..., "frac_orphan": 0.25},
               "agent_support_strength": 0.8}}

and the DAG in the query's detail file ``uq/dog/{model}/queries/{qid}.jsonl``
(``{"record": "final", "dag": {...}}``; ``detail_fields``).
``confidence`` (the prior's) and ``features`` are null without a DAG
(``parsed`` false; the reply is kept); the evaluation leaves such a query
out.  ``agent_support_strength`` is the builder's ``support_strength`` of
the candidate marked ``is_agent_answer`` (recorded, not scored; DoG does
not score it either).  The prompts are ``prompts/system.txt`` (``Zf``) and
``prompts/user.txt`` (``Qf``, the bundle's "v5" Stage-1 prompt).

Schema 2 (2026-12-01): the common final fields (``finish_reason``,
``error``); a context-window error saved.
Schema 4 (2026-12-08): the summary line of ``utils.run_files.uq``, the DAG
in the detail file; no ``answer``, no parsed ``reply`` (the DAG is it).
"""

from typing import Any, Callable, Dict, Optional

from ...base import DocsOf, Score, UQOutput, UQScorer
from ...shared.baseline import (TrajectoryBaseline, baseline_llm, context_window_error, final_fields,
                                last_finish_reason, usage_since)
from ...shared.saved_query import SavedQuery
from ...shared.uq_llm import request_timeout
from ...shared.tool_steps import tool_steps
from .calibrator import PRIOR, PRIOR_NOTE, predict
from .features import FEATURES, dag_features
from .parse import parse_dag
from .serialize import (PROMPTS_DIR, MAX_INPUT_CHARS, MAX_OBSERVATION_CHARS, MAX_REASONING_CHARS, MAX_TASK_CHARS,
                        SYSTEM_PROMPT, build_prompt)

#: Output tokens of the builder's reply (module docstring).
MAX_TOKENS = 16000
#: Seconds per API call: a DAG is thousands of tokens long, past the short
#: replies' ``API_REQUEST_TIMEOUT`` (the local server: ``uq_llm.request_timeout``).
REQUEST_TIMEOUT = 600.0


def agent_support_strength(dag: Dict[str, Any]) -> Optional[float]:
    """The ``support_strength`` of the first candidate with ``is_agent_answer``
    true, when it is a number."""
    candidates = dag.get("candidates")
    if not isinstance(candidates, list):
        return None
    for c in candidates:
        if isinstance(c, dict) and c.get("is_agent_answer") is True:
            value = c.get("support_strength")
            return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    return None


class DogUQ(TrajectoryBaseline):
    """DoG's DAG of grounds, its features and its prior confidence (module docstring)."""

    name = "dog"
    description = ("an LLM builds a DAG of grounds from the agent's trajectory; 8 graph features into a "
                   "logistic calibrator: the bundled prior here, nested CV per run in the evaluation "
                   "(DoG, NeurIPS 2026, reference code of its playground)")
    #: Schema 3 (2026-12-07): the committed answer also reads an ``Exact
    #: Answer:`` inside a line (``agent_answer``).
    schema_version = 4
    detail_fields = ("dag",)
    scores = (Score("DoG (prior)", "dog_prior", "confidence", headline=True),)
    #: DoG's per-run nested-CV calibration of the saved features
    #: (``evaluation/uq/dog``; ``mode``: how each value was made).
    calibrated_scores = (Score("DoG (nested CV)", "dog_cv", "confidence", headline=True, label_field="mode"),)
    prompt_dir = PROMPTS_DIR

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "max_tokens": MAX_TOKENS, "features": list(FEATURES), "prior": PRIOR_NOTE,
                "trajectory_limits": {"task": MAX_TASK_CHARS, "input": MAX_INPUT_CHARS,
                                      "observation": MAX_OBSERVATION_CHARS, "reasoning_trace": MAX_REASONING_CHARS}}

    def new_scorer(self) -> "DogScorer":
        return DogScorer(baseline_llm(self.call_llm()), self.max_passage_tokens())


class DogScorer(UQScorer):
    """One builder call per query on its own generator (its own token count)."""

    def __init__(self, llm, max_passage_tokens: Optional[int]) -> None:
        self.llm = llm
        self.max_passage_tokens = max_passage_tokens

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        given = tool_steps(saved, docs_of, self.max_passage_tokens)
        prompt = build_prompt(saved.question, given)
        meta: Dict[str, Any] = {"tool_steps": len(given.steps), "prompt_chars": len(prompt)}
        final = final_fields(features=None, agent_support_strength=None, dag=None)
        before = self.llm.token_meter.snapshot()
        progress("DoG builder call")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        try:
            reply = self.llm.complete(messages, max_tokens=MAX_TOKENS,
                                      request_timeout=request_timeout(self.llm, REQUEST_TIMEOUT))
        except Exception as exc:  # noqa: BLE001
            error = context_window_error(exc)
            if error is None:  # not saved: the next uq stage runs it again
                return UQOutput(failed=f"DoG builder call: {type(exc).__name__}: {exc}")
            final["error"] = error
            meta["tokens"] = usage_since(self.llm, before)
            return UQOutput(meta=meta, final=final)
        meta["tokens"] = usage_since(self.llm, before)
        dag = parse_dag(reply)
        final.update(parsed=dag is not None, reply=reply, finish_reason=last_finish_reason(self.llm), dag=dag)
        if dag is not None:
            x = dag_features(given.steps, dag)
            final.update(confidence=predict(PRIOR, x), features=dict(zip(FEATURES, x)),
                         agent_support_strength=agent_support_strength(dag))
        return UQOutput(meta=meta, final=final)
