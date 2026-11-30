"""The belief model as an uncertainty quantification method
(``--uq-method belief_model``): :class:`BeliefModelUQ` and its scorer.

The files of the belief model: ``uq/belief_model/{model}/{query_id}.jsonl``.

Saves what ``BeliefModel`` records into one JSONL file per query under
``uq/belief_model/{model}/`` (one folder per belief LLM, ``--uq-model``): a ``meta`` line, then one
``step`` line per search iteration, then, on a short-answer query, the final
update's ``step`` line (``final_update`` true: the update on the answer
turn's reasoning, without the final answer), then one ``final`` line (the
final scorer on b_T and the final answer; a report has no final update and
its s_T is the certainty of the last step's belief), when the query has an
answer turn. The files are the input of the offline analysis and of belief
model training. Every line carries ``query_id``; correctness labels stay in
the accuracy output (``eval/generation/accuracy.jsonl``, same ``query_id``
key). The run settings (agent, beliefs and belief update models, belief cap,
retriever) are in the run's ``run_config.json``; the per-iteration seen doc
ids and queries in the trajectory file (``trajectory/{query_id}.jsonl``),
which the uq stage reads (``pipeline.uq_stage``).

Per-query JSONL schema (``uq/belief_model/{model}/{query_id}.jsonl``), schema_version 57::

    line 1  {"record": "meta", "schema_version": 57, "query_id": "q1", "question": "...",
             "num_beliefs": 3, "num_iterations": 8, "num_unique_docs": 34, "num_relevant": 6,
             "beliefs": [{"id": "B1", "text": "...", "kind": "closed"}, ...],
             "belief_info": {"model": ..., "query_shape": "multi_hop", "errors": [], "bank": "hit"},
             "tokens": {"input_tokens": 51234, "output_tokens": 8120, "total_tokens": 59354, "num_calls": 9}}

    line 2  {"record": "step", "query_id": "q1", "iteration": 1, "agent_iteration": 0, "final_update": false,
             "num_subqueries": 1, "num_docs": 5, "num_new_docs": 5,
             "new_item_precision": 0.4,
             "num_new_relevant": 2, "num_repeated_relevant": 0, "num_irrelevant": 3,
             "recall_so_far": 0.3333, "num_relevant_seen": 2, "num_relevant": 6,
             "certainty": 0.4807, "called": true,
             "docs": [{"doc_id": "doc17", "new": true, "label": "d1"}, ...],
             "beliefs": [{"id": "B1", "status": "almost certain", "most_probable": "Osby", "selected": ["Osby"],
                          "candidates": [{"name": "Osby", "status": "almost certain", "basis": "passage",
                                          "added_step": 1,
                                          "support": [{"label": "d1", "doc_id": "doc17", "title": "Osby",
                                                       "step": 1, "spans": ["..."], "against": false}],
                                          "claim": "keep", "claim_step": 1}, ...],
                          "proposals": [{"name": "Varby", "claim": "keep", "step": 1,
                                         "added_step": 1}]}, ...],
             "updates": [{"id": "B1", "reason": "d1 states directly ...",
                          "passages": [{"candidate": "Osby", "stance": "+", "passage": "d1"}],
                          "written": {"most_probable": "Osby", "wep": "almost certain"},
                          "previous": "unknown", "most_probable": "Osby", "status": "almost certain"}, ...],
             "changed": ["B1"],
             "observations": [{"id": "B1", "label": "t1", "step": 1, "candidate": "Osby", "claim": "keep",
                               "spans": ["..."]},
                              {"id": "B1", "label": "d1", "step": 1, "doc_id": "doc17", "candidate": "Osby",
                               "stance": "+", "spans": ["..."]}],
             "issues": [{"id": "B2", "code": "span_unverified", "detail": "no verified span", "label": "d3"}],
             "notes": [{"id": "B1", "code": "candidate_readded", "detail": "'Varby': dropped before, written again"}],
             "agent_turn": "...",
             "reply": "...", "errors": []}
    ...
            {"record": "step", "query_id": "q1", "iteration": 9, "agent_iteration": null, "final_update": true,
             "num_subqueries": 0, "num_docs": 0, "num_new_docs": 0, "new_item_precision": null, ...,
             "certainty": 0.5, "called": true, "docs": [], "beliefs": [...], "updates": [...], ...,
             "agent_turn": "<the answer turn's reasoning>", "reply": "...", "errors": []}
    last    {"record": "final", "query_id": "q1", "iteration": 9, "certainty": 0.7,
             "certainty_label": "probable", "certainty_formula": 0.5,
             "called": true,
             "final_score": {"status": "probable", "reason": "..."},
             "beliefs": [...],
             "references": [{"id": "B1", "references": [{"label": "d1", "step": 1, "doc_id": "doc17",
                                                          "title": "...", "spans": ["..."]}, ...],
                             "removed": [{"name": "Nils Berg", "status": null, "basis": "reasoning",
                                          "added_step": 1, "removed_step": 2,
                                          "reason": "dropped in t2: ..."}]}, ...],
             "agent_turn": "<the final answer>", "reply": "...", "errors": []}

The fields are described in ``uncertainty_quantification/methods/belief_model/README.md``
(step and final records, meta line) and ``uncertainty_quantification.methods.belief_model.init.sources``
(``BeliefState.apply``: the issue codes).  A belief's ``kind`` is
``closed`` (one fact with one answer: a clue, a hop, a member's value),
``aggregate`` (it combines the beliefs before it: a multi-clue query's
target, "the <type> that meets B1 to B<k>", or how a multi-member query's
answer follows from the members' values) or ``aspect`` (one aspect of a
report topic).  A step line is the iteration's update plus the light
state: ``beliefs`` is every belief's state after the step (an
aspect's ``status`` is its own, its facts' ``status`` "kept"),
``updates`` the reply's candidate updates with their reasons (an
aspect's status item has ``candidate`` null), ``observations`` the
observations that entered in the step (with their verified spans).  The
final line's ``certainty`` is s_T and its ``references`` gathers every
belief's observations over the sample, and the candidates the update
removed from it (``removed``, never shown).  The readable belief is in
``uq/belief_model/{model}/{query_id}.md`` (``uncertainty_quantification.methods.belief_model.views.log_view``).

The changes of every earlier schema are in
``uncertainty_quantification/methods/belief_model/SCHEMA_CHANGELOG.md``.
"""

import contextlib
import logging
import os
from typing import Any, Callable, Dict, Iterator, List, Optional

from ...base import DocsOf, Score, UQContext, UQMethod, UQOutput, UQScorer
from ...shared.saved_query import SavedQuery

logger = logging.getLogger(__name__)

#: The schema of the belief files (``SCHEMA_CHANGELOG.md``).
SCHEMA_VERSION = 57
#: The oldest schema the evaluation reads: from 54 on every field it reads
#: exists under its current name (54 renamed "criteria" to "beliefs").
EVAL_MIN_SCHEMA = 54


class BeliefModelUQ(UQMethod):
    """The belief model as an uncertainty quantification method: per query,
    its beliefs (``prepare``: made and banked before the workers start), one
    belief update per search iteration, then, on a short-answer query, the
    final update on the answer turn's reasoning and the final scorer on the
    answer (s_T)."""

    name = "belief_model"
    description = ("a belief state over the query's beliefs, updated per search iteration, "
                   "then a final score of the answer (--uq-model, --belief-source)")
    reads_documents = True
    schema_version = SCHEMA_VERSION
    eval_min_schema = EVAL_MIN_SCHEMA
    #: The rule-based score is the mean status probability of the final
    #: beliefs; the LLM score (s_T, the headline) is the final scorer's, set
    #: only when the scorer ran.
    scores = (
        Score("belief rule-based", "belief_rule_based", "certainty_formula"),
        Score("belief LLM score", "belief_llm_score", "certainty", headline=True,
              requires="final_score", label_field="certainty_label"),
    )
    #: A report's s_T: the certainty of its final belief (no final scorer).
    report_field = "certainty"

    def __init__(self, ctx: UQContext) -> None:
        super().__init__(ctx)
        self._source = None
        # Queries whose beliefs are made at once (a local server batches them).
        self._prepare_workers: Optional[int] = None

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        from . import check_belief_inputs
        check_belief_inputs(dataset, options["belief_source"], uq_model, options["max_beliefs"],
                            split=split, data_root=data_path)

    def _max_passage_tokens(self) -> Optional[int]:
        """The run's passage cut (the agent section): the belief update reads
        the text the agent was shown."""
        return (self.ctx.run_config.get("agent") or {}).get("max_passage_tokens")

    def settings(self) -> Dict[str, Any]:
        """The method, its LLM, the belief cap (as ``resolve_dataset_defaults``
        set it from the dataset), the belief source (asked and effective),
        the run's passage cut, the OpenRouter hosts of its calls (None: local
        or unpinned) and what wrote the gold beliefs and its check version
        (None: none written from facts): beliefs of another producer or
        check version are made again."""
        from indexing_corpus_dataset.shared.layout import effective_belief_source

        from . import belief_provider_pin, gold_producer
        options = self.ctx.options
        return {
            **super().settings(),
            "max_beliefs": options.get("max_beliefs"),
            "belief_source": options["belief_source"],
            "belief_source_effective": effective_belief_source(options["belief_source"], self.ctx.dataset),
            "max_passage_tokens": self._max_passage_tokens(),
            "openrouter_provider": belief_provider_pin(self.ctx.uq_model or ""),
            "gold_producer": gold_producer(self.ctx.dataset, options["belief_source"]),
        }

    def serve(self):
        return self._serve()

    @contextlib.contextmanager
    def _serve(self) -> Iterator[None]:
        """A locally served belief LLM (``vllm/``): its own vLLM server for
        the stage only (started after the generate stage released its GPUs),
        and more queries at once for belief init (the server batches them)."""
        if not (self.ctx.uq_model or "").startswith("vllm/"):
            yield
            return
        from reasoner_component.vllm_server import require_spec, serve
        previous = os.environ.get("BELIEF_VLLM_API_BASE")
        with serve(require_spec(self.ctx.uq_model)) as api_base:
            os.environ["BELIEF_VLLM_API_BASE"] = api_base
            self._prepare_workers = self.ctx.workers
            try:
                yield
            finally:
                # The server stops with the block: no later call may reach for it.
                self._prepare_workers = None
                if previous is None:
                    os.environ.pop("BELIEF_VLLM_API_BASE", None)
                else:
                    os.environ["BELIEF_VLLM_API_BASE"] = previous

    def prepare(self, questions: Dict[str, str]) -> None:
        """The beliefs of *questions*, made and banked before the workers
        start; the workers' belief models share this source and read every
        query's from the bank."""
        from . import build_belief_source, prepare_beliefs
        options = self.ctx.options
        self._source = build_belief_source(self.ctx.dataset, self.ctx.split, belief_model=self.ctx.uq_model,
                                           max_beliefs=options["max_beliefs"],
                                           belief_source=options["belief_source"], data_root=self.ctx.data_path)
        if self._prepare_workers:
            prepare_beliefs(self._source, questions, workers=self._prepare_workers)
        else:
            prepare_beliefs(self._source, questions)

    def new_scorer(self) -> "BeliefScorer":
        return BeliefScorer(self._build_model(), verbose=self.ctx.verbose)

    def _build_model(self):
        """One belief model (its own client and token meter) on the shared
        belief source: the belief updater and, for a short-answer query, the
        final scorer, both on ``--uq-model``.  A ``vllm/`` model is served
        locally (``init.factory.belief_llm``), e.g. a trained belief model."""
        from indexing_corpus_dataset.shared.layout import DATASET_SPECS

        from . import BeliefModel, belief_llm, build_belief_updater, build_final_scorer
        if self._source is None:
            raise RuntimeError("BeliefModelUQ.prepare must run before new_scorer (the beliefs)")
        query_shape = DATASET_SPECS[self.ctx.dataset].query_shape
        judge_llm = belief_llm(self.ctx.uq_model)
        belief_updater = build_belief_updater(judge_llm, model=self.ctx.uq_model, query_shape=query_shape,
                                              max_passage_tokens=self._max_passage_tokens())
        print(f"Belief model: belief updater {belief_updater.name}")
        # s_T: the final scorer on the same model (a short-answer query;
        # a report keeps the certainty of its final belief).
        final_scorer = build_final_scorer(judge_llm, model=self.ctx.uq_model, query_shape=query_shape)
        print(f"Belief model: final scorer {final_scorer.name if final_scorer else 'none (report: s_T from the belief)'}")
        return BeliefModel(
            belief_source=self._source,
            belief_updater=belief_updater,
            qrels=self.ctx.qrels or {},
            final_scorer=final_scorer,
            token_meter=getattr(judge_llm, "token_meter", None),
        )


def _belief_md(summary: Dict[str, Any], steps: List[Dict[str, Any]], final: Optional[Dict[str, Any]],
               qid: str, question: str) -> str:
    """The readable belief of one query: its beliefs, the belief after each
    search iteration, then the final belief."""
    from . import belief_md, init_md
    beliefs = summary.get("beliefs") or []
    parts = [f"# Belief · {qid}", "", question, "", init_md(summary)]
    parts += [belief_md(step, beliefs) for step in steps]
    if final is not None:
        parts.append(belief_md(final, beliefs, final=True))
    return "\n\n".join(parts) + "\n"


def _call_failed(record: Optional[Dict[str, Any]]) -> bool:
    """A record whose LLM call raised before any reply (the API or the
    server, not the model: a reply that did not parse is the model's)."""
    return bool(record) and bool(record.get("called")) and record.get("reply") is None


class BeliefScorer(UQScorer):
    """One worker's belief model over saved queries."""

    def __init__(self, belief_model, verbose: bool = False) -> None:
        self.belief_model = belief_model
        self.verbose = verbose

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        """Run the belief model over one saved query: reset, one observe per
        search iteration, finish on the answer turn (short-answer queries:
        the final update on its reasoning, then the final scorer on its
        answer; a report makes no call).  ``failed`` names what failed for
        a reason other than the model's reply (the beliefs, a call that
        raised before any reply, an exception); the query then stops there,
        is not saved, and the next uq stage runs it again.  *progress* gets
        the step being run: ``beliefs``, ``step k/N`` (N: the search
        iterations plus the final step), ``final``."""
        from . import beliefs_call_failed, verbose_print_belief, verbose_print_init

        model, verbose = self.belief_model, self.verbose
        qid = saved.qid
        summary: Dict[str, Any] = {"beliefs": []}
        n_steps = len(saved.iterations) + 1

        def out(failed: Optional[str] = None) -> UQOutput:
            steps, final = list(model.steps), model.final
            md = None if failed else _belief_md(summary, steps, final, qid, saved.question)
            return UQOutput(meta=model.meta(), steps=steps, final=final, md=md, failed=failed)

        progress("beliefs")
        try:
            model.reset(query_id=qid, query=saved.question)
            summary = model.init_summary()
        except Exception:
            logger.warning("Belief model reset failed for %s", qid, exc_info=True)
            return out("reset")
        if beliefs_call_failed(summary.get("belief_info") or {}):
            return out("beliefs")
        if verbose:
            verbose_print_init(summary, agent_name=f"Belief {qid}")
        beliefs = summary.get("beliefs") or []
        for k, it in enumerate(saved.iterations, 1):
            progress(f"step {k}/{n_steps}")
            try:
                record = model.observe(
                    subqueries=it.subqueries, docs=docs_of(it.doc_ids),
                    iter_num=it.agent_iteration, agent_turn=it.agent_turn,
                )
            except Exception:
                logger.warning("Belief model failed at iteration %s of %s", it.agent_iteration, qid, exc_info=True)
                return out(f"iteration {it.agent_iteration}")
            if _call_failed(record):
                return out(f"belief update call at iteration {it.agent_iteration}")
            if verbose:
                verbose_print_belief(it.agent_iteration, record, beliefs, agent_name=f"Belief {qid}")
        progress(f"step {n_steps}/{n_steps}, final")
        n_before = len(model.steps)
        try:
            model.finish_answer(saved.answer_reasoning, saved.answer)
        except Exception:
            logger.warning("Belief model final update or score failed for %s", qid, exc_info=True)
            return out("final")
        final_update = model.steps[n_before] if len(model.steps) > n_before else None
        if _call_failed(final_update):
            return out("final update call")
        if _call_failed(model.final):
            return out("final score call")
        if verbose and final_update is not None:
            verbose_print_belief(None, final_update, beliefs, agent_name=f"Belief {qid}")
        if verbose and model.final is not None:
            verbose_print_belief(None, model.final, beliefs, agent_name=f"Belief {qid}", final=True)
        return out()
