"""The belief model as an uncertainty quantification method
(``--uq-method belief_model``): :class:`BeliefModelUQ` and its scorer.

The files of the belief model, under ``uq/belief_model/{model}_{source}/`` (one
folder per belief LLM, ``--uq-model``, and belief source, gold or silver,
:meth:`BeliefModelUQ.run_name`; ``utils.run_files.uq``): one line per
query in ``queries.jsonl`` (its meta, the step certainties and the final
record's scores), and per query ``queries/{query_id}.jsonl`` (its detail)
and ``queries/{query_id}.md`` (the readable belief).

``BeliefModel`` records a ``meta`` record, one ``step`` record per search
iteration, then, on a short-answer query, the final update's ``step``
record (``final_update`` true: the update on the answer turn's reasoning,
without the final answer), then one ``final`` record (the final scorer on
b_T and the final answer; a report has no final update and its s_T is the
certainty of the last step's belief), when the query has an answer turn.
The files are the input of the offline analysis and of belief model
training (``utils.run_files.read_uq_query`` joins them back into
``(meta, steps, final)``). Correctness labels stay in the accuracy output
(``eval/generation/accuracy.jsonl``, same ``query_id`` key). The run settings (agent, beliefs and belief update models, belief cap,
retriever) are in the run's ``run_config.json``; the per-iteration seen doc
ids and queries in the trajectory file (``trajectory/{query_id}.jsonl``),
which the uq stage reads (``pipeline.uq_stage``).

The records, schema_version 59, as ``read_uq_query`` gives them back.  In
the files, the summary line holds ``meta``, ``step_scores`` (``{"iteration":
[...], "certainty": [...]}``: each step's s_t, ``step_scores``) and the
final record without its detail fields (``beliefs``, ``references``,
``agent_turn``, ``reply``: ``detail_fields``); the detail file holds the
step records without ``certainty``, then the final's detail fields::

    meta    {"num_beliefs": 3, "num_iterations": 8, "num_unique_docs": 34, "num_relevant": 6,
             "beliefs": [{"id": "B1", "text": "...", "kind": "closed"}, ...],
             "belief_info": {"model": ..., "query_shape": "multi_hop", "errors": [], "bank": "hit"},
             "tokens": {"input_tokens": 51234, "output_tokens": 8120, "total_tokens": 59354, "num_calls": 9}}

    step    {"iteration": 1, "agent_iteration": 0, "final_update": false,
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
            {"iteration": 9, "agent_iteration": null, "final_update": true,
             "num_subqueries": 0, "num_docs": 0, "num_new_docs": 0, "new_item_precision": null, ...,
             "certainty": 0.5, "called": true, "docs": [], "beliefs": [...], "updates": [...], ...,
             "agent_turn": "<the answer turn's reasoning>", "reply": "...", "errors": []}
    final   {"iteration": 9, "certainty": 0.7,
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
(step and final records, meta line) and ``uncertainty_quantification.methods.belief_model.core.issues``
(the issue and note codes of ``BeliefState.apply``).  A belief's ``kind`` is
``closed`` (one fact with one answer: a clue, a hop, a member's value),
``aggregate`` (it combines the beliefs before it: a multi-clue query's
target, "the <type> that meets B1 to B<k>", or how a multi-member query's
answer follows from the members' values) or ``aspect`` (one aspect of a
report topic).  A step line is the iteration's update plus the light
state: ``beliefs`` is every belief's state after the step (an
aspect's facts carry its ``status``, its WEP), ``updates`` one record
per belief item of the reply with its reason (``most_probable`` the
most probable candidate kept, null on an aspect), ``observations`` the
observations that entered in the step (with their verified spans).  The
final line's ``certainty`` is s_T and its ``references`` gathers every
belief's observations over the sample, and the candidates the update
removed from it (``removed``, never shown).  The readable belief is in
``uq/belief_model/{model}_{source}/queries/{query_id}.md`` (``uncertainty_quantification.methods.belief_model.views.log_view``).

The changes of every earlier schema are in
``uncertainty_quantification/methods/belief_model/SCHEMA_CHANGELOG.md``.
"""

import logging
from typing import Any, Callable, Dict, List, Optional

from ...base import DocsOf, Score, UQContext, UQMethod, UQOutput, UQScorer
from ...shared.saved_query import SavedQuery

logger = logging.getLogger(__name__)

#: The schema of the belief files (``SCHEMA_CHANGELOG.md``).
SCHEMA_VERSION = 59


class BeliefModelUQ(UQMethod):
    """The belief model as an uncertainty quantification method: per query,
    its beliefs (made or read from the bank in its own turn, ``BeliefModel.reset``), one
    belief update per search iteration, then, on a short-answer query, the
    final update on the answer turn's reasoning and the final scorer on the
    answer (s_T)."""

    name = "belief_model"
    description = ("a belief state over the query's beliefs, updated per search iteration, "
                   "then a final score of the answer (--uq-model, --belief-source)")
    reads_documents = True
    #: Calls per search iteration (init, update, final score): the stage's server.
    uq_backend = "vllm"
    schema_version = SCHEMA_VERSION
    #: s_t of each step in the summary line; the large final fields in the
    #: query's detail file.
    step_key = "iteration"
    step_scores = ("certainty",)
    detail_fields = ("beliefs", "references", "agent_turn", "reply")
    #: The rule-based score is the mean status probability of the final
    #: beliefs; the LLM score (s_T, the headline) is the final scorer's, set
    #: only when the scorer ran.
    scores = (
        Score("Belief rule-based", "belief_rule_based", "certainty_formula"),
        Score("Belief LLM score", "belief_llm_score", "certainty", headline=True,
              requires="final_score", label_field="certainty_label"),
    )
    #: A report's s_T: the certainty of its final belief (no final scorer).
    report_field = "certainty"

    def __init__(self, ctx: UQContext) -> None:
        super().__init__(ctx)
        self._source = None

    @classmethod
    def run_name(cls, uq_model_name: Optional[str], dataset: str, options: Dict[str, Any]) -> str:
        """``belief_model/{model}_{source}``: the effective belief source
        (``layout.effective_belief_source``, gold or silver) ends the name,
        so the runs of both sources of one model stay side by side, e.g.
        ``belief_model/qwen3.5_4b_vllm_silver``."""
        from indexing_corpus_dataset.shared.layout import effective_belief_source
        source = effective_belief_source(options["belief_source"], dataset)
        return f"{super().run_name(uq_model_name, dataset, options)}_{source}"

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        from . import check_belief_inputs
        check_belief_inputs(dataset, options["belief_source"], uq_model, options["max_beliefs"],
                            split=split, data_root=data_path)

    def settings(self) -> Dict[str, Any]:
        """The method, its LLM, the belief cap (as ``resolve_dataset_defaults``
        set it from the dataset), the belief source (asked and effective),
        the run's passage cut, the OpenRouter hosts of its calls (None: local
        or unpinned) and what wrote the gold beliefs and its check version
        (None: none written from facts): beliefs of another producer or
        check version are made again."""
        from indexing_corpus_dataset.shared.layout import effective_belief_source

        from ...shared.uq_llm import precision_pin
        from . import gold_producer
        options = self.ctx.options
        return {
            **super().settings(),
            "max_beliefs": options.get("max_beliefs"),
            "belief_source": options["belief_source"],
            "belief_source_effective": effective_belief_source(options["belief_source"], self.ctx.dataset),
            "max_passage_tokens": self.max_passage_tokens(),
            "openrouter_provider": precision_pin(self.ctx.uq_model or ""),
            "gold_producer": gold_producer(self.ctx.dataset, options["belief_source"]),
        }

    def prepare(self) -> None:
        """The belief source the workers' belief models share, set up once
        (``BeliefSource.prepare``); no belief is made here.  Each query's
        beliefs are made in its own turn, before its updates
        (``BeliefModel.reset``): read from the dataset's belief bank, or
        made and added to it, so the next run reads them."""
        from . import build_belief_source
        options = self.ctx.options
        self._source = build_belief_source(self.ctx.dataset, self.ctx.split, belief_model=self.ctx.uq_model,
                                           max_beliefs=options["max_beliefs"],
                                           belief_source=options["belief_source"], data_root=self.ctx.data_path)
        self._source.prepare()

    def new_scorer(self) -> "BeliefScorer":
        return BeliefScorer(self._build_model(), verbose=self.ctx.verbose)

    def _build_model(self):
        """One belief model (its own client and token meter) on the shared
        belief source: the belief updater and, for a short-answer query, the
        final scorer, both on ``--uq-model`` (``build_belief_model``, as
        belief training builds it).  A ``vllm/`` model is served locally
        (``init.factory.belief_llm``), e.g. a trained belief model."""
        from indexing_corpus_dataset.shared.layout import DATASET_SPECS

        from . import belief_llm, build_belief_model
        if self._source is None:
            raise RuntimeError("BeliefModelUQ.prepare must run before new_scorer (the beliefs)")
        judge_llm = belief_llm(self.ctx.uq_model)
        model = build_belief_model(
            self._source, update_llm=judge_llm, score_llm=judge_llm, model=self.ctx.uq_model,
            query_shape=DATASET_SPECS[self.ctx.dataset].query_shape,
            max_passage_tokens=self.max_passage_tokens(), qrels=self.ctx.qrels,
            token_meter=getattr(judge_llm, "token_meter", None),
        )
        names = model.component_names
        print(f"Belief model: belief updater {names['belief_updater']}")
        # s_T: the final scorer on the same model (a short-answer query;
        # a report keeps the certainty of its final belief).
        print(f"Belief model: final scorer {names['final_scorer'] or 'none (report: s_T from the belief)'}")
        return model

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
        from . import beliefs_call_failed, call_failed, verbose_print_belief, verbose_print_init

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
            if call_failed(record):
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
        if call_failed(final_update):
            return out("final update call")
        if call_failed(model.final):
            return out("final score call")
        if verbose and final_update is not None:
            verbose_print_belief(None, final_update, beliefs, agent_name=f"Belief {qid}")
        if verbose and model.final is not None:
            verbose_print_belief(None, model.final, beliefs, agent_name=f"Belief {qid}", final=True)
        return out()
