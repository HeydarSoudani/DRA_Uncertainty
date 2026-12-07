"""R2C: N new runs from perturbed reasoning steps of the trajectory (``--uq-method r2c``).

Paper:        Soudani et al., "Uncertainty Quantification for
              Retrieval-Augmented Reasoning", SIGIR 2026 (arXiv 2510.11483):
              R2C, Retrieval-Augmented Reasoning Consistency.
Code:         https://github.com/HeydarSoudani/R2C, commit f8bca17,
              ``run_uncertainty_estimation/consistency_methods/rag_consistency.py``
              (``RagConsistency``; its actions in ``models/trace_augmentor.py``,
              ``actions``), scored by ``ue_methods/majority_voting.py``.

What it does.  Each new run applies one action to one search step of the
trajectory and lets the agent go on from there with its own model,
settings and search tool, so the perturbation reaches both the retriever
and the generator; the confidence is the share of the N answers
equivalent to the agent's answer (``shared.answer_equivalence``).

As R2C's code, with the action set ``qp_ct_av`` (all three actions):
* N draws of a (search step k, action) pair with replacement
  (``random.choice`` of the step, then of the action), grouped by pair in
  the order first drawn (``Counter``); the helper calls of a group make its
  ``repeat`` perturbations at once;
* ``qp``: steps before k kept; step k keeps its reasoning, its query is
  replaced by a paraphrase and searched again; the agent goes on;
* ``ct``: steps up to k kept; a new step is added, a critical reasoning
  that rejects what step k retrieved and a new query, searched; the agent
  goes on;
* ``av``: the trajectory is dropped; a first step shows one document, a
  summary (for the question) of every document the trajectory showed
  (R2C's id "-1"), then a step that checks the agent's answer against it
  and a new query, searched; the agent goes on;
* a trajectory without a search step falls back to RRR consistency
  (``fallback``).

Where it departs, and why (``shared.resampling`` for the rest):
* A step is one agent iteration.  For an iteration with several search
  calls, ``qp`` paraphrases each query (sample i takes the i-th paraphrase
  of each) and ``ct`` reads them joined by "; " as the original query
  (user decision 2026-12-01; R2C's steps have one query).
* The made-up steps are given to the agent as its own turns: the reasoning
  as the turn's reasoning, the query as a search call, the documents as its
  output (the first ``seen_top_k`` the run's search tool returns, as the
  agent sees a search); the ``av`` summary document is shown as any
  document, so cut to the run's ``max_passage_tokens``.
* The helper calls and the equivalence judge run on the uq model, for
  R2C's secondary model (``actions``); N = 5 (R2C 10).  The new runs
  decode with the agent's own sampling (temperature 1.0, as R2C's
  ``consistency_temperature``).
* The RRR fallback regenerates the whole answer turn (``rrr_consistency``).

Files: ``shared.resampling``; ``action`` is ``qp``, ``ct`` or ``av``,
``cut`` the saved iterations kept unchanged (0 for ``av``), and
``perturbation`` what the action made (queries, thoughts, summary, the
documents' ids).
"""

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from deep_research_agents.shared.prefix import PrefixCall, PrefixTurn
from utils.documents import doc_id

from ...base import Score
from ...shared.resampling import N_SAMPLES, ResamplingMethod, SampleInput, SamplePlan, last_step_plans
from ...shared.saved_query import corpus_doc
from . import actions

#: R2C's action set ``qp_ct_av`` (user decision 2026-12-01: all three).
ACTIONS = ("qp", "ct", "av")
#: The id of the ``av`` summary document (R2C's).
SUMMARY_DOC_ID = "-1"


def _ids(docs: List[Dict[str, Any]]) -> List[str]:
    return [doc_id(d) for d in docs]


class R2CUQ(ResamplingMethod):
    """Agreement of N runs from perturbed steps (qp, ct, av) with the agent's answer."""

    name = "r2c"
    description = (f"share of {N_SAMPLES} new runs of the agent, each after one of R2C's actions (query paraphrasing, "
                   "critical rethinking, answer validation) on a random search iteration, whose answer is "
                   "equivalent to its answer (R2C, SIGIR 2026)")
    scores = (Score("R2C", "r2c", "confidence", headline=True),)
    prompt_dir = actions.PROMPT_DIR

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "action_set": list(ACTIONS), "helper_max_tokens": actions.MAX_TOKENS,
                "helper_temperature": actions.TEMPERATURE,
                "first_paraphrase_temperature": actions.FIRST_PARAPHRASE_TEMPERATURE,
                "retry": actions.RETRY}

    def plan_samples(self, given: SampleInput) -> Tuple[List[SamplePlan], Optional[str]]:
        turns = given.turns
        if not turns:
            return last_step_plans(turns, self.n_samples), "rrr_consistency"
        pairs = [(given.rng.choice(range(len(turns))), given.rng.choice(ACTIONS)) for _ in range(self.n_samples)]
        plans: List[SamplePlan] = []
        for (k, action), repeat in Counter(pairs).items():
            if action == "qp":
                plans += self._query_paraphrasing(given, k, repeat)
            elif action == "ct":
                plans += self._critical_rethinking(given, k, repeat)
            else:
                plans += self._answer_validation(given, repeat)
        return plans, None

    def _query_paraphrasing(self, given: SampleInput, k: int, repeat: int) -> List[SamplePlan]:
        """``qp`` on step k: its reasoning kept, each query paraphrased and
        searched again."""
        turn = given.turns[k]
        paraphrases = [actions.paraphrase_queries(given.llm, call.query, repeat) for call in turn.calls]
        plans = []
        for i in range(repeat):
            calls = []
            for call, options in zip(turn.calls, paraphrases):
                query = options[i].strip()
                calls.append(PrefixCall(query, given.search(query, turn.reasoning) if query else []))
            new_turn = PrefixTurn(reasoning=turn.reasoning, calls=calls, iteration=turn.iteration,
                                  output_tokens=turn.output_tokens)
            plans.append(SamplePlan(
                prefix=given.turns[:k] + [new_turn], cut=k, action="qp",
                perturbation={"step": k, "original_queries": [c.query for c in turn.calls],
                              "queries": [c.query for c in calls], "doc_ids": [_ids(c.docs) for c in calls]}))
        return plans

    def _critical_rethinking(self, given: SampleInput, k: int, repeat: int) -> List[SamplePlan]:
        """``ct`` after step k: a critical thought and its new query, searched."""
        turn = given.turns[k]
        original = "; ".join(call.query for call in turn.calls)
        thinks, queries = actions.critical_rethinking(given.llm, original, repeat)
        plans = []
        for think, query in zip(thinks, queries):
            think, query = think.strip(), query.strip()
            docs = given.search(query, think) if query else []
            new_turn = PrefixTurn(reasoning=think, calls=[PrefixCall(query, docs)])
            plans.append(SamplePlan(
                prefix=given.turns[:k + 1] + [new_turn], cut=k + 1, action="ct",
                perturbation={"step": k, "original_query": original, "think": think, "query": query,
                              "doc_ids": _ids(docs)}))
        return plans

    def _answer_validation(self, given: SampleInput, repeat: int) -> List[SamplePlan]:
        """``av``: a summary of every shown document as the only first step,
        then a step that checks the agent's answer and searches."""
        docs = [d for turn in given.turns for call in turn.calls for d in call.docs]
        summaries = actions.summarize_documents(given.llm, given.saved.question, docs, repeat,
                                                self.max_passage_tokens())
        retriever_name = self._searcher_section()["retriever_name"]
        plans = []
        for summary in summaries:
            think, query = actions.validate_answer(given.llm, given.saved.question, given.answer, summary)
            think, query = think.strip(), query.strip()
            found = given.search(query, think) if query else []
            summary_doc = corpus_doc(SUMMARY_DOC_ID, f"\n{summary}", retriever_name)
            prefix = [PrefixTurn(reasoning="", calls=[PrefixCall("", [summary_doc])], iteration=1),
                      PrefixTurn(reasoning=think, calls=[PrefixCall(query, found)], iteration=2)]
            plans.append(SamplePlan(
                prefix=prefix, cut=0, action="av",
                perturbation={"summary": summary, "think": think, "query": query, "doc_ids": _ids(found),
                              "summarized_docs": len(actions.unique_documents(docs))}))
        return plans
