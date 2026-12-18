"""One belief chain over an episode: the inference belief model itself.

A chain is the belief model of the uq method ``belief_model``
(``uncertainty_quantification.methods.belief_model``: ``BeliefModel``, built
by its ``build_belief_model``) run over a saved episode exactly as the uq
stage runs it (``pipeline.uq_stage``, ``BeliefModelUQ``'s scorer):
reset (the beliefs), one ``observe`` per search iteration, then
``finish_answer`` on the answer turn's saved reasoning and answer (the
final update call, then the final scorer's call).  Only the LLM client
differs: every call of the belief model goes through a ``ChainClient``,
which records it (its kind, step and attempt, the messages and the reply).
The belief source, the updater and the final scorer each get their own
view of the client (``ChainClient.role``), so a call's kind is the role
that made it: the final update is an update call of step N + 1, the final
score a score call of the same step.

* ``ReplayClient`` returns the teacher's saved reply of the call (SFT
  samples: the prompts are rebuilt by the belief model, byte for byte);
* ``rl.rollout.SampledClient`` samples the student's reply (RL and
  validation).

The beliefs are the episode's gold beliefs (``GoldBeliefs``, as the
uq stage gives a training dataset's query: made from the dataset's
annotation with the teacher's texts, ``init.fact_gold`` /
``init.trqa_gold``, read from the teacher's bank by
``runs.read_gold_rows``), or the student's own init call
(``LLMBeliefSource`` on the chain's client).  The client's sampling
settings are its own: the temperature the belief model passes is ignored.

A chain stops where the uq stage would leave the query unsaved
(``call_failed``: a call that raised before any reply; the init call's
failure, ``beliefs_call_failed``): its ``error`` names the call.  An RL
training chain also stops at the step its caller's *stop* names (its first
failed gate, ``rl.rollout.gate_failed``).
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from indexing_corpus_dataset.shared.layout import DATASET_SPECS, extraction_kind
from training_data.runs import DocumentStore, Episode

from .config import GOLD_INIT, SFT_TASKS

#: Call kinds.
INIT, UPDATE, SCORE = "init", "update", "score"
assert (INIT, UPDATE, SCORE) == SFT_TASKS
#: The model name the student's calls are recorded under.
STUDENT = "student"


@dataclass
class CallRecord:
    """One LLM call of a chain."""
    kind: str
    step: Optional[int]
    attempt: int
    messages: List[Dict[str, str]]
    reply: str
    max_tokens: int = 4096
    # Sampled calls only (rl.rollout): token ids, vLLM log-probs, finish reason.
    prompt_ids: List[int] = field(default_factory=list)
    response_ids: List[int] = field(default_factory=list)
    logprobs: List[float] = field(default_factory=list)
    finish_reason: Optional[str] = None


class ChainClient:
    """The LLM calls of one chain: records every call; subclasses produce
    the reply (``_reply``).  The belief model's components call it through
    ``role`` (one view per call kind); a call's step is the one set by
    ``at_step``, its attempt counted per (kind, step) from 1."""

    def __init__(self) -> None:
        self.calls: List[CallRecord] = []
        self._step: Optional[int] = None
        self._attempts: Dict[Tuple[str, Optional[int]], int] = {}

    def at_step(self, step: Optional[int]) -> None:
        """The next calls are those of *step* (None: the init call)."""
        self._step = step

    def role(self, kind: str) -> "RoleClient":
        """The LLM client (``complete``) whose calls are of *kind*."""
        return RoleClient(self, kind)

    def record(self, kind: str, messages: List[Dict[str, str]], max_tokens: int) -> str:
        key = (kind, self._step)
        self._attempts[key] = self._attempts.get(key, 0) + 1
        call = CallRecord(kind, self._step, self._attempts[key], [dict(m) for m in messages], "", max_tokens)
        self._reply(call, max_tokens)
        self.calls.append(call)
        return call.reply

    def _reply(self, record: CallRecord, max_tokens: int) -> None:
        raise NotImplementedError


class RoleClient:
    """The LLM client the belief model's component of one call kind gets
    (``complete(messages, **kwargs)``, the interface of the inference
    clients); its sampling settings are the chain client's own."""

    def __init__(self, chain_client: ChainClient, kind: str) -> None:
        self._chain_client = chain_client
        self._kind = kind

    def complete(self, messages: List[Dict[str, str]], max_tokens: int = 4096, **_: Any) -> str:
        return self._chain_client.record(self._kind, messages, max_tokens)


class ReplayClient(ChainClient):
    """Returns the saved reply of each call (*replies*, by ``(kind,
    step)``); a call without one gets an empty reply and is listed in
    ``unexpected``."""

    def __init__(self, replies: Dict[Tuple[str, int], str]) -> None:
        super().__init__()
        self.replies = replies
        self.unexpected: List[Tuple[str, Optional[int]]] = []

    def _reply(self, record: CallRecord, max_tokens: int) -> None:
        reply = self.replies.get((record.kind, record.step))
        if reply is None:
            self.unexpected.append((record.kind, record.step))
        record.reply = reply or ""


def gold_belief_source(episode: Episode):
    """The episode's gold beliefs as the uq stage gives them
    (id, text, the kind of the shape; from the teacher's bank,
    ``runs.read_gold_rows``)."""
    from uncertainty_quantification.methods.belief_model import Belief, BeliefSource, belief_kinds

    rows = episode.gold_beliefs
    beliefs = [Belief(id=c["id"], text=c["text"], kind=kind)
               for c, kind in zip(rows, belief_kinds(episode.query_shape, [c["text"] for c in rows]))]

    class GoldBeliefs(BeliefSource):
        def get(self, query_id, query):
            return list(beliefs), {"belief_source": "gold", "errors": []}

    return GoldBeliefs()


def init_source(dataset: str, client: Any):
    """The belief init call of *dataset*'s queries on *client*, as a query
    without gold beliefs gets it (the dataset's shape and cap)."""
    from uncertainty_quantification.methods.belief_model import LLMBeliefSource

    spec = DATASET_SPECS[dataset]
    return LLMBeliefSource(llm_client=client, max_beliefs=spec.max_beliefs, model_name=STUDENT,
                           query_shape=spec.query_shape, kind=extraction_kind(dataset))


def build_belief_model(episode: Episode, client: ChainClient, beliefs: str = GOLD_INIT):
    """The belief model of a chain, built as the uq method builds it
    (``build_belief_model``): *client* for every call (one view per call
    kind), the run's passage cut, the gold beliefs or the student's own init."""
    from uncertainty_quantification.methods.belief_model import build_belief_model as build

    source = gold_belief_source(episode) if beliefs == GOLD_INIT else init_source(episode.dataset, client.role(INIT))
    model = build(source, update_llm=client.role(UPDATE), score_llm=client.role(SCORE), model=STUDENT,
                  query_shape=episode.query_shape, max_passage_tokens=episode.max_passage_tokens)
    if model.component_names["final_scorer"] is None:
        raise ValueError(f"{episode.key}: query shape {episode.query_shape} has no final scorer (a report)")
    return model


@dataclass
class ChainResult:
    episode: Episode
    client: ChainClient
    beliefs: List[Dict[str, Any]] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    final: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    @property
    def calls(self) -> List[CallRecord]:
        return self.client.calls

    @property
    def s_T(self) -> Optional[float]:
        """The final scorer's probability, None when its reply did not parse."""
        if self.final is None or not self.final.get("final_score"):
            return None
        return self.final.get("certainty")


def run_chain(episode: Episode, client: ChainClient, store: DocumentStore, beliefs: str = GOLD_INIT,
              stop: Optional[Callable[[ChainClient, Dict[str, Any]], bool]] = None) -> ChainResult:
    """The belief model over *episode* with *client* (see the module
    docstring).  An exception, a call that failed as the uq stage counts
    it (``call_failed``), or a step record *stop* is true of, stops the
    chain (``error``)."""
    from uncertainty_quantification.methods.belief_model import beliefs_call_failed

    result = ChainResult(episode, client)
    model = None
    try:
        model = build_belief_model(episode, client, beliefs)
        client.at_step(None)
        model.reset(query_id=episode.qid, query=episode.question)
        summary = model.init_summary()
        result.beliefs = summary["beliefs"]
        if beliefs_call_failed(summary.get("belief_info") or {}):
            result.error = "belief init call"
        elif not result.beliefs:
            result.error = "no beliefs"
        else:
            result.error = _observe_all(episode, client, store, model, stop)
    except Exception as e:  # noqa: BLE001 - one chain, reported by the caller
        result.error = f"{type(e).__name__}: {e}"
    if model is not None:
        result.steps = list(model.steps)
        result.final = model.final
    return result


def _observe_all(episode: Episode, client: ChainClient, store: DocumentStore, model: Any,
                 stop: Optional[Callable[[ChainClient, Dict[str, Any]], bool]] = None) -> Optional[str]:
    """One update per search iteration, then the final update and score
    (``finish_answer``); the failed call (or the step *stop* named) that
    stopped it, None when none."""
    from uncertainty_quantification.methods.belief_model import call_failed

    for k, it in enumerate(episode.saved.iterations, 1):
        client.at_step(k)
        record = model.observe(subqueries=it.subqueries, docs=store.docs(episode, it.doc_ids),
                               iter_num=it.agent_iteration, agent_turn=it.agent_turn)
        if call_failed(record):
            return f"belief update call at iteration {it.agent_iteration}"
        if stop is not None and stop(client, record):
            return f"stopped: failed gate at iteration {it.agent_iteration}"
    client.at_step(len(episode.saved.iterations) + 1)
    n_before = len(model.steps)
    model.finish_answer(episode.saved.answer_reasoning, episode.saved.answer)
    if len(model.steps) > n_before and call_failed(model.steps[n_before]):
        return "final update call"
    if call_failed(model.final):
        return "final score call"
    return None
