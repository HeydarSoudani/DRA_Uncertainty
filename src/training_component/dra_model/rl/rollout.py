"""Rollouts of stage rl and its validation: the inference agent itself, live.

A rollout is ``deep_research_agents.agents.belief_dra.BeliefDRA_Agent`` on one
question, with nothing of its loop repeated here: only its LLM client is
swapped.  :class:`EngineGenerator` samples each turn from the student on the
in-process vLLM engine (``training_component.common.engine.AsyncRolloutEngine``, its
prompt made by ``shared.prompt.chat_prompt`` as at inference) and keeps the
turn's prompt tokens, sampled tokens and their log-probs: the samples of the
policy gradient.  The agent searches with the run's retriever and reads the
frozen belief model's block after every search
(``uncertainty_quantification.methods.belief_model.LiveBelief``), exactly as
dra_inference runs it.

A trajectory ends by the agent's own answer (``ended`` = ``answer``).  The
turn cap (``rl.max_turns``) and a full context end it without an answer
(``max_turns``, ``context_limit``): the inference agent would force one, a
rollout does not (its reward is 0, and a forced answer is not a turn the
policy wrote on its own).  A trajectory that fails for another reason (the
belief model's server, the retriever) has an ``error`` and is left out of
the update.

A training rollout samples with the temperature alone (no top-p or top-k
cut), so the engine's log-probs are the policy's and the trainer's are
comparable; a turn stops at the inference agent's stop strings (a
``<tool_response>`` the model would write itself), which leaves the
log-probs of the sampled tokens as they are.  Validation samples as
dra_inference does (``utils.models.AGENT_SAMPLING["belief_dra"]``:
temperature, top-p, top-k and the stop strings), seeded per question and
turn, so the validation that picks the merged iteration is the agent as it
is evaluated.

The belief model does not read the answer turn of a rollout (its final
update and final score: records the reward never uses).
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from deep_research_agents.agents.belief_dra import BeliefDRA_Agent
from training_component.common.engine import PROMPT_TOO_LONG
from utils.models import AGENT_SAMPLING
from utils.token_meter import TokenMeter

logger = logging.getLogger(__name__)

ANSWER, MAX_TURNS, CONTEXT_LIMIT = "answer", "max_turns", "context_limit"
#: The finish reason of a turn cut at its token cap.
LENGTH = "length"
#: The agent's sampling at inference (dra_inference's ``belief_dra`` requests).
INFERENCE_SAMPLING = AGENT_SAMPLING["belief_dra"]
#: The stop strings of every turn, training and validation alike.
STOP = list(INFERENCE_SAMPLING["stop"])


def training_sampling(temperature: float) -> Dict[str, Any]:
    """The sampling of a training rollout: *temperature* alone, the inference stop strings."""
    return {"temperature": temperature, "stop": STOP}


def validation_sampling() -> Dict[str, Any]:
    """The sampling of a validation rollout: the agent's at inference."""
    return {k: INFERENCE_SAMPLING[k] for k in ("temperature", "top_p", "top_k")} | {"stop": STOP}


class RolloutStopped(Exception):
    """The rollout ended without an answer of the agent's own (the reason)."""


@dataclass
class Turn:
    """One sampled turn: its prompt, the sampled tokens and their log-probs."""
    prompt_ids: List[int]
    response_ids: List[int]
    logprobs: List[float]
    finish_reason: Optional[str]


@dataclass
class Trajectory:
    dataset: str
    qid: str
    turns: List[Turn] = field(default_factory=list)
    ended: Optional[str] = None
    answer: str = ""
    num_searches: int = 0
    #: What failed outside the policy (None: nothing); such a trajectory is not trained on.
    error: Optional[str] = None
    correct: Optional[bool] = None
    reward: Optional[float] = None

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.qid}"

    @property
    def cut_turns(self) -> int:
        """Turns cut at the turn's token cap (``rl.max_turn_tokens``)."""
        return sum(t.finish_reason == LENGTH for t in self.turns)


class _EngineLLM:
    """What ``BasicAgent`` reads of its LLM beside the generator: token
    meter and the current iteration (a rollout makes no forced answer call:
    ``_RolloutAgent._forced_answer``)."""

    def __init__(self) -> None:
        self.token_meter = TokenMeter()
        self.iteration: Optional[int] = None

    def reset(self) -> None:
        pass

    def extras(self) -> Dict[str, Any]:
        return {}

    def close(self) -> None:
        pass


class EngineGenerator:
    """The agent's LLM client of a rollout (module docstring).

    Args:
        engine: The student's ``AsyncRolloutEngine`` (``chat_prompt_fn``: ``shared.prompt.chat_prompt``).
        sampling: The sampling of every turn (:func:`training_sampling`,
            :func:`validation_sampling`): ``temperature`` and the other
            ``SamplingParams`` (top_p, top_k, stop).
        max_turn_tokens: The most tokens of one turn (reasoning and action).
        seed: The seed of the rollout's first turn, the next turns'
            counted on from it (None: unseeded, a training rollout).
        priority: The engine's priority of this rollout's calls (lower first).
    """

    def __init__(self, engine, sampling: Dict[str, Any], max_turn_tokens: int, seed: Optional[int] = None,
                 priority: int = 0) -> None:
        self.engine = engine
        self.temperature = sampling["temperature"]
        self.sampling = {k: v for k, v in sampling.items() if k != "temperature"}
        self.max_tokens = max_turn_tokens
        self.seed = seed
        self.priority = priority
        self.llm = _EngineLLM()
        self.turns: List[Turn] = []

    def complete(self, messages, strip_think: bool = False, temperature: Optional[float] = None, **kwargs) -> str:
        """The next turn's text after *messages* (the agent's own temperature is not used: the rollout's is)."""
        sampling = dict(self.sampling)
        if self.seed is not None:
            sampling["seed"] = self.seed + len(self.turns)
        gen = self.engine.generate_ids(self.engine.prompt_ids(messages), temperature=self.temperature,
                                       max_tokens=self.max_tokens, priority=self.priority, sampling=sampling)
        if gen.finish_reason == PROMPT_TOO_LONG:
            raise RolloutStopped(CONTEXT_LIMIT)
        self.turns.append(Turn(gen.prompt_ids, gen.response_ids, gen.logprobs, gen.finish_reason))
        return gen.text or ""


class _RolloutAgent(BeliefDRA_Agent):
    """The inference agent; a stop of the rollout is kept as its reason
    (``stopped``), and what failed outside the policy as ``failed``
    (``BasicAgent.run_single`` turns every error into None)."""

    stopped: Optional[str] = None
    failed: Optional[str] = None

    def inference(self, question: str, generation_temp: float = 0.7) -> tuple:
        self.stopped = self.failed = None
        try:
            return super().inference(question, generation_temp)
        except RolloutStopped as stop:
            # An ordinary end of a rollout, not an error of the query: an
            # empty result, the reason kept.
            self.stopped = str(stop)
            return [], "", 0
        except Exception as exc:  # noqa: BLE001 (recorded, then run_single's handling)
            self.failed = f"{type(exc).__name__}: {exc}"
            raise

    def _forced_answer(self, messages, question, reasoning_path, action_type: str) -> str:
        raise RolloutStopped(MAX_TURNS if action_type == "max_iter_force" else CONTEXT_LIMIT)

    def _belief_finish(self, reasoning_path, prediction) -> None:
        """No final update or final score: the reward does not read them."""


def run_trajectory(question: Dict[str, Any], engine, *, search_tool, belief, sampling: Dict[str, Any],
                   max_turns: int, max_turn_tokens: int, seen_top_k: int, max_passage_tokens: int,
                   seed: Optional[int] = None, priority: int = 0) -> Trajectory:
    """One rollout on *question* (a row of the RL questions).  *belief*: the
    rollout's ``LiveBelief`` (None: no belief block); *sampling*, *seed*:
    :class:`EngineGenerator`'s."""
    traj = Trajectory(dataset=question["dataset"], qid=question["qid"])
    generator = EngineGenerator(engine, sampling, max_turn_tokens, seed=seed, priority=priority)
    agent = _RolloutAgent(llm_client=generator, retriever=None, max_iteration=max_turns, seen_top_k=seen_top_k,
                          verbose=False, belief=belief)
    agent.max_passage_tokens = max_passage_tokens
    agent.search_tool = search_tool
    try:
        result = agent.run_single(query_id=question["qid"], query_text=question["question"],
                                  temperature=generator.temperature)
    except Exception as exc:  # noqa: BLE001
        result, agent.failed = None, f"{type(exc).__name__}: {exc}"
    traj.turns = generator.turns
    if agent.stopped is not None:
        traj.ended = agent.stopped
    elif result is None:
        traj.error = agent.failed or "the agent returned no result"
    else:
        chat = getattr(agent, "_chat", None) or {}
        traj.ended = chat.get("ended", ANSWER)
        traj.answer = result.get("generation") or ""
        traj.num_searches = int(result.get("num_searches") or 0)
    if traj.ended in (MAX_TURNS, CONTEXT_LIMIT):
        traj.num_searches = getattr(agent, "_search_steps", 0) or 0
    return traj


def run_trajectories(jobs: List[Dict[str, Any]], run_one: Callable[[Dict[str, Any]], Trajectory]) -> List[Trajectory]:
    """``run_one(question)`` for every question of *jobs* at once, each in
    its own thread (the engine batches their calls); in the order of *jobs*."""
    if not jobs:
        return []
    with ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="rollout") as pool:
        return list(pool.map(run_one, jobs))
