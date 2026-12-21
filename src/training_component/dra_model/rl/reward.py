"""The reward of a rollout and the advantage of its turns.

Reward: 1 when the trajectory ended by the agent's own answer and the answer
is judged correct, else 0 (the format gate times the outcome, as the search
agent literature's outcome reward).  The judge is the evaluation's
(``evaluation.generation.llm_judge.AccuracyEvaluator.judge``, the grader
prompt and judge model of dra_inference's accuracy), so the reward is the
metric the agent is evaluated with.  A trajectory whose judge call failed
has no reward and is left out of the update.

Advantage: the reward minus the mean reward of the trajectories of the same
question (the group), no division by the group's spread; a group whose
trajectories all got the same reward teaches nothing (advantage 0).

The reward is this one function (:func:`trajectory_reward`): terms for fewer
searches or for the use of the belief are added here.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from .rollout import ANSWER, Trajectory

JUDGE_THREADS = 32


def trajectory_reward(traj: Trajectory) -> Optional[float]:
    """The reward of *traj* once judged (None: not trained on)."""
    if traj.error is not None:
        return None
    if traj.ended != ANSWER or not traj.answer.strip():
        return 0.0
    if traj.correct is None:
        return None
    return 1.0 if traj.correct else 0.0


class AnswerJudge:
    """The evaluation's LLM judge on single answers."""

    def __init__(self, judge_model: Optional[str] = None) -> None:
        from evaluation.generation.llm_judge import AccuracyEvaluator
        self._evaluator = AccuracyEvaluator(answers={}, **({"judge_model": judge_model} if judge_model else {}))

    def judge(self, traj: Trajectory, question: Dict[str, Any]) -> Optional[bool]:
        """Whether *traj*'s answer is correct (None: the judge failed)."""
        from evaluation.generation.llm_judge import correct_answer_text
        verdict = self._evaluator.judge(question["question"], traj.answer,
                                        correct_answer_text(question["answer"], question.get("aliases")))
        return None if verdict.get("judge_error") else bool(verdict.get("correct"))


def score(trajectories: List[Trajectory], questions: Dict[str, Dict[str, Any]], judge: AnswerJudge) -> None:
    """Sets ``correct`` and ``reward`` of every trajectory (the answered ones judged, in threads)."""
    todo = [t for t in trajectories if t.error is None and t.ended == ANSWER and t.answer.strip()]
    if todo:
        with ThreadPoolExecutor(max_workers=min(JUDGE_THREADS, len(todo)), thread_name_prefix="judge") as pool:
            for traj, correct in zip(todo, pool.map(lambda t: judge.judge(t, questions[t.key]), todo)):
                traj.correct = correct
    for traj in trajectories:
        traj.reward = trajectory_reward(traj)


def advantages(groups: List[List[Trajectory]]) -> Dict[int, float]:
    """``{id(trajectory): advantage}`` of the rewarded trajectories of each
    group with two or more of them (module docstring)."""
    out: Dict[int, float] = {}
    for group in groups:
        rewarded = [t for t in group if t.reward is not None]
        if len(rewarded) < 2:
            continue
        mean = sum(t.reward for t in rewarded) / len(rewarded)
        for t in rewarded:
            out[id(t)] = t.reward - mean
    return out
