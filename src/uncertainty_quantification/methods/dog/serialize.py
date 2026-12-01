"""The DAG builder's prompt: DoG's reference code ``ip`` and ``ap`` (the
playground bundle, ``shared.tool_steps``), ported line by line.

``ip`` (:func:`trajectory_block`): each step as::

    Step {step}
    Tool: {tool}
    Input: {the input as printed, first 600 characters}
    Observation: {the observation; past 1,500 characters its first 1,500,
                  then "... [truncated N chars]"}

with no Thought line, the steps joined by a blank line.

``ap`` (:func:`build_prompt`): the reasoning trace (stripped), when not
empty, follows the steps as ``<agent_reasoning_trace>`` (its first 3,000
characters); the template's ``{task}`` (the question's first 4,000
characters), ``{answer}`` and ``{trajectory}`` are filled in one pass.
"""

from pathlib import Path
from typing import List

from ...shared.prompts import fill, read_prompt
from ...shared.tool_steps import ToolStep, ToolSteps, head, js_repr, js_string, observation_text

PROMPTS_DIR = Path(__file__).parent / "prompts"
#: The bundle's ``Zf`` and ``Qf`` (the "v5" Stage-1 prompt), verbatim.
SYSTEM_PROMPT = read_prompt(PROMPTS_DIR / "system.txt")
USER_TEMPLATE = read_prompt(PROMPTS_DIR / "user.txt")

#: The bundle's limits, in characters (``ep``, ``tp``, ``np``, ``rp``).
MAX_OBSERVATION_CHARS = 1500
MAX_INPUT_CHARS = 600
MAX_TASK_CHARS = 4000
MAX_REASONING_CHARS = 3000


def _step_text(step: ToolStep) -> str:
    """One step of ``ip``."""
    observation = observation_text(step.observation)
    size = len(observation)
    if size > MAX_OBSERVATION_CHARS:
        observation = head(observation, MAX_OBSERVATION_CHARS) + f"... [truncated {size - MAX_OBSERVATION_CHARS} chars]"
    return (f"Step {js_string(step.step)}\nTool: {js_string(step.tool)}\n"
            f"Input: {head(js_repr(step.input), MAX_INPUT_CHARS)}\nObservation: {observation}")


def trajectory_block(steps: List[ToolStep]) -> str:
    """``ip``: the steps as the builder reads them."""
    return "\n\n".join(_step_text(s) for s in steps)


def build_prompt(question: str, given: ToolSteps) -> str:
    """``ap``: the builder's user message."""
    trajectory = trajectory_block(given.steps)
    trace = given.reasoning_trace.strip()
    if trace:
        trajectory = f"{trajectory}\n\n<agent_reasoning_trace>\n{head(trace, MAX_REASONING_CHARS)}\n</agent_reasoning_trace>"
    values = {"task": head(question, MAX_TASK_CHARS), "answer": given.answer, "trajectory": trajectory}
    return fill(USER_TEMPLATE, values)
