"""Prompts of the uncertainty-aware agent (``agents.belief_dra``).

``system.txt``          the task and the two actions (every run)
``belief_section.txt``  what the belief block is (a run with a belief model
                        only; ``{scale}``: the words of the belief model's
                        scale, least certain first).  It introduces the
                        block and gives no advice on how to use it.
"""

from pathlib import Path
from typing import Optional, Sequence

_DIR = Path(__file__).parent
SYSTEM = (_DIR / "system.txt").read_text().rstrip("\n")
BELIEF_SECTION = (_DIR / "belief_section.txt").read_text().rstrip("\n")

#: The answer format of a forced final answer.
ANSWER_FORMAT = "Provide your answer in the following format:\n<answer>your answer</answer>"

#: The text shown after a turn without an action.
INVALID_ACTION = ("Your turn had no action. Write one search query between <search> and </search>, "
                  "or the final answer between <answer> and </answer>.")


def system_prompt(scale: Optional[Sequence[str]] = None) -> str:
    """The system prompt; with the belief section when the run has a belief
    model (*scale*: the words of its scale)."""
    if scale is None:
        return SYSTEM
    return SYSTEM + "\n" + BELIEF_SECTION.format(scale=", ".join(scale))
