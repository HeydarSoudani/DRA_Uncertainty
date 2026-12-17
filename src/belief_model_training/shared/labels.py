"""The word of a final-score reply as a distribution over the WEP scale.

A final-score reply is ``{"reason": "...", "wep": "<word>"}``.  For the
reward and the label loss of stage rl the word is not the sampled one but
the student's distribution over the words of the scale
(``reward.label_scale``), read after the reply's own text up to the word:

    shared   the call's prompt and the reply's tokens before the word (the
             sampled reason, kept as it is: its tokens are the call's
             trained tokens, ``reply_tokens`` of them)
    endings  per word, the tokens that write it after ``shared``

The log-probability of an ending is the sum over its tokens; the
distribution is their softmax over the words (``rl.trainer``).  No word of
the scale starts another, so the endings are disjoint events and nothing
after the word is needed.  The shared tokens are the reply's own (no
retokenization): the largest token prefix whose text stops at or before the
word; the text between it and the word, if a token straddles that point,
starts every ending.

A reply that does not parse, was cut off, or whose JSON does not write
``"wep": "`` has no rows (``label_rows`` None): its chain's reward is 0.
"""

import re
from dataclasses import dataclass
from typing import List, Optional

from .chain import CallRecord
from .reward import label_scale, score_probability

#: The key and opening quote of the word in a final-score reply.
_WEP_VALUE = re.compile(r'"wep"\s*:\s*"')


@dataclass
class LabelRows:
    """The rows that give one final-score reply's distribution over the words."""
    prompt_ids: List[int]          # the call's prompt and the reply's tokens before the word
    endings: List[List[int]]       # per word of ``label_scale``, its tokens after ``prompt_ids``
    reply_tokens: int              # the reply's tokens in ``prompt_ids`` (the call's trained tokens)
    y: float

    def __len__(self) -> int:
        return len(self.prompt_ids) + max(len(e) for e in self.endings)


def label_rows(tokenizer, call: CallRecord, y: bool) -> Optional[LabelRows]:
    """The rows of *call* (a sampled final-score call), None when it has none
    (see the module docstring).  *tokenizer*: the student's text tokenizer."""
    if not call.response_ids or score_probability(call.reply, call.finish_reason) is None:
        return None
    text = tokenizer.decode(call.response_ids, skip_special_tokens=True)
    matches = list(_WEP_VALUE.finditer(text))
    if not matches:
        return None
    before = text[:matches[-1].end()]
    n = len(call.response_ids)
    while n > 0 and not before.startswith(tokenizer.decode(call.response_ids[:n], skip_special_tokens=True)):
        n -= 1
    gap = before[len(tokenizer.decode(call.response_ids[:n], skip_special_tokens=True)):]
    words, _ = label_scale()
    endings = [tokenizer(gap + word, add_special_tokens=False)["input_ids"] for word in words]
    if any(not e for e in endings):
        return None
    return LabelRows(call.prompt_ids + call.response_ids[:n], endings, n, float(y))
