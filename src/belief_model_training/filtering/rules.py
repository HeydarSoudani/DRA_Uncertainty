"""The rules of stage filter: which SFT samples and RL episodes are trained on.

The SFT samples keep only the teacher's good calls, judged with the belief
model's component metrics (``evaluation.uq.belief_model``), so the student
learns the teacher's good behavior only.  The same rules hold on the train
(sft split) and the val sets; only the train set's score samples are
balanced by y (rule 5).

1. **Clean call.**  A call is a sample when its reply passed the format
   gate (``reward.step_passes``, ``reward.score_probability``) and, for an
   update call, has no issue of ``UNCLEAN_REPLY`` (an issue code fixed,
   or would have to fix, in the reply: ``core/issues.py``).  A reply that
   came from a parse retry was answered to the retry prompt, so it is no
   sample (``retried``), but its belief is kept (no cut).
2. **Good update** (the labels of the evidence uptake,
   ``evaluation.uq.belief_model.step_labels``, against the gold documents
   of the qrels at the run's ``min_relevance_score``): a search
   iteration's update call is good when

   * on an evidence step (a new gold document): s_t rises, or s_{t-1} is
     already the top;
   * on a no-evidence step (new documents, none gold): s_t does not rise;
   * on a step without a new document: s_t stays as it was.

   The final update (on the answer turn's reasoning, no document) has no
   such check: rule 1 only.
3. **Cut at the first bad update.**  The update calls are walked in order;
   the first one that fails rule 1 (format gate or unclean) or rule 2 is
   no sample, nor is any update call after it (``after_cut``), so every
   update sample's prompt holds a belief made by good updates only,
   from the gold beliefs on.
4. **Good score (rule A).**  The final score call is a sample when the
   band of its WEP (``BANDS``) agrees with y: high with a correct answer,
   low with a wrong one; mid (possible) with either.  It also needs the
   whole chain good (no cut, final update clean: ``chain_cut``), so its
   b_T is a good belief.
5. **Balance (train set, score samples).**  Per dataset (both agents
   pooled), the larger y side of the score samples is cut at random to
   the size of the smaller one (``shared.seed``); a dataset with one side
   empty keeps none (a warning).  The update samples of an episode do not
   depend on it.

Init samples: one per query (``samples.init_samples``): the init prompt
(the question only) and the query's gold beliefs as the reply.

The RL train set (the rl split; no teacher, so no band): an episode with
more search iterations with a document than ``filter.rl_max_chain_steps``
is left out, then per dataset the larger y side is cut at random to the
size of the smaller one (a dataset with one side empty is left out, with a
warning).  The RL val set is not balanced.
"""

import random
from typing import Any, Dict, List, Optional, Sequence, TypeVar

T = TypeVar("T")

#: The bands of the teacher's final WEP (probabilities of
#: ``core.types.STATUS_PROBABILITY``): below, at and above even odds.
LOW, MID, HIGH = "low", "mid", "high"
BANDS = {
    LOW: ("almost no chance", "unknown", "unlikely"),   # 0.10 to 0.30
    MID: ("possible",),                                  # 0.50
    HIGH: ("probable", "almost certain", "certain"),     # 0.70 to 0.97
}


def _check_bands() -> None:
    from uncertainty_quantification.methods.belief_model import STATUS_PROBABILITY

    words = [w for ws in BANDS.values() for w in ws]
    assert sorted(words) == sorted(STATUS_PROBABILITY), "BANDS must cover the WEP scale, each word once"
    for band, ws in BANDS.items():
        p = [STATUS_PROBABILITY[w] for w in ws]
        assert all(x < 0.5 for x in p) if band == LOW else all(x == 0.5 for x in p) if band == MID \
            else all(x > 0.5 for x in p), f"band {band}: {ws}"


_check_bands()


def unclean_issues(record: Dict[str, Any]) -> List[str]:
    """The issue codes of ``UNCLEAN_REPLY`` in an update call's step *record*."""
    from uncertainty_quantification.methods.belief_model import UNCLEAN_REPLY

    if not record.get("called"):
        return []
    return sorted({i.get("code") for i in record.get("issues") or [] if i.get("code") in UNCLEAN_REPLY})


def band_of(wep: Optional[str]) -> Optional[str]:
    """The band of a final WEP (None: no WEP, or no word of the scale)."""
    for band, words in BANDS.items():
        if wep in words:
            return band
    return None


def update_drop_reason(label: Any) -> Optional[str]:
    """Why an update call fails rule 2 (None: good), from its step's
    label (``evaluation.uq.belief_model.StepLabel``)."""
    from evaluation.uq.belief_model.update import EVIDENCE, FINAL, FLAT, NO_EVIDENCE, NO_NEW_DOC, ROSE

    if label.kind == FINAL:
        return None
    if label.change is None:
        return "no_certainty"
    if label.kind == EVIDENCE and label.change != ROSE and not label.at_top:
        return "evidence_no_rise"
    if label.kind == NO_EVIDENCE and label.change == ROSE:
        return "false_uptake"
    if label.kind == NO_NEW_DOC and label.change != FLAT:
        return "no_new_doc_change"
    return None


def score_drop_reason(wep: Optional[str], y: bool) -> Optional[str]:
    """Why a final score fails rule 4's band check (None: good)."""
    band = band_of(wep)
    if band is None:
        return "no_band"
    if band == HIGH and not y:
        return "high_wrong"
    if band == LOW and y:
        return "low_correct"
    return None


def shuffled(items: Sequence[T], seed: str) -> List[T]:
    """*items* in a random order (the same for the same *seed*)."""
    return random.Random(seed).sample(list(items), len(items))


def _pick(items: Sequence[T], n: int, seed: str) -> List[T]:
    """*n* of *items* at random (all when *n* >= their number)."""
    return shuffled(items, seed)[:n]


def balance_y(items: List[T], y_of, seed: str) -> List[T]:
    """The larger y side of *items* cut at random to the smaller's size
    (rule 5 and the RL rule)."""
    correct = [e for e in items if y_of(e)]
    wrong = [e for e in items if not y_of(e)]
    n = min(len(correct), len(wrong))
    return _pick(correct, n, f"{seed}/1") + _pick(wrong, n, f"{seed}/0")


def episode_drop_reason(episode, max_chain_steps: Optional[int]) -> Optional[str]:
    """Why the RL *episode* is left out before the y balance (None: kept)."""
    if max_chain_steps is not None and episode.doc_steps > max_chain_steps:
        return "longer_than_max_chain_steps"
    return None
