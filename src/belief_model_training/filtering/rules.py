"""The rules of stage filter: which SFT samples and RL episodes are trained on.

The SFT samples keep only the teacher's good calls, judged with the belief
model's component metrics (``evaluation.uq.belief_model``), so the student
learns the teacher's good behavior only.  The same rules hold on the train
(sft split) and the val sets, balance included (rule 6), so the
validation loss measures the mix that is trained on.  Every sample carries
a ``bucket``: the situation it shows (rules 2, 4).

1. **Clean call.**  A call is a sample when its reply passed the format
   gate (``reward.step_passes``, ``reward.score_probability``) and, for an
   update call, has no issue of ``UNCLEAN_REPLY`` (an issue code fixed,
   or would have to fix, in the reply: ``core/issues.py``).  An unclean
   reply is no sample, but the belief carried on is the one the code fixed,
   so it does not cut the chain (rule 3).  A reply that came from a parse
   retry was answered to the retry prompt, so it is no sample
   (``retried``), and does not cut either.
2. **Good update** (the labels of the evidence uptake,
   ``evaluation.uq.belief_model.step_labels``, against the gold documents
   of the qrels at the run's ``min_relevance_score``): a search
   iteration's update call is good, with its bucket, when

   * on an evidence step (a new gold document): s_t rises
     (``evidence_rise``), or s_{t-1} is already the top and s_t stays
     there (``evidence_at_top``);
   * on a no-evidence step (new documents, none gold): s_t does not rise
     (``noevidence_flat``, ``noevidence_fall``);
   * on a step without a new document: s_t stays as it was
     (``nonewdoc_flat``).

   The final update (on the answer turn's reasoning, no document) has no
   such check: rule 1 only (``final_update``).
3. **Cut at the first behavior failure.**  The update calls are walked in
   order; the first one whose reply failed the format gate (the belief
   missed that step) or failed rule 2 is no sample, nor is any update call
   after it (``after_cut``), so every update sample's prompt holds a belief
   made by good updates (unclean ones fixed by the code), from the gold
   beliefs on.
4. **Good score.**  ``supported``: the final belief cites a gold document
   (last belief recall > 0, ``evaluation.uq.belief_model.score``).  The
   final score call is a sample when its WEP band (``BANDS``) fits:

   * S1: a correct, supported answer is not low;
   * S2: a wrong answer is not high;
   * S3: a correct answer the belief does not support is not high.

   Mid (possible) fits every case.  The score call is judged by S1 to S3
   alone, whether or not the chain was cut (rule 3 is for the update
   calls): it reads b_T and the answer, and the student meets imperfect
   beliefs at inference too; requiring an uncut chain left almost no
   score on a wrong answer (those chains are nearly always cut).  Bucket
   ``score_{correct|wrong}_{high|mid|low}``.
5. **Neutral 50/50** (``cap_neutral``).  The neutral update samples
   (``NEUTRAL``) are cut at random to the number of the other update
   samples (``final_update`` left out of both sides: it is kept whole),
   half from each neutral bucket (one short of its half: the other fills
   the rest), drawn one query at a time so no long trajectory fills a
   bucket.
6. **Balance**, pooled over every dataset: the score samples' larger y
   side is cut at random to the size of the smaller one (``balance_y``;
   one side empty: none kept, a warning), and rule 5.

Init samples: one per query (``samples.init_samples``): the init prompt
(the question only) and the query's gold beliefs as the reply.

The RL train set (the rl split): an episode with more search iterations
with a document than ``filter.rl_max_chain_steps`` is left out, then the
larger y side, pooled over every dataset, is cut at random to the size of
the smaller one (one side empty: none kept, a warning).  The episodes left
without gold beliefs are then left out and the y balance is made again on
the rest (the larger side cut to the smaller one; no refill).  The RL val
set is not balanced.  No teacher rule selects an RL episode; the teacher's labels
of the episode (rules 1 to 4) are kept on its row.

Random picks use ``shared.seed``.
"""

import random
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, TypeVar

T = TypeVar("T")

#: The bands of the teacher's final WEP (probabilities of
#: ``core.types.STATUS_PROBABILITY``): below, at and above even odds.
LOW, MID, HIGH = "low", "mid", "high"
BANDS = {
    LOW: ("almost no chance", "unknown", "unlikely"),   # 0.10 to 0.30
    MID: ("possible",),                                  # 0.50
    HIGH: ("probable", "almost certain", "certain"),     # 0.70 to 0.97
}

#: The buckets of the update samples (rule 2).
EVIDENCE_RISE, EVIDENCE_AT_TOP = "evidence_rise", "evidence_at_top"
NOEVIDENCE_FLAT, NOEVIDENCE_FALL = "noevidence_flat", "noevidence_fall"
NONEWDOC_FLAT, FINAL_UPDATE = "nonewdoc_flat", "final_update"
#: The neutral buckets (rule 5): nothing to take up, nothing changes.
NEUTRAL = (NOEVIDENCE_FLAT, NONEWDOC_FLAT)
#: The bucket of the init samples.
INIT_BUCKET = "init"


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
    if label.kind == EVIDENCE and not (label.change == ROSE or (label.at_top and label.change == FLAT)):
        return "evidence_no_rise"
    if label.kind == NO_EVIDENCE and label.change == ROSE:
        return "false_uptake"
    if label.kind == NO_NEW_DOC and label.change != FLAT:
        return "no_new_doc_change"
    return None


def update_bucket(label: Any) -> str:
    """The bucket of a good update call (rule 2), from its step's label."""
    from evaluation.uq.belief_model.update import EVIDENCE, FELL, FINAL, NO_EVIDENCE, ROSE

    if label.kind == FINAL:
        return FINAL_UPDATE
    if label.kind == EVIDENCE:
        return EVIDENCE_RISE if label.change == ROSE else EVIDENCE_AT_TOP
    if label.kind == NO_EVIDENCE:
        return NOEVIDENCE_FALL if label.change == FELL else NOEVIDENCE_FLAT
    return NONEWDOC_FLAT


def score_drop_reason(wep: Optional[str], y: bool, supported: Optional[bool]) -> Optional[str]:
    """Why a final score fails rule 4's band check (None: good);
    *supported*: the final belief cites a gold document (None: unknown)."""
    band = band_of(wep)
    if band is None:
        return "no_band"
    if band == HIGH and not y:
        return "high_wrong"                     # S2
    if y and supported is None and band != MID:
        return "no_support_known"
    if band == LOW and y and supported:
        return "low_correct"                    # S1
    if band == HIGH and y and not supported:
        return "high_unsupported"               # S3
    return None


def score_bucket(wep: Optional[str], y: bool) -> str:
    """The bucket of a score sample (rule 4)."""
    return f"score_{'correct' if y else 'wrong'}_{band_of(wep)}"


def shuffled(items: Sequence[T], seed: str) -> List[T]:
    """*items* in a random order (the same for the same *seed*)."""
    return random.Random(seed).sample(list(items), len(items))


def _pick(items: Sequence[T], n: int, seed: str) -> List[T]:
    """*n* of *items* at random (all when *n* >= their number)."""
    return shuffled(items, seed)[:n]


def balance_y(items: List[T], y_of, seed: str) -> List[T]:
    """The larger y side of *items* cut at random to the smaller's size
    (rule 6 and the RL rule)."""
    correct = [e for e in items if y_of(e)]
    wrong = [e for e in items if not y_of(e)]
    n = min(len(correct), len(wrong))
    return _pick(correct, n, f"{seed}/1") + _pick(wrong, n, f"{seed}/0")


def spread_pick(items: Sequence[T], n: int, group_of: Callable[[T], Hashable], seed: str) -> List[T]:
    """*n* of *items* at random, one group (query) at a time: the groups in
    a random order, each giving its next item in turn, so no group gives
    a second before every group gave one."""
    if n >= len(items):
        return list(items)
    groups: Dict[Hashable, List[T]] = {}
    for item in shuffled(items, f"{seed}/items"):
        groups.setdefault(group_of(item), []).append(item)
    order = shuffled(sorted(groups, key=str), f"{seed}/groups")
    out: List[T] = []
    depth = 0
    while len(out) < n:
        for g in order:
            if depth < len(groups[g]):
                out.append(groups[g][depth])
                if len(out) == n:
                    break
        depth += 1
    return out


def cap_neutral(samples: List[Dict[str, Any]], seed: str) -> List[Dict[str, Any]]:
    """Rule 5 on *samples* (one set, every task): the neutral update
    samples cut to the number of the other update samples (``final_update``
    out of both sides), half per neutral bucket (a short bucket's rest to
    the other), one query at a time; the rest kept as they are."""
    neutral = {b: [s for s in samples if s.get("bucket") == b] for b in NEUTRAL}
    others = [s for s in samples if s.get("bucket") not in NEUTRAL]
    target = sum(1 for s in others if s.get("task") == "update" and s.get("bucket") != FINAL_UPDATE)
    a, b = NEUTRAL
    n = {b: min(len(neutral[b]), target // 2)}
    n[a] = min(len(neutral[a]), target - n[b])     # b short of its half: a takes the rest
    n[b] = min(len(neutral[b]), target - n[a])     # a short of its half: b takes the rest

    def query(s: Dict[str, Any]) -> str:
        return f"{s['dataset']}/{s['agent_model']}/{s['qid']}"

    kept = [s for bucket in NEUTRAL for s in spread_pick(neutral[bucket], n[bucket], query, f"{seed}/{bucket}")]
    return others + kept


def episode_drop_reason(episode, max_chain_steps: Optional[int]) -> Optional[str]:
    """Why the RL *episode* is left out before the y balance (None: kept)."""
    if max_chain_steps is not None and episode.doc_steps > max_chain_steps:
        return "longer_than_max_chain_steps"
    return None
