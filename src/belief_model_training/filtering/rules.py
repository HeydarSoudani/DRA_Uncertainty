"""The rules of stage filter: which SFT samples and RL episodes are trained on.

The SFT train set (the sft split):

1. **Clean call.**  A call is a sample when its reply passed the format
   gate (``reward.step_passes``, ``reward.score_probability``) and, for an
   update call, has no issue of ``UNCLEAN_REPLY`` (an issue code fixed,
   or would have to fix, in the reply: ``core/issues.py``).
2. **Cell.**  Each episode falls into one cell of its dataset: y (the
   agent's answer correct or not) x the band of the teacher's final WEP
   (``BANDS``).  An episode whose teacher final score failed has no band
   and gives no sample.
3. **Balance (calibrated grid).**  Per dataset (both agents pooled),
   each band takes episodes with the share of correct answers of
   ``BAND_CORRECT_SHARE``, so a band is right as often as its WEP says and
   the shares average to 0.5.  A band of N episodes asks for share x N
   correct ones, rounded half up, the rest wrong; from N = 2 on, each side
   asks for at least 1.  With a cap M (``filter.band_cap``), N = M.
   Without a cap, N is as large as the scarcer cell allows at the band's
   share, and a band with one empty cell takes the other cell whole.
   Either way a cell with fewer episodes than it is asked for takes all it
   has (``short`` in the grid, a warning in the stats; no other cell
   shrinks).  The episodes are picked in a random order (``shared.seed``);
   one that gives no sample (its replay differs from the teacher's file)
   is replaced by the next one of its cell.  An episode taken gives all
   its clean samples.

The RL train set (the rl split; no teacher, so no band): an episode with
more search iterations with a document than ``filter.rl_max_chain_steps``
is left out, then per dataset the larger y side is cut at random to the
size of the smaller one (a dataset with one side empty is left out, with a
warning).

The val sets (SFT and RL) are not balanced: only the clean-call rule
applies to the SFT val samples.
"""

import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")

#: The bands of the teacher's final WEP (probabilities of
#: ``core.types.STATUS_PROBABILITY``): below, at and above even odds.
LOW, MID, HIGH = "low", "mid", "high"
BANDS = {
    LOW: ("almost no chance", "unknown", "unlikely"),   # 0.10 to 0.30
    MID: ("possible",),                                  # 0.50
    HIGH: ("probable", "almost certain", "certain"),     # 0.70 to 0.97
}
#: The share of correct answers each band takes.
BAND_CORRECT_SHARE = {LOW: 0.2, MID: 0.5, HIGH: 0.8}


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


def shuffled(items: Sequence[T], seed: str) -> List[T]:
    """*items* in a random order (the same for the same *seed*)."""
    return random.Random(seed).sample(list(items), len(items))


def _pick(items: Sequence[T], n: int, seed: str) -> List[T]:
    """*n* of *items* at random (all when *n* >= their number)."""
    return shuffled(items, seed)[:n]


def split_band(share: float, size: int) -> Tuple[int, int]:
    """(correct, wrong) of a band of *size* episodes: share x size correct,
    rounded half up, the rest wrong; from size 2 on, each side at least 1."""
    n_correct = math.floor(share * size + 0.5)
    if size >= 2:
        n_correct = min(max(n_correct, 1), size - 1)
    return n_correct, size - n_correct


def band_targets(share: float, correct: int, wrong: int, cap: Optional[int]) -> Tuple[int, int]:
    """(correct, wrong) episodes one band wants (rule 3): with *cap*,
    ``split_band(share, cap)``; without, the largest band the cells of
    *correct* and *wrong* episodes fill at *share*, or the non-empty cell
    whole when the other is empty."""
    if cap is not None:
        return split_band(share, cap)
    if not correct or not wrong:
        return correct, wrong
    return split_band(share, int(min(correct / share, wrong / (1 - share))))


def calibrated_grid(cells: Dict[Tuple[str, bool], List[T]], cap: Optional[int], seed: str,
                    take: Callable[[List[T], int], List[Any]] = lambda items, n: items[:n]
                    ) -> Tuple[List[Any], Dict[str, Any]]:
    """Rule 3 on one dataset's *cells* (``{(band, y): [episode]}``): the
    episodes taken and the grid (per band and y side: available, wanted,
    taken, and ``short`` when it took fewer than wanted).  *take* gets a
    cell's episodes in their random order and the number wanted, and
    returns the ones taken (default: the first ones; stage filter replays
    them and takes the next one for each that gives no sample)."""
    taken: List[Any] = []
    grid: Dict[str, Any] = {}
    for band, share in BAND_CORRECT_SHARE.items():
        correct, wrong = cells.get((band, True), []), cells.get((band, False), [])
        want = dict(zip((True, False), band_targets(share, len(correct), len(wrong), cap)))
        grid[band] = {}
        for y, items in ((True, correct), (False, wrong)):
            got = take(shuffled(items, f"{seed}/{band}/{int(y)}"), want[y]) if want[y] else []
            taken += got
            grid[band]["y1" if y else "y0"] = {"available": len(items), "wanted": want[y], "taken": len(got),
                                               **({"short": True} if len(got) < want[y] else {})}
    return taken, grid


def grid_warnings(dataset: str, grid: Dict[str, Any]) -> List[str]:
    """What one dataset's grid (``calibrated_grid``) misses: each band
    with no episode, each band with one side empty, each short cell."""
    out = []
    for band, sides in grid.items():
        if not isinstance(sides, dict) or "y1" not in sides:
            continue
        if not sides["y1"]["taken"] and not sides["y0"]["taken"]:
            out.append(f"{dataset}: band {band} has no episode")
            continue
        for side, cell in sides.items():
            if not cell["available"]:
                out.append(f"{dataset}: band {band} has no {side} episode")
            elif cell.get("short"):
                out.append(f"{dataset}: band {band} {side} took {cell['taken']} of {cell['wanted']}")
    return out


def balance_y(episodes: List[T], y_of, seed: str) -> List[T]:
    """The RL rule: the larger y side cut at random to the smaller's size."""
    correct = [e for e in episodes if y_of(e)]
    wrong = [e for e in episodes if not y_of(e)]
    n = min(len(correct), len(wrong))
    return _pick(correct, n, f"{seed}/1") + _pick(wrong, n, f"{seed}/0")


def episode_drop_reason(episode, max_chain_steps: Optional[int]) -> Optional[str]:
    """Why the RL *episode* is left out before the y balance (None: kept)."""
    if max_chain_steps is not None and episode.doc_steps > max_chain_steps:
        return "longer_than_max_chain_steps"
    return None
