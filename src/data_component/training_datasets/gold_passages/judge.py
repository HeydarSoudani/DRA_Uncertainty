"""The gold passages of a question: an LLM judge (``gold_passages.model``,
TRQA's judge gpt-4o-mini at temperature 0) reads one (fact, passage) pair
per call (``facts.py``: a fact is an entity, a property, a statement and a
value) and labels it.

The prompts follow TRQA's property check (mahta-r/total-recall-qa,
``prompt_combined.py``): ``prompts/judge_fact_passage_system.txt`` with
the slots of one variant filled from the ``### <slot>`` sections of its
file, and ``prompts/judge_fact_passage_user.txt`` (the fact as
``fact_block`` writes it, the passage's title and text).

A fact whose value the dataset states gets the check variant
(``judge_fact_passage_check.txt``):

    YES-SAME       the passage states the fact's value for the entity
    YES-DIFFERENT  it states another value
    NO-RELATED     it states no value, its topic fits the fact
    NO-UNRELATED   it states no value, its topic does not fit

A fact whose value is unknown (its statement has a blank, ``facts.BLANK``)
gets the fill variant (``judge_fact_passage_fill.txt``): the judge writes
the value the passage states, ``YES-[value]`` (label ``VALUE``, the value
kept), else NO-RELATED or NO-UNRELATED.

A pair is relevant (``relevant``) for YES-SAME or VALUE: the passage states
the fact.  Every other label (``NO_LABEL`` and ``MISSING`` included) is
not relevant.

Memory: ``gold_passages.jsonl`` gets one row per judged pair (``{"fact":
fact_key, "doc_id", "label", "model", "prompt"}``, plus ``"value"`` for a
``VALUE`` label), appended as the judge answers; a pair is judged once,
whatever question its fact belongs to.  A reply without a label is saved
with ``label`` null and the reply: the judge answers at temperature 0, so
after ``MAX_REPLY_FAILURES`` such replies (one per run) the pair's label
is final, ``NO_LABEL``.  A failed call (an API error) is not saved (asked
again next run).  A pair whose passage is not in the corpus gets
``MISSING`` without a call (not saved: a later run with the passage judges
it).  A judge or prompts other than those of the memory are refused
(``check_judge``).  The memory is read once per run (``_memory_rows``).
"""

import hashlib
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

from utils.io import drop_partial_line, iter_jsonl

from ..config import DatasetPaths, GoldPassagesConfig
from ..corpus.texts import passage_texts
from ...llm import MAX_REPLY_FAILURES, REQUEST_TIMEOUT, require_api_key
from ..pipeline.progress import CallBar
from .facts import BLANK

log = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
# The slots of the system prompt, each a ``### <slot>`` section of a
# variant's file.
_SLOTS = ("task_yes", "step_2_yes", "answers", "examples")


def _read(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def _sections(name: str) -> Dict[str, str]:
    """The ``### <slot>`` sections of a variant's file."""
    parts = re.split(r"^### (\w+)[ \t]*$", _read(name), flags=re.MULTILINE)
    sections = {parts[k]: parts[k + 1].strip() for k in range(1, len(parts), 2)}
    if parts[0].strip() or sorted(sections) != sorted(_SLOTS):
        raise RuntimeError(f"{_PROMPTS_DIR / name}: the sections must be exactly {list(_SLOTS)}, "
                           f"got {list(sections)}")
    return sections


def _system(name: str) -> str:
    text = _read("judge_fact_passage_system.txt").format(**_sections(name))
    if re.search(r"\{(%s)\}" % "|".join(_SLOTS), text):
        raise RuntimeError(f"{name}: a slot is left in the system prompt")
    return text


CHECK_SYSTEM = _system("judge_fact_passage_check.txt")
FILL_SYSTEM = _system("judge_fact_passage_fill.txt")
JUDGE_USER = _read("judge_fact_passage_user.txt")

CHECK_LABELS = ("YES-SAME", "YES-DIFFERENT", "NO-RELATED", "NO-UNRELATED")
# The check label of a passage that states another value.
DIFFERENT = "YES-DIFFERENT"
# The labels of the fill variant: VALUE is a reply "YES-[value]".
VALUE = "VALUE"
RELEVANT_LABELS = ("YES-SAME", VALUE)
# The final label of a pair whose replies held no label MAX_REPLY_FAILURES
# times (not relevant).
NO_LABEL = "NO-LABEL"
# The label of a pair whose passage is not in the corpus (not relevant, not
# saved in the memory).
MISSING = "MISSING"
# A label in a reply, the longer ones first ("NO-UNRELATED" holds "RELATED").
_LABEL_RE = re.compile(r"\b(YES-SAME|YES-DIFFERENT|NO-UNRELATED|NO-RELATED)\b")
_NO_RE = re.compile(r"\b(NO-UNRELATED|NO-RELATED)\b")
# A fill reply with a value, its brackets optional.
_YES_VALUE_RE = re.compile(r"^YES\s*-\s*(.*)$", re.IGNORECASE | re.DOTALL)
# The words of the check labels: a fill reply "YES-SAME" holds no value.
_LABEL_WORDS = ("SAME", "DIFFERENT", "RELATED", "UNRELATED")


def judge_prompt_hash() -> str:
    text = "\n".join((CHECK_SYSTEM, FILL_SYSTEM, JUDGE_USER))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def relevant(label: Optional[str]) -> bool:
    """Whether a pair's label says the passage states the fact."""
    return label in RELEVANT_LABELS


def fact_key(fact: dict) -> str:
    """A fact as the judge reads it: two questions' equal facts share their
    judgments."""
    text = json.dumps([fact["entity"], fact["property"], fact["value"], fact["statement"]], ensure_ascii=False)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def fact_block(fact: dict) -> str:
    """The fact lines of the judge's input, as in the prompts' examples (the
    value is in the statement: its last part in brackets, or the blank)."""
    lines = [f"ENTITY: [{fact['entity']}]"]
    if fact["property"]:
        lines.append(f"PROPERTY: [{fact['property']}]")
    lines += ["STATEMENT:", fact["statement"]]
    return "\n".join(lines)


def _reply_line(reply: str) -> str:
    """The first non-empty line of a reply, without an "Answer:" prefix,
    quotes and a final period."""
    lines = [line.strip() for line in (reply or "").splitlines() if line.strip()]
    if not lines:
        return ""
    text = re.sub(r"^answer\s*:\s*", "", lines[0], flags=re.IGNORECASE)
    return text.strip().strip("\"'`").rstrip(".").strip()


def parse_label(reply: str) -> Optional[str]:
    """The label of a check reply: the reply itself, else the first label
    in it; None without one."""
    text = (reply or "").strip().strip("\"'`.").upper()
    if text in CHECK_LABELS:
        return text
    m = _LABEL_RE.search(text)
    return m.group(1) if m else None


def parse_fill(reply: str) -> Tuple[Optional[str], Optional[str]]:
    """``(label, value)`` of a fill reply: ``(VALUE, value)`` for
    ``YES-[value]`` (the first bracketed part; without brackets, the rest
    of the line), ``("NO-RELATED" | "NO-UNRELATED", None)``; ``(None,
    None)`` for anything else (also an empty value, the blank, or a check
    label's word such as "YES-SAME")."""
    text = _reply_line(reply)
    m = _YES_VALUE_RE.match(text)
    if m:
        value = m.group(1).strip()
        if value.startswith("["):
            end = value.find("]")
            value = value[1:end if end >= 0 else None].strip()
        if not value or value == BLANK or value.upper() in _LABEL_WORDS:
            return None, None
        return VALUE, value
    m = _NO_RE.search(text.upper())
    return (m.group(1), None) if m else (None, None)


class Judge:
    """The LLM that labels (fact, passage) pairs."""

    def __init__(self, model: str, max_tokens: int, llm: Any = None) -> None:
        """*llm*: a client with ``complete(messages, **kwargs) -> str`` for
        *model* (None: an API client)."""
        if llm is None:
            from reasoner_component import create_generator
            llm = create_generator(model, backend="api")
        self._llm = llm
        self._max_tokens = max_tokens

    @property
    def token_meter(self):
        """The client's token usage (None when it keeps none)."""
        return getattr(self._llm, "token_meter", None)

    def label(self, fact: dict, passage: Dict[str, str]) -> Tuple[Optional[str], Optional[str], str]:
        """``(label, value, reply)``: the label None when the reply holds
        none, the value the filled one (``VALUE``), else None."""
        fill = fact["value"] is None
        system = FILL_SYSTEM if fill else CHECK_SYSTEM
        user = JUDGE_USER.format(fact=fact_block(fact), title=passage["title"], text=passage["text"])
        reply = self._llm.complete([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   max_tokens=self._max_tokens, temperature=0.0, timeout=REQUEST_TIMEOUT)
        if fill:
            label, value = parse_fill(reply)
        else:
            label, value = parse_label(reply), None
        return label, value, reply or ""


# The rows of a memory file as last read: (path, size, mtime) -> rows.
_MEMORY_CACHE: Dict[Tuple[str, int, int], List[dict]] = {}


def _memory_rows(paths: DatasetPaths) -> List[dict]:
    """The rows of the memory, read once while the file is unchanged
    (``check_judge`` and ``judge_pairs`` share them)."""
    if not paths.judgments.exists():
        return []
    drop_partial_line(paths.judgments)
    st = paths.judgments.stat()
    key = (str(paths.judgments.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _MEMORY_CACHE:
        _MEMORY_CACHE.clear()
        _MEMORY_CACHE[key] = list(iter_jsonl(paths.judgments))
    return _MEMORY_CACHE[key]


def _read_memory(paths: DatasetPaths) -> Tuple[Dict[Tuple[str, str], str], Counter, Dict[Tuple[str, str], str]]:
    """The final label of each judged pair (``NO_LABEL`` after
    ``MAX_REPLY_FAILURES`` replies without one), the replies without a
    label of the others and the extracted value of each pair labelled
    ``VALUE``."""
    labels: Dict[Tuple[str, str], str] = {}
    failures: Counter = Counter()
    values: Dict[Tuple[str, str], str] = {}
    for r in _memory_rows(paths):
        key = (r["fact"], r["doc_id"])
        if r["label"] is not None:
            labels[key] = r["label"]
            if r["label"] == VALUE and r.get("value") is not None:
                values[key] = r["value"]
        else:
            failures[key] += 1
    for key, n in failures.items():
        if key not in labels and n >= MAX_REPLY_FAILURES:
            labels[key] = NO_LABEL
    return labels, failures, values


def check_judge(gc: GoldPassagesConfig, paths: DatasetPaths) -> None:
    """Refuse another judge or other prompts than the judgments in the
    memory (one dataset, one judge)."""
    used = {(r["model"], r["prompt"]) for r in _memory_rows(paths)}
    other = sorted(used - {(gc.model, judge_prompt_hash())})
    if other:
        raise SystemExit(f"{paths.judgments} holds judgments of other judges or prompts ((model, prompt hash): "
                         f"{other}; this run: {(gc.model, judge_prompt_hash())}). Pass that --judge-model and "
                         f"restore the prompts, or remove {paths.judgments} to judge every pair again")


def require_judge_key(gc: GoldPassagesConfig, what: str) -> None:
    require_api_key(gc.model, what, "--judge-model")


def judge_pairs(gc: GoldPassagesConfig, paths: DatasetPaths, pairs: List[Tuple[dict, str]],
                judge: Optional[Judge] = None, texts=passage_texts,
                values: Optional[Dict[Tuple[str, str], str]] = None) -> Dict[Tuple[str, str], Optional[str]]:
    """The label of every (fact, doc id) pair of *pairs*, by
    ``(fact_key, doc_id)``: the memory's, the judge's for the others (added
    to the memory); ``MISSING`` for a pair whose passage is not in the
    corpus; None for a pair not labelled yet (a failed call, a reply
    without a label before the last allowed one: asked again next run).
    *judge*: None, a
    ``Judge`` for ``gold_passages.model``; *texts*: doc ids -> passages;
    *values*: a dict that gets the extracted value of each pair of *pairs*
    labelled ``VALUE``."""
    memory, failures, memory_values = _read_memory(paths)
    wanted: Dict[Tuple[str, str], dict] = {}
    for fact, doc_id in pairs:
        wanted.setdefault((fact_key(fact), doc_id), fact)
    out: Dict[Tuple[str, str], Optional[str]] = {k: memory[k] for k in wanted if k in memory}
    if values is not None:
        values.update({k: memory_values[k] for k in wanted if k in memory_values})
    todo = [k for k in wanted if k not in memory]
    print(f"[judge] {len(wanted)} (fact, passage) pairs: {len(out)} judged before, "
          f"{len(todo)} to judge with {gc.model}")
    if not todo:
        return out
    require_judge_key(gc, f"{len(todo)} (fact, passage) pairs")
    passages = texts({doc_id for _, doc_id in todo})
    missing = sorted({doc_id for _, doc_id in todo if doc_id not in passages})
    if missing:
        print(f"[judge] {len(missing)} passages not in the corpus (e.g. {missing[:3]}): their pairs are "
              f"{MISSING} (not relevant)")
    judge = judge or Judge(gc.model, gc.max_tokens)

    def one(key: Tuple[str, str]) -> Tuple[Tuple[str, str], Optional[str], Optional[str], Optional[str]]:
        try:
            return (key, *judge.label(wanted[key], passages[key[1]]))
        except Exception as e:  # noqa: BLE001 - asked again next run
            log.warning("judge of %s on %s failed: %s", wanted[key]["statement"][:60], key[1], e)
            return key, None, None, None

    asked = [k for k in todo if k[1] in passages]
    out.update({k: MISSING for k in todo if k[1] not in passages})
    paths.judgments.parent.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=max(1, gc.workers))
    prompt = judge_prompt_hash()
    try:
        with open(paths.judgments, "a", encoding="utf-8") as fh, \
                CallBar(len(asked), "[judge]", getattr(judge, "token_meter", None)) as bar:
            futures = [pool.submit(one, k) for k in asked]
            for future in as_completed(futures):
                key, label, value, reply = future.result()
                if reply is None:
                    out[key] = None
                    bar.update("failed")
                    continue
                row = {"fact": key[0], "doc_id": key[1], "label": label, "model": gc.model, "prompt": prompt}
                if value is not None:
                    row["value"] = value
                    if values is not None:
                        values[key] = value
                if label is None:
                    row["reply"] = reply[:200]
                    label = NO_LABEL if failures[key] + 1 >= MAX_REPLY_FAILURES else None
                out[key] = label
                bar.update("relevant" if relevant(label) else "no-label" if label in (None, NO_LABEL)
                           else "not relevant")
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    failed = sum(out[k] is None for k in todo)
    if failed:
        print(f"[judge] {failed} pairs without a label (retried next run)")
    return out


def label_counts(labels: Iterable[Optional[str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for label in labels:
        counts[label or "none"] = counts.get(label or "none", 0) + 1
    return dict(sorted(counts.items()))
