"""The facts of a question: what its gold passages must state.  The judge
(``judge.py``) pairs each fact with the passages of its gold pages and
labels each pair; a passage that states a fact is gold.

A fact holds only what the dataset states: no LLM names an entity or
writes a value of its own (frames' LLM copies one from the question or
the answer, checked in code).  Its value is known when the dataset states it (the judge
checks it, TRQA's prompt), else None (the judge extracts it).

Fact::

    {"id": "F1",
     "entity": str,             whose property the fact states (a name, or
                                a description of an entity without one)
     "property": str | None,    the property (None: the statement says it)
     "value": str | None,       its value; None: unknown (the statement has
                                a blank, ``BLANK``)
     "statement": str,          the fact as the judge reads it
     "pages": [page key, ...],  the gold pages that should state it (empty:
                                every gold page of the question)
     "refs": [...],             the source ids it is about (InfoSeek: the
                                claim's node ids; WebShaper: the triple's
                                variables, ``?`` the answer; FRAMES: none)
     "value_of": str | None}    WebShaper: the variable whose value an
                                unknown value is (else None)

Each dataset makes its own facts (``datasets/{dataset}/facts.py``):
infoseek_hard from the claims of its research tree, with no LLM; frames and
webshaper with one LLM call per question, the dataset's prompts and reply
parser (``FactSpec``), asked once more with the problems named
(``RETRY_NOTE``) when the reply is invalid.  frames: the
LLM writes the properties each gold page gives, one or more per page, each
with its value when the question or the answer states it (else unknown).
webshaper: the facts are its formalization's triples, written by code; the
LLM only maps each fact to the gold pages likely to state it (from the
pages' titles; a web page without a fetched title by its site and the
words of its address, ``url_words``).

The fact LLM (``facts.model``, ``--fact-model``) is a uq model name
(``utils.models.UQ_MODEL_ROUTES``) on ``facts.backend`` (``--fact-backend``):
vllm, a server on the job's GPUs started for the facts to write only and
stopped before the judge (``llm.local_server``), or api (OpenRouter, the
hosts of its precision pin); the same requests on both (``JsonWriter``).

Memory (frames, webshaper, openresearcher): ``facts.jsonl`` gets one row per question whose
facts are final (``{"id", "structure", "facts", "ok", "errors", "model",
"route", "prompt"}``; ``route``: ``fact_route``), appended as the LLM finishes them.  A run reuses them for a
question whose user prompt is unchanged (``structure``: its hash, so the
question, the answer, the pages with their titles and, for webshaper, the
facts written by code); ``ok`` false
is final (the question is dropped), an API error is not saved (asked
again next run).  A reply that is not a JSON object is saved as
``{"id", "structure", "failed": true, "error", "model", "route", "prompt"}``; after
``MAX_REPLY_FAILURES`` of them (one per run) the facts fail for good.  An
LLM (``facts.model``) or prompts other than those of the memory are
refused (``check_fact_writer``); its backend may differ (the same weights
and requests: the belief bank's rule, one key per base model).
"""

import contextlib
import hashlib
import json
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

from utils.io import drop_partial_line, iter_jsonl

from ..config import FACT_WORKERS_PER_COPY, DatasetPaths, FactsConfig
from ...llm import MAX_REPLY_FAILURES, JsonWriter, ReplyError, local_server, require_api_key
from ..pipeline.checks import norm_spaces
from ..pipeline.progress import CallBar

log = logging.getLogger(__name__)

# Where the value goes in the statement of a fact without a value.
BLANK = "___"

# Added to the end of the user prompt when the first reply is invalid.
RETRY_NOTE = "\n\nYour earlier reply was invalid: {problems}. Write the whole reply again."

# A reply parser: (record, pages, reply object) -> (facts, problems); the
# facts are valid only when the problems are empty.
Parse = Callable[[dict, List[dict], Dict[str, Any]], Tuple[List[dict], List[str]]]


@dataclass(frozen=True)
class FactSpec:
    """The fact LLM of a dataset: its name (``source``, in the memory's
    ``structure``), its prompts, its reply parser and the fields of its
    user prompt besides the question, the answer and the pages."""
    source: str
    system: str
    user: str
    parse: Parse
    fields: Callable[[dict], Dict[str, str]] = lambda record: {}

    def prompt_hash(self) -> str:
        text = "\n".join((self.system, self.user, RETRY_NOTE))
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def read_prompts(folder: Path) -> Tuple[str, str]:
    """``(system, user)``: ``facts_system.txt`` and ``facts_user.txt`` of
    *folder* (a dataset's ``prompts/``)."""
    return tuple((folder / f"facts_{part}.txt").read_text(encoding="utf-8").strip() for part in ("system", "user"))


def fact(k: int, entity: str, prop: Optional[str], value: Optional[str], statement: str,
         pages: List[str], refs: List[str], value_of: Optional[str] = None) -> dict:
    return {"id": f"F{k}", "entity": entity, "property": prop, "value": value, "statement": statement,
            "pages": pages, "refs": refs, "value_of": value_of}


def stated_value(value: Any, record: dict) -> Optional[str]:
    """*value* (a fact LLM's reply) when the question or the answer of
    *record* states it as whole words (case and spaces aside), else None:
    the LLM copies a value, it never writes one of its own."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or norm_spaces(value) in ("null", "none", BLANK):
        return None
    source = norm_spaces(f"{record['question']} {record['answer']}")
    return value if re.search(rf"(?<!\w){re.escape(norm_spaces(value))}(?!\w)", source) else None


def property_statement(entity: str, prop: str, value: Optional[str]) -> str:
    """TRQA's statement of a property's value: "the [p] of [e] is [v]"."""
    return f"the [{prop}] of [{entity}] is [{value if value is not None else BLANK}]"


# A path word that is an id: letters mixed with digits, or a number of five
# or more digits (a year stays).
_ID_WORD = re.compile(r"(?=.*\d)(?=.*[^\W\d_])\w+|\d{5,}")
# The path segments of a site's layout, not of the page ("wp-content",
# "uploads", "stable").
_LAYOUT_SEGMENTS = {"wp content", "uploads", "content", "files", "sites", "default", "static", "assets", "media",
                    "html", "htm", "pdf", "pdfs", "doc", "docs", "download", "downloads", "stable", "title", "itm",
                    "index", "publication", "publications", "article", "articles", "pages", "page", "wiki"}


def url_words(url: str) -> str:
    """A web page's address as words: its site (without ``www.``) and the
    words of each path segment ("rijksmuseum.nl, art and history, hague
    school"); no scheme, query, fragment or file extension, no id words
    (``_ID_WORD``), no segment of two characters or fewer ("en", "dp"), of
    numbers only ("2013") or of the site's layout (``_LAYOUT_SEGMENTS``)."""
    parts = urlsplit(url.strip())
    site = parts.netloc.lower().split("@")[-1].split(":")[0]
    site = site[4:] if site.startswith("www.") else site
    out = [site] if site else []
    for segment in unquote(parts.path).split("/"):
        segment = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", segment.strip())
        words = [w for w in re.split(r"[-_+.:,\s]+", segment) if w and not _ID_WORD.fullmatch(w)]
        text = " ".join(words)
        if len(text) > 2 and not text.replace(" ", "").isdigit() and text.lower() not in _LAYOUT_SEGMENTS:
            out.append(text)
    return ", ".join(out) or url


def _pages_block(pages: List[dict]) -> str:
    """The numbered gold pages of a prompt by their title (a web page
    without a fetched title: ``url_words``)."""
    return "\n".join(f"{k}. " + (f"Wikipedia: {p['title']}" if p["kind"] == "wiki"
                                  else f"Web: {p['title']}" if p.get("title")
                                  else f"Web (no title): {url_words(p['url'])}")
                     for k, p in enumerate(pages, 1))


def user_prompt(spec: FactSpec, record: dict, pages: List[dict]) -> str:
    """The user prompt of a question with its available gold pages *pages*
    (``{"key", "kind", "title", "url"}``, a wiki page without ``url``)."""
    return spec.user.format(question=record["question"], answer=record["answer"], pages=_pages_block(pages),
                            **spec.fields(record))


def write_facts(spec: FactSpec, record: dict, pages: List[dict], writer: JsonWriter) -> dict:
    """The facts of a question with its available gold pages *pages*:
    ``{"facts", "ok", "errors"}``; ``ok`` false after a second invalid
    reply."""
    prompt = user_prompt(spec, record, pages)
    errors: List[str] = []
    retry = ""
    for _ in range(2):
        data = writer.ask(spec.system, prompt + retry)
        facts, problems = spec.parse(record, pages, data)
        if not problems and not facts:
            problems = ["no fact"]
        if not problems:
            return {"facts": facts, "ok": True, "errors": []}
        errors.append(f"writer: {'; '.join(problems)}")
        retry = RETRY_NOTE.format(problems="; ".join(problems))
    return {"facts": [], "ok": False, "errors": errors}


def _structure(spec: FactSpec, record: dict, pages: List[dict]) -> str:
    """The hash of what the facts are made from: the dataset and the user
    prompt (the question, the answer, the pages with their titles and the
    dataset's fields, e.g. webshaper's facts written by code)."""
    structure = [spec.source, user_prompt(spec, record, pages)]
    return hashlib.sha1(json.dumps(structure, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _memory_rows(paths: DatasetPaths) -> List[dict]:
    if not paths.facts.exists():
        return []
    drop_partial_line(paths.facts)
    return list(iter_jsonl(paths.facts))


def _read_memory(paths: DatasetPaths) -> Tuple[Dict[str, dict], Counter]:
    """The final rows by question id (the last row wins) and the failed
    replies per (question id, structure)."""
    final: Dict[str, dict] = {}
    failures: Counter = Counter()
    for r in _memory_rows(paths):
        if r.get("failed"):
            failures[(str(r["id"]), r["structure"])] += 1
        else:
            final[str(r["id"])] = r
    return final, failures


def _given_up() -> dict:
    return {"facts": [], "ok": False, "errors": [f"writer: {MAX_REPLY_FAILURES} replies were not a JSON object"]}


def fact_llm(gc: FactsConfig) -> str:
    """The full id of the fact LLM (``facts.model`` on ``facts.backend``,
    ``utils.models.resolve_uq_model``); stops on a model without that
    route or a trained belief model (its checkpoint may change under one
    name, and the memory is keyed by the name)."""
    from utils.models import TRAINED_BELIEF_RUNS, resolve_uq_model
    if gc.model in TRAINED_BELIEF_RUNS:
        raise SystemExit(f"--fact-model {gc.model}: a trained belief model, not a fact writer (pass a base uq model)")
    try:
        return resolve_uq_model(gc.model, gc.backend)
    except ValueError as e:
        raise SystemExit(f"--fact-model {gc.model} --fact-backend {gc.backend}: {e}")


def fact_route(gc: FactsConfig) -> Dict[str, Any]:
    """Where the fact LLM runs, recorded with each fact row (counted in
    ``stats.json``, :func:`fact_llm_stats`): its backend, full id and
    OpenRouter host pin (None on the local server)."""
    from uncertainty_quantification.shared.uq_llm import precision_pin
    llm = fact_llm(gc)
    return {"backend": gc.backend, "llm": llm, "provider": precision_pin(llm)}


def fact_llm_stats(gc: FactsConfig, paths: DatasetPaths) -> Dict[str, Any]:
    """The ``fact_llm`` entry of ``stats.json``: the model and the final
    facts of the memory per route (``route.llm``; the backend may change
    between runs, ``unrecorded`` for a row without one)."""
    final, _ = _read_memory(paths)
    routes = Counter((r.get("route") or {}).get("llm", "unrecorded") for r in final.values())
    return {"model": gc.model, "routes": dict(routes.most_common())}


def check_fact_writer(gc: FactsConfig, paths: DatasetPaths, spec: FactSpec) -> None:
    """Refuse another writer or other prompts than the facts in the memory."""
    used = {(r["model"], r["prompt"]) for r in _memory_rows(paths)}
    current = (gc.model, spec.prompt_hash())
    other = sorted(used - {current})
    if other:
        raise SystemExit(f"{paths.facts} holds facts of other writers or prompts ((model, prompt hash): {other}; "
                         f"this run: {current}). Pass that --fact-model and restore the "
                         f"prompts, or remove {paths.facts} to write every fact again (the judgments, "
                         f"{paths.judgments}, are kept per fact text and passage)")


def fill_facts(gc: FactsConfig, paths: DatasetPaths, spec: FactSpec,
               todo: List[Tuple[dict, List[dict]]], writer: Any = None) -> Dict[str, Optional[dict]]:
    """The facts of each question of *todo* (record, available gold pages):
    question id -> ``{"facts", "ok", "errors"}``, those of the
    memory for an unchanged input, the writer's for the others (added to the
    memory once final); None for a writer error (asked again next run).
    *writer*: a ``JsonWriter`` (None: one for ``facts.model`` on
    ``facts.backend``, :func:`fact_llm`; on vllm its server runs for these
    calls only, ``FACT_WORKERS_PER_COPY`` calls at once per copy)."""
    memory, failures = _read_memory(paths)
    out: Dict[str, Optional[dict]] = {}
    ask = []
    for record, pages in todo:
        old = memory.get(record["id"])
        structure = _structure(spec, record, pages)
        if old is not None and old["structure"] == structure:
            out[record["id"]] = old
        elif failures[(str(record["id"]), structure)] >= MAX_REPLY_FAILURES:
            out[record["id"]] = _given_up()
        else:
            ask.append((record, pages))
    print(f"[facts] {len(todo)} questions: {len(todo) - len(ask)} with final facts, "
          f"{len(ask)} to write")
    if not ask:
        return out
    route = fact_route(gc)
    with contextlib.ExitStack() as stack:
        workers = gc.workers
        if writer is None:
            what = f"the facts of {len(ask)} questions"
            require_api_key(route["llm"], what, "--fact-backend")
            copies = stack.enter_context(local_server(route["llm"], what, "--fact-backend"))
            if copies:
                workers = FACT_WORKERS_PER_COPY * copies
            writer = JsonWriter(route["llm"], gc.max_tokens)
        _write_all(gc, paths, spec, ask, writer, route, workers, failures, out)
    return out


def _write_all(gc: FactsConfig, paths: DatasetPaths, spec: FactSpec, ask: List[Tuple[dict, List[dict]]],
               writer: Any, route: Dict[str, Any], workers: int, failures: Counter,
               out: Dict[str, Optional[dict]]) -> None:
    """Write the facts of the questions of *ask* with *writer* (*workers*
    calls at once), each final one appended to the memory with *route*, into
    *out*."""
    print(f"[facts] {len(ask)} questions with {gc.model} on {route['backend']} ({route['llm']}), "
          f"{workers} calls at once")

    def one(record: dict, pages: List[dict]) -> Tuple[dict, List[dict], Optional[dict], Optional[str]]:
        """The question, its pages, its facts (None: failed) and the
        error of a reply that is not a JSON object (else None)."""
        try:
            return record, pages, write_facts(spec, record, pages, writer), None
        except Exception as e:  # noqa: BLE001 - asked again next run
            log.warning("facts of %s failed: %s", record["id"], e)
            return record, pages, None, str(e)[:300] if isinstance(e, ReplyError) else None

    paths.facts.parent.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        with open(paths.facts, "a", encoding="utf-8") as fh, \
                CallBar(len(ask), "[facts]", getattr(writer, "token_meter", None), unit="question") as bar:
            futures = [pool.submit(one, record, pages) for record, pages in ask]
            for future in as_completed(futures):
                record, pages, result, reply_error = future.result()
                bar.update("failed" if result is None else "ok" if result["ok"] else "invalid")
                out[record["id"]] = result
                structure = _structure(spec, record, pages)
                if reply_error is not None:
                    fh.write(json.dumps({"id": record["id"], "structure": structure, "failed": True,
                                         "error": reply_error, "model": gc.model, "route": route,
                                         "prompt": spec.prompt_hash()},
                                        ensure_ascii=False) + "\n")
                    fh.flush()
                    if failures[(str(record["id"]), structure)] + 1 >= MAX_REPLY_FAILURES:
                        out[record["id"]] = _given_up()
                elif result is not None:
                    row = {"id": record["id"], "structure": structure, **result,
                           "model": gc.model, "route": route, "prompt": spec.prompt_hash()}
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    out[record["id"]] = row
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
