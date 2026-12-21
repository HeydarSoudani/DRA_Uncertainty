"""Online (streaming) trajectory logging.

The trajectory of a query used to reach disk only *after* the agent returned,
which meant an interrupted run — Ctrl-C, an OOM kill, a hung API call — left no
trace at all for the query that was in flight.  :class:`TrajectoryLogger` writes
each step the moment it is recorded, to two files that live side by side:

    trajectory/{qid}.jsonl   machine-readable, one line per step; never the
                             ``{"record": "meta", ...}`` line
    trajectory/{qid}.md      human-readable, one block per step, flushed after
                             every write

Both are opened in truncate mode, so re-running a query after a crash replaces
its partial log rather than appending to it.

The JSONL of a finished query is rewritten by
:func:`utils.run_files.save_trajectory`, the last file
:func:`utils.run_files.save_query_outputs` writes, with the meta line at
the end.  The meta line is the query's completion marker
(:func:`utils.run_files.scan_queries`): a streamed file without it is
an unfinished query.

The step-shaping helpers below are shared with
:func:`utils.run_files.save_trajectory`.  Keeping one implementation is
what stops the online and end-of-run files from drifting apart.
"""

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from utils.documents import doc_text, doc_title, passage_title

logger = logging.getLogger(__name__)

# Result keys carried in the trajectory meta line: they are persisted nowhere
# else (every agent's token usage and citation numbering), so
# dropping them there loses them for good.  The evaluation reads the run back
# from its files, so a key an evaluator reads must be here or in its own file.
AGENT_META_KEYS: Tuple[str, ...] = (
    "token_usage", "citation_to_doc_id",
    # The OpenRouter hosts of the query's calls ({host: calls}; API runs).
    "served_by",
    # The query's replies whose text was a broken tool call, sampled again
    # (ChatToolAgent; written when any).
    "malformed_replies",
)

_BACKTICK_RUN = re.compile(r"`+")


# ---------------------------------------------------------------------------
# Step shaping (shared with utils.run_files.trajectory)
# ---------------------------------------------------------------------------

def infer_action_type(step: Dict[str, Any]) -> str:
    """Return a normalised action type string for any agent step format."""
    # ReAct family — explicit action_type
    if "action_type" in step:
        return str(step["action_type"]).lower()

    # AgentCPM — explicit action field
    if "action" in step:
        return str(step["action"]).lower()

    # Infer from keys (SearchR1, ReSearch, StepSearch, SelfAsk…)
    if step.get("search_query") or step.get("query"):
        return "search"
    if "prediction" in step:
        return "predict"
    if "conclusion" in step:
        return "finish"
    if "follow_up" in step:
        return "followup"

    return "unknown"


def seen_doc_ids(step: Dict[str, Any]) -> List[str]:
    """Return the *seen* (top-k, injected-into-prompt) doc ids for a step.

    Every agent stores these under ``component_doc_ids``; already-cleaned
    trajectories loaded from disk expose them under ``seen_docs``.  The full
    surfaced ranking (``docs``/``all_docs``) is deliberately *not* written to
    the trajectory — it lives only in ``retrieval/surfaced/{qid}.trec``.
    """
    ids = step.get("component_doc_ids") or step.get("seen_docs")
    return [did for did in (ids or []) if did]


def iter_label(step: Dict[str, Any], fallback_iter: int) -> str:
    """Build the per-line iteration label, e.g. ``"1"`` or ``"1.2"``.

    A single-query iteration is labelled by its iteration number alone; an
    iteration with multiple subqueries becomes ``{iteration}.{subquery}``
    (1-based subquery index), so the three searches of iteration 1 read
    ``1.1``, ``1.2``, ``1.3``.  Steps without an ``iteration`` field (terminal
    answer / force-answer steps) fall back to *fallback_iter*.
    """
    it = step.get("iteration")
    if it is None:
        return str(fallback_iter)
    sub = step.get("sub_iter")
    if sub is None:
        return str(it)
    return f"{it}.{int(sub) + 1}"


def step_to_line(step: Dict[str, Any], label: str) -> Dict[str, Any]:
    """Reduce one trajectory step to a compact JSONL line.

    Search steps carry ``search_query`` + ``seen_docs`` (+ ``think`` only when
    present, i.e. on the first subquery of an iteration; + ``belief_state``,
    the belief block shown after the search, for the uncertainty-aware agent).  Terminal steps carry
    ``action_type`` (``answer`` for a step with only a ``prediction``) +
    ``generation``.  The full surfaced doc list is dropped.

    ``action_type`` is emitted on the first subquery of an iteration only
    (``sub_iter`` is ``None`` or ``0``), mirroring how ``think`` appears only on
    the first subquery — the later subqueries (``1.2``, ``1.3``, …) share the
    same action and are left unannotated.

    Every line of a search iteration carries its ``search_step``
    (``BasicAgent._record_iteration``), the key the uq stage groups an
    iteration's lines by.
    """
    search_query = step.get("search_query")
    if search_query:
        line: Dict[str, Any] = {"iter": label}
        atype = step.get("action_type") or step.get("action")
        if atype and step.get("sub_iter") in (None, 0):
            line["action_type"] = atype
        if step.get("think"):
            line["think"] = step["think"]
        line["search_query"] = search_query
        seen = seen_doc_ids(step)
        if seen:
            line["seen_docs"] = seen
        if step.get("tokens") is not None:
            line["tokens"] = step["tokens"]
        if step.get("search_step") is not None:
            line["search_step"] = step["search_step"]
        if step.get("belief_state"):
            # The belief block the agent was shown after this search
            # (the uncertainty-aware agent, ``agents.belief_dra``).
            line["belief_state"] = step["belief_state"]
        return line

    # Terminal / non-search step (answer, context_limit, max_iter_force, …).
    # An answer step without an action (BasicAgent, selfask, searcho1: only
    # ``prediction``) is written as ``answer``: the line keeps no
    # ``prediction``, so without it a finished query reads as unterminated.
    line = {"iter": label}
    atype = step.get("action_type") or step.get("action")
    if not atype and "prediction" in step:
        atype = "answer"
    if atype:
        line["action_type"] = atype
    if step.get("think"):
        line["think"] = step["think"]
    if step.get("generation"):
        line["generation"] = step["generation"]
    if step.get("tokens") is not None:
        line["tokens"] = step["tokens"]
    if step.get("search_step") is not None:
        # A search step without ``search_query`` (ReAct keeps it in
        # ``query``): its query and seen docs, for the uq stage.
        if step.get("query"):
            line["query"] = step["query"]
        seen = seen_doc_ids(step)
        if seen:
            line["seen_docs"] = seen
        line["search_step"] = step["search_step"]
    return line


def build_meta_line(query_id: str, question: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Build the ``{"record": "meta", ...}`` JSONL line of a finished query.

    Carries what the trajectory steps themselves don't: the step/search/iteration
    counts and the agent-specific payloads in
    :data:`AGENT_META_KEYS` that are persisted nowhere else.  The
    final generation is in ``generation/{qid}.md`` only; ``agent_generation``
    (set by ``pipeline.workers.run_query``) is the generation as the agent
    returned it, before the pipeline appends a References section and
    renumbers its docid citations (``with_references_section``): the answer
    the uq stage reads.  Written last, it marks the query as finished.
    """
    meta: Dict[str, Any] = {
        "record": "meta",
        "qid": query_id,
        "question": question,
        "num_steps": result.get("num_steps", 0),
        "num_searches": result.get("num_searches", 0),
        "num_iterations": result.get("num_iterations"),
        "agent_generation": result.get("agent_generation"),
    }
    for optional_key in AGENT_META_KEYS:
        if result.get(optional_key):
            meta[optional_key] = result[optional_key]
    return meta


def dump_line(obj: Dict[str, Any]) -> str:
    """Serialise one JSONL record (compact, never fails on odd value types)."""
    return json.dumps(obj, separators=(",", ":"), default=str)


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

# Keys the step renderer gives a dedicated section to; everything else that is
# scalar falls through to the "Details" bullet list, so a step type added later
# still shows up in the log without touching this module.
_RENDERED_KEYS = frozenset({
    "think", "search_query", "query", "generation", "prediction", "conclusion",
    "observation", "docs", "all_docs", "component_doc_ids", "seen_docs",
    "action_type", "action", "phase", "iteration", "sub_iter", "tokens",
    "search_step",
})


#: Characters of document text shown per doc line.  Enough to recognise the
#: passage; the full text lives in ``retrieval/surfaced/{qid}.trec``.
DOC_SNIPPET_CHARS = 100


def _fence(text: str, lang: str = "") -> str:
    """Wrap *text* in a fenced code block long enough to survive its content."""
    text = str(text).strip()
    longest = max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{lang}\n{text}\n{ticks}"


def _doc_title(doc: Dict[str, Any]) -> str:
    """The document's metadata title, else the title the belief model reads
    from its text (``passage_title``), else "Untitled"."""
    title = doc_title(doc, "")
    if title:
        return title
    return passage_title(doc_text(doc, max_tokens=None)) or "Untitled"


def _snippet(doc: Dict[str, Any], limit: int) -> str:
    """One-line preview of a document's text, collapsed and truncated."""
    text = doc_text(doc, max_tokens=None)
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return text


def _fmt_elapsed(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}m {seconds % 60}s"


def render_step_md(
    step: Dict[str, Any],
    *,
    step_no: int,
    label: str,
    doc_snippet_chars: int = DOC_SNIPPET_CHARS,
) -> str:
    """Render one trajectory step as a markdown block.

    Think text and search queries are written in full — this file is where you
    go when a run misbehaved, and a truncated thought is exactly the part you
    would have wanted.  Documents get ``doc_id``, title and a short snippet;
    their full text lives in ``retrieval/surfaced/{qid}.trec``.  The title is
    the document's metadata title, else the one the belief model reads from
    its text (``passage_title``: front matter, else first line).
    """
    action = infer_action_type(step)
    phase = step.get("phase")
    heading = f"## Step {step_no} · iter {label} · {action}"
    if phase and str(phase) != action:
        heading += f" · {phase}"
    parts: List[str] = [heading]

    think = step.get("think")
    if think:
        parts.append(f"**Think**\n\n{str(think).strip()}")

    query = step.get("search_query") or step.get("query")
    if query:
        parts.append(f"**Query**\n\n{_fence(query)}")

    # Documents: list the seen (prompt-visible) ids with titles, and say how
    # many were surfaced behind them.
    docs = step.get("docs") or step.get("all_docs") or []
    if isinstance(docs, list) and docs and isinstance(docs[0], dict):
        by_id = {(d.get("doc_id") or d.get("id") or ""): d for d in docs}
        seen = seen_doc_ids(step)
        if not seen:
            seen = [d.get("doc_id") or d.get("id") or "?" for d in docs[:10]]
        lines = []
        for rank, did in enumerate(seen, 1):
            doc = by_id.get(did) or {}
            # Two trailing spaces = a hard break, so the snippet stays inside
            # the list item instead of merging into the title's paragraph.
            lines.append(f"{rank}. `{did}` — {_doc_title(doc)}  ")
            snippet = _snippet(doc, doc_snippet_chars)
            lines.append(f"   {snippet}" if snippet else "   *(no text)*")
        parts.append(
            f"**Docs** ({len(seen)} seen / {len(docs)} surfaced)\n\n"
            + "\n".join(lines)
        )
    elif seen_doc_ids(step):
        seen = seen_doc_ids(step)
        lines = [f"{rank}. `{did}`" for rank, did in enumerate(seen, 1)]
        parts.append(f"**Docs** ({len(seen)} seen)\n\n" + "\n".join(lines))

    observation = step.get("observation")
    if observation:
        parts.append(f"**Observation**\n\n{str(observation).strip()}")

    for key, heading_text in (("prediction", "Prediction"),
                              ("conclusion", "Conclusion"),
                              ("generation", "Generation")):
        value = step.get(key)
        if value:
            parts.append(f"**{heading_text}**\n\n{str(value).strip()}")

    details = [
        f"- {key}: {value}"
        for key, value in step.items()
        if key not in _RENDERED_KEYS and not isinstance(value, (dict, list))
    ]
    if details:
        parts.append("**Details**\n\n" + "\n".join(details))

    tokens = step.get("tokens")
    if tokens:
        parts.append(f"*tokens: {tokens}*")

    return "\n\n".join(parts) + "\n\n"


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

class TrajectoryLogger:
    """Stream one query's trajectory to ``{qid}.jsonl`` and ``{qid}.md``.

    Both files are truncated on :meth:`start`, so a query re-run after an
    interrupted attempt replaces its own partial log.  Every write is flushed,
    which is the whole point: whatever the agent had done before it was killed
    is on disk and readable.

    Typical use, from ``run_single``::

        logger = TrajectoryLogger(traj_dir, qid, question, agent_name="OSS")
        logger.start()
        try:
            ...                      # agent calls log_step()
            logger.finalize(result)
        finally:
            logger.close()

    A logger whose files cannot be opened degrades to a no-op rather than
    taking the run down with it — losing the log is not worth losing the run.
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        query_id: str,
        question: str,
        *,
        agent_name: str = "",
        model: str = "",
        answer: Optional[str] = None,
        doc_snippet_chars: int = DOC_SNIPPET_CHARS,
    ) -> None:
        self.output_dir = Path(str(output_dir))
        self.query_id = query_id
        self.question = question
        self.agent_name = agent_name
        self.model = model
        self.answer = answer
        self.doc_snippet_chars = doc_snippet_chars

        self._jsonl = None
        self._md = None
        self._last_iter = 0
        self._step_no = 0
        self._t0 = time.time()
        self._finalized = False
        self._disabled = False

    # -- lifecycle -----------------------------------------------------------

    @property
    def md_path(self) -> Path:
        return self.output_dir / f"{self.query_id}.md"

    @property
    def jsonl_path(self) -> Path:
        return self.output_dir / f"{self.query_id}.jsonl"

    def start(self) -> "TrajectoryLogger":
        """Open both files (truncating) and write the markdown header."""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._jsonl = open(self.jsonl_path, "w", encoding="utf-8")
            self._md = open(self.md_path, "w", encoding="utf-8")
        except Exception as exc:
            logger.warning(f"Trajectory logging disabled for {self.query_id}: {exc}")
            self._disable()
            return self

        started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        header = [f"# {self.query_id}", "", "**Question**", "", str(self.question).strip(), ""]
        if self.answer:
            header += ["**Gold answer**", "", str(self.answer).strip(), ""]
        meta_bits = [b for b in (self.agent_name, self.model, f"started {started}") if b]
        header += [" · ".join(meta_bits), "", "---", "", ""]
        self._write_md("\n".join(header))
        return self

    def close(self, error: Optional[BaseException] = None) -> None:
        """Close both files, stamping the markdown when the run never finished."""
        if self._disabled:
            return
        if not self._finalized:
            reason = f"Error: {error}" if error is not None else "No result was produced."
            self._write_md(
                "---\n\n"
                f"## ⚠ Incomplete\n\n"
                f"Ended after {self._step_no} step(s) in {_fmt_elapsed(time.time() - self._t0)} "
                f"without a result. {reason}\n"
            )
        for handle in (self._jsonl, self._md):
            try:
                if handle is not None:
                    handle.close()
            except Exception:
                pass
        self._jsonl = self._md = None

    def __enter__(self) -> "TrajectoryLogger":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close(error=exc)
        return False

    # -- writing -------------------------------------------------------------

    def log_step(self, step: Dict[str, Any]) -> None:
        """Record one trajectory step to both files and flush.

        Called the moment the step dict is complete — i.e. wherever the agent
        appends to its ``reasoning_path`` — so a hang inside a long pass still
        leaves every step that preceded it on disk.
        """
        if self._disabled or self._md is None:
            return
        it = step.get("iteration")
        if it is not None:
            self._last_iter = int(it)
        else:
            self._last_iter += 1
        label = iter_label(step, self._last_iter)
        self._step_no += 1

        self._write_jsonl(step_to_line(step, label))
        self._write_md(render_step_md(
            step, step_no=self._step_no, label=label,
            doc_snippet_chars=self.doc_snippet_chars,
        ))

    def finalize(self, result: Dict[str, Any]) -> None:
        """Append the markdown footer.

        The JSONL gets no meta line here: ``save_trajectory`` writes it once
        every other file of the query is saved, so it marks a finished query.
        """
        if self._disabled or self._md is None:
            return

        counts = [
            f"**Steps** {result.get('num_steps', 0)}",
            f"**Searches** {result.get('num_searches', 0)}",
        ]
        if result.get("num_iterations") is not None:
            counts.append(f"**Iterations** {result['num_iterations']}")
        counts.append(f"**Elapsed** {_fmt_elapsed(time.time() - self._t0)}")

        footer = ["---", "", "## Result", "", " · ".join(counts), ""]

        usage = result.get("token_usage") or {}
        if usage:
            footer += [
                "**Tokens** "
                f"in {usage.get('input_tokens', 0):,} · "
                f"out {usage.get('output_tokens', 0):,} · "
                f"total {usage.get('total_tokens', 0):,} · "
                f"calls {usage.get('num_calls', 0)}",
                "",
            ]

        generation = result.get("generation") or ""
        if generation:
            footer += ["**Generation**", "", str(generation).strip(), ""]

        self._write_md("\n".join(footer))
        self._finalized = True

    # -- internals -----------------------------------------------------------

    def _write_jsonl(self, obj: Dict[str, Any]) -> None:
        if self._jsonl is None:
            return
        try:
            self._jsonl.write(dump_line(obj) + "\n")
            self._jsonl.flush()
        except Exception as exc:
            logger.warning(f"Trajectory JSONL write failed for {self.query_id}: {exc}")
            self._disable()

    def _write_md(self, text: str) -> None:
        if self._md is None:
            return
        try:
            self._md.write(text)
            self._md.flush()
        except Exception as exc:
            logger.warning(f"Trajectory MD write failed for {self.query_id}: {exc}")
            self._disable()

    def _disable(self) -> None:
        """Stop logging for this query; the run itself carries on regardless."""
        self._disabled = True
        for handle in (self._jsonl, self._md):
            try:
                if handle is not None:
                    handle.close()
            except Exception:
                pass
        self._jsonl = self._md = None
