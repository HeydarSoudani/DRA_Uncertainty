"""CPM-Report: writing as reasoning (AgentCPM-Report).

A port of the original's pipeline: OpenBMB/AgentCPM ``AgentCPM-Report``
(``examples/AgentCPM-Report.yaml``, ``servers/custom/src/custom.py``,
``prompts/``) on UltraRAG's ``agentcpm-report-demo`` branch, whose prompt
server (``servers/prompt/src/prompt.py``) renders the templates and whose
generation server sends each prompt as one user message, without a system
prompt.

A state machine of four actions, one LLM call each:

- ``search``: the searcher picks up to five keywords; each is searched, and
  the passages of the keywords are merged (``bibkey:textidN`` before each);
- ``analyst-init_plan``: the top-level outline, from the first search;
- ``write``: the content of the next section (``\\cite{textidN}``), from the
  last search;
- ``analyst-extend_plan``: subsections for one section, or ``nop``.

A reply that fails the original's checks (``hard_mode``) leaves the state as
it is, so the action is tried again; a failed extension counts as one.  The
run ends at ``nop``, after ``max_extend_steps`` extensions, or at the step
cap.  The report: the survey in Markdown, ``\\cite{textidN}`` turned into
``[N]`` (the original's ``surveycpm_format_output``).

Ours, not the original's: a search shows ``seen_top_k`` passages of the corpus
(the original: 20 before the outline, 10 after), each cut to the run's
``max_passage_tokens``; the step cap is the run's ``max_iteration`` (the
original: 140); a References section (``[N] doc_id``) follows the report, for
the evaluation.
"""

import copy
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from jinja2 import Template

from .base import BasicAgent, RetrievalFailed
from utils.documents import cut_passage, doc_text

PROMPT_DIR = Path(__file__).parent.parent / "prompts" / "cpm_report"


def _load_template(name: str) -> Template:
    return Template((PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8"))


# ── The outline as the prompts show it (the original's prompt server) ─────────
#
# The prompt server's ``_abbr_one_line`` shortens a content only with a
# tokenizer, and none is passed: the full content is shown.  ``_to_one_line``
# shows a written content twice (the original's code).

def _abbr_one_line(item: Any) -> str:
    if isinstance(item, dict):
        if "content" in item and item["content"]:
            return _abbr_one_line(item["content"])
        if "plan" in item:
            return "[PLAN] " + item["plan"].replace("\n", " ").strip()
        return ""
    if not item:
        return ""
    return "[OK] " + item.replace("\n", " ").strip()


def _to_one_line(item: Any) -> str:
    if isinstance(item, dict):
        if "content" in item:
            if not item["content"]:
                return ""
            return "[OK] " + item["content"].replace("\n", " ").strip() + _to_one_line(item["content"])
        if "plan" in item:
            return "[PLAN] " + item["plan"].replace("\n", " ").strip()
        return ""
    if not item:
        return ""
    return item.replace("\n", " ")


def _walk(survey: Dict[str, Any]) -> Iterator[Tuple[Tuple[int, ...], Dict[str, Any], str]]:
    """Every node of the outline in reading order: its indices (``(i,)``,
    ``(i, j)``, ``(i, j, k)``, from 0), the node, and the key of the titles
    under its section (``name`` or ``title``)."""
    for i, section in enumerate(survey.get("sections", [])):
        title_key = "name" if "name" in section else "title"
        yield (i,), section, title_key
        for j, subsection in enumerate(section.get("subsections", [])):
            yield (i, j), subsection, title_key
            for k, subsubsection in enumerate(subsection.get("subsections", [])):
                yield (i, j, k), subsubsection, title_key


def _position(indices: Tuple[int, ...]) -> str:
    """``section-i[.j[.k]]`` of the node at *indices*."""
    return "section-" + ".".join(str(idx + 1) for idx in indices)


def _node(survey: Dict[str, Any], position: str) -> Dict[str, Any]:
    """The node at *position* (``section-i[.j[.k]]``)."""
    current = survey
    for i, idx in enumerate(int(part) - 1 for part in position.split('-')[1].split('.')):
        current = current['sections'][idx] if i == 0 else current['subsections'][idx]
    return current


def progress_position(survey: Dict[str, Any]) -> Optional[str]:
    """The next position to write: ``outline``, ``section-i[.j[.k]]``, or
    None when every position has content."""
    if survey == {}:
        return "outline"
    return next((_position(indices) for indices, node, _ in _walk(survey) if "content" not in node), None)


def _last_written_position(survey: Dict[str, Any]) -> str:
    """The last position written before the next one (``outline`` first)."""
    last = "outline"
    if survey == {}:
        return last
    for indices, node, _ in _walk(survey):
        if "content" not in node:
            break
        last = _position(indices)
    return last


_LINE_PREFIXES = ("# Section-", "    ## Section-", "        ### Section-")


def _print_outline(survey: Dict[str, Any], line: Callable[[Tuple[int, ...]], Callable[[Any], str]]) -> str:
    """The outline as the prompts show it: the title, then one line per node,
    its text by ``line(indices)``."""
    if survey == {}:
        return "There is no survey."
    try:
        string = f"# Title: {_abbr_one_line(survey['title'])}\n"
    except Exception:  # noqa: BLE001 - the original's fallback
        string = "# Title: None\n"
    for indices, node, title_key in _walk(survey):
        number = ".".join(str(idx + 1) for idx in indices)
        string += f"{_LINE_PREFIXES[len(indices) - 1]}{number} [{node[title_key]}]: {line(indices)(node)}\n"
    return string


def print_tasknote(survey: Dict[str, Any]) -> str:
    """The outline of the search and extend-plan prompts (``_print_tasknote``)."""
    return _print_outline(survey, lambda indices: _abbr_one_line)


def print_tasknote_hire(survey: Dict[str, Any]) -> str:
    """The outline of the write prompt (``_print_tasknote_hire``,
    ``last_detail=True``): the part around the last written position in
    full."""
    now = _last_written_position(survey)
    depth = now.count(".")

    def line(indices: Tuple[int, ...]) -> Callable[[Any], str]:
        in_section = now.startswith(f"section-{indices[0] + 1}")
        if len(indices) == 1:
            full = depth == 0 or (in_section and depth == 1)
        elif len(indices) == 2:
            full = ((in_section and depth == 1)
                    or (now.startswith(f"section-{indices[0] + 1}.{indices[1] + 1}") and depth == 2))
        else:
            full = now.startswith(f"section-{indices[0] + 1}.{indices[1] + 1}")
        return _to_one_line if full else _abbr_one_line

    return _print_outline(survey, line)


# ── Reply checks (the original's custom server) ───────────────────────────────

def _strings(item: Any) -> List[str]:
    """The strings in *item* (a string, or dicts and lists of them), in order."""
    if isinstance(item, str):
        return [item]
    if isinstance(item, dict):
        item = list(item.values())
    if isinstance(item, list):
        return [string for value in item for string in _strings(value)]
    return []


def check_language_consistency(item: Any, user_instruction: str) -> bool:
    """Whether *item* is in the language of the query: Chinese text for a
    query with Chinese characters, else (nearly) none."""
    if not isinstance(item, (str, dict, list)):
        return False
    text = "\n".join(_strings(item))
    text = text.strip().replace(" ", "").replace("\n", "").replace("\t", "")
    text = re.sub(r'(\\\\cite)\{(.*?)\}', '', text, flags=re.DOTALL)
    text = re.sub(r'(\\cite)\{(.*?)\}', '', text, flags=re.DOTALL)
    text = re.sub(r'[!"#$%&\'()\*\+,-./:;<=>\?@\\\[\]^_`{\|}~1234567890]', "", text)
    if len(text) == 0:
        return True
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    if re.search(r'[\u4e00-\u9fff]', user_instruction) is not None:
        return chinese / len(text) > 0.6
    return chinese / len(text) < 0.01


def update_position(survey: Dict[str, Any], position: str, update_data: Dict[str, Any]) -> Dict[str, Any]:
    survey = copy.deepcopy(survey)
    current = survey if position == "outline" else _node(survey, position)
    current.update(update_data)
    return survey


def _check_plan_items(items: Any) -> None:
    """Each planned section a ``{"title", "plan"}`` of non-empty strings."""
    for sec in items:
        assert isinstance(sec, dict)
        assert "title" in sec and "plan" in sec
        assert isinstance(sec["title"], str) and len(sec["title"]) > 0
        assert isinstance(sec["plan"], str) and len(sec["plan"]) > 0
        assert sec.keys() == {"title", "plan"}


def validate_action(action: Any, valid_actions: List[str], current_survey: Optional[Dict[str, Any]] = None,
                    cursor: Optional[str] = None, user_instruction: Optional[str] = None,
                    hard_mode: bool = False) -> bool:
    """The original's ``surveycpm_validate_action``."""
    if not isinstance(action, dict) or "name" not in action or action["name"] not in valid_actions:
        return False
    try:
        if action["name"] == "search":
            assert "keywords" in action
            assert isinstance(action["keywords"], list)
            assert len(action["keywords"]) > 0
            assert action.keys() == {"name", "keywords"}
            for kw in action["keywords"]:
                assert isinstance(kw, str) and len(kw) > 0
            if hard_mode:
                assert len(action["keywords"]) <= 5

        elif action["name"] == "init-plan":
            assert "title" in action
            assert "sections" in action
            assert isinstance(action["title"], str) and len(action["title"]) > 0
            assert isinstance(action["sections"], list) and len(action["sections"]) > 0
            assert action.keys() == {"name", "title", "sections"}
            _check_plan_items(action["sections"])
            if hard_mode:
                assert 3 <= len(action["sections"]) <= 12
                if user_instruction:
                    assert check_language_consistency(
                        {"title": action["title"], "sections": action["sections"]}, user_instruction)

        elif action["name"] == "extend-plan":
            assert "position" in action
            assert "subsections" in action
            assert isinstance(action["position"], str) and len(action["position"]) > 0
            assert isinstance(action["subsections"], list) and len(action["subsections"]) > 0
            assert action.keys() == {"name", "position", "subsections"}
            if cursor is not None:
                assert action["position"] == cursor
            assert action["position"].count(".") < 2
            if current_survey:
                try:
                    if "subsections" in _node(current_survey, action["position"]):
                        return False
                except Exception:  # noqa: BLE001 - the position does not exist
                    return False
            _check_plan_items(action["subsections"])
            if hard_mode:
                assert 2 <= len(action["subsections"]) <= 7
                if user_instruction:
                    assert check_language_consistency({"subsections": action["subsections"]}, user_instruction)

        elif action["name"] == "nop":
            assert action.keys() == {"name"}

        elif action["name"] == "write":
            assert "content" in action
            assert action.keys() == {"name", "content"}
            if hard_mode:
                assert "#" not in action["content"]
                assert "bibkey" not in action["content"].lower()
                assert len(action["content"].strip()) > 50
                if user_instruction:
                    assert check_language_consistency(action["content"], user_instruction)
                assert action["content"].count("\\cite") <= 12
                assert "\\cite" in action["content"]
    except Exception:  # noqa: BLE001 - any failed check
        return False
    return True


def parse_response(response_text: str, is_json: bool, valid_actions: List[str], hard_mode: bool = True,
                   **kwargs: Any) -> Dict[str, Any]:
    """The reply's ``<thought>`` and ``<action>`` (JSON, or the written
    content for a write), and whether the action passes the checks
    (``surveycpm_parse_response``)."""
    think_match = re.search(r"<thought>(.*?)</thought>", response_text, re.DOTALL)
    thought = think_match.group(1).strip() if think_match else ""
    if is_json:
        action_match = re.search(r"<action>(.*?)</action>", response_text, re.DOTALL)
        action: Any = {}
        valid = False
        if action_match:
            try:
                action = json.loads(action_match.group(1).strip())
                valid = validate_action(action, valid_actions=valid_actions, hard_mode=hard_mode, **kwargs)
            except Exception:  # noqa: BLE001 - not JSON
                action, valid = {}, False
    else:
        action_match = re.search(r"<action>(.*?)</action>", response_text, re.DOTALL | re.MULTILINE)
        action = {"name": "write", "content": action_match.group(1).strip() if action_match else ""}
        valid = validate_action(action, valid_actions=valid_actions, hard_mode=hard_mode, **kwargs)
    return {"thought": thought, "action": action, "parse_success": valid}


# ── The report (the original's surveycpm_format_output) ───────────────────────

def _clean_content(content: str) -> str:
    if not content:
        return ""
    content = re.sub(r'\bSection-(\d+(?:\.\d+)*)\b', '', content)
    content = re.sub(r'^[ \t]+(#{1,6})\s+', r'\1 ', content, flags=re.MULTILINE)
    content = re.sub(r'\n{3,}', '\n\n', content)
    content = re.sub(r'([^\n])\n(#{1,6}\s)', r'\1\n\n\2', content)
    content = re.sub(r'(#{1,6}\s[^\n]+)\n([^\n#])', r'\1\n\n\2', content)
    return content.strip()


def _clean_title(title: str) -> str:
    dot = r'[.\uFF0E\u3002]'
    title = re.sub(rf'(?i)^\s*section[-\s]*[\d{dot}]*\s*', '', title)
    title = re.sub(
        r'^(?:第\s*[0-9一二三四五六七八九十百千]+\s*(?:章|节|部(?:分)?|篇|卷)\s*[-—:：\.、，,]?\s*)+',
        '', title)
    title = re.sub(rf'^\s*\d+(?:{dot}\d+)+[\.、，,]?\s*', '', title)
    title = re.sub(r'^\s*\d+[.、，,]\s*', '', title)
    title = re.sub(r'[\(（]\d+[\)）]\s*', '', title)
    title = re.sub(rf'^\s*[一二三四五六七八九十]+(?:{dot}\d+)+[\.、，,]?\s*', '', title)
    title = re.sub(r'^\s*[一二三四五六七八九十]+[.、，,]\s*', '', title)
    title = re.sub(r'[\(（][一二三四五六七八九十]+[\)）]\s*', '', title)
    title = re.sub(r'^[一二三四五六七八九十]+\s+', '', title)
    return title.strip()


def _cite_to_numbers(match: re.Match) -> str:
    """``\\cite{textid2, textid1}`` -> ``[1][2]``."""
    numbers = []
    for bib in (b.strip() for b in match.group(1).split(",")):
        if bib.startswith("bibkey: "):
            bib = bib[len("bibkey: "):].strip()
        if bib.startswith("textid"):
            try:
                numbers.append(str(int(bib.split("textid")[-1].strip())))
            except ValueError:
                pass
    return "".join(f"[{n}]" for n in sorted(set(numbers), key=int))


def format_survey_markdown(survey: Dict[str, Any]) -> str:
    """The survey as Markdown, its citations as ``[N]``."""
    if not survey:
        return "No survey generated."
    lines = [f"# {survey.get('title', 'Untitled Survey')}", ""]

    def add_body(node: Dict[str, Any]) -> None:
        if "content" in node and node["content"]:
            cleaned = _clean_content(node["content"])
            if cleaned:
                lines.extend([cleaned, ""])
        elif "plan" in node and node["plan"]:
            lines.extend([f"*{node['plan'].strip()}*", ""])

    for i, section in enumerate(survey.get("sections", [])):
        title_key = "name" if "name" in section else "title"
        lines.extend([f"## {i + 1} {_clean_title(section.get(title_key, ''))}", ""])
        add_body(section)
        for j, subsection in enumerate(section.get("subsections", [])):
            lines.extend([f"### {i + 1}.{j + 1} {_clean_title(subsection.get(title_key, ''))}", ""])
            add_body(subsection)
            for k, subsubsection in enumerate(subsection.get("subsections", [])):
                lines.extend([f"#### {i + 1}.{j + 1}.{k + 1} {_clean_title(subsubsection.get(title_key, ''))}", ""])
                add_body(subsubsection)
    result = re.sub(r'\n{3,}', '\n\n', "\n".join(lines))
    return re.sub(r"\\cite\{(.+?)\}", _cite_to_numbers, result).strip()


class CPMReport(BasicAgent):
    """The CPM-Report state machine (see the module docstring)."""

    AGENT_NAME = "CPMReport"

    def __init__(self, llm_client=None, retriever=None, max_iteration: int = 140, seen_top_k: int = 5,
                 max_extend_steps: int = 5, hard_mode: bool = True, verbose: bool = True):
        super().__init__(llm_client=llm_client, retriever=retriever, max_iteration=max_iteration,
                         seen_top_k=seen_top_k)
        self.max_extend_steps = max_extend_steps
        self.hard_mode = hard_mode
        self.verbose = verbose
        self.prompts = {name: _load_template(name) for name in ("search", "init_plan", "extend_plan", "write")}
        self._citations: Dict[int, str] = {}

    def _generate(self, prompt: str) -> str:
        """One reply to *prompt*, sent as the only (user) message, stripped as
        the original's generation server sends it."""
        return self.generator.complete([{"role": "user", "content": prompt.strip()}], strip_think=False)

    # ── State ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _init_state(query: str) -> Dict[str, Any]:
        return {
            "query": query,
            "state": "search",
            "cursor": "outline",
            "survey": {},
            "step": 0,
            "extend_time": 0,
            "extend_result": "",
            "retrieved_info": "",
            "parsed": True,
            "citation_registry": {},       # passage text -> N (textidN)
            "citation_to_doc_id": {},      # N -> doc_id
            "shown_doc_ids": [],           # the last search's passages
        }

    def _update_state(self, state: Dict[str, Any]) -> None:
        """The next state (``surveycpm_update_state``): a failed reply keeps
        the state (an extension counts it); the step counts every call."""
        current, cursor, extend_time = state["state"], state["cursor"], state["extend_time"]
        if state["step"] >= self.max_iteration:
            state["state"] = "done"
        elif not state["parsed"]:
            if current == "analyst-extend_plan":
                state["extend_time"] = extend_time + 1
                state["state"] = "analyst-extend_plan" if extend_time < self.max_extend_steps else "done"
        elif current == "search":
            state["state"] = ("analyst-init_plan" if cursor == "outline"
                              else "write" if cursor is not None else "done")
        elif current == "analyst-init_plan":
            state["state"] = "search" if cursor != "outline" and cursor is not None else "analyst-init_plan"
        elif current == "write":
            if cursor is not None:
                state["state"] = "search"
            elif extend_time < self.max_extend_steps:
                state["state"] = "analyst-extend_plan"
                state["extend_time"] = extend_time + 1
            else:
                state["state"] = "done"
        elif current == "analyst-extend_plan":
            result = state["extend_result"]
            if result == "extended":
                state["state"] = "search"
            elif result == "nop" or extend_time >= self.max_extend_steps:
                state["state"] = "done"
        else:
            state["state"] = "done"
        state["step"] += 1

    def _record(self, reasoning_path: List[Dict[str, Any]], state: Dict[str, Any], action_type: str, think: str,
                component_doc_ids: List[str]) -> None:
        """A step that searched nothing (plan, write, nop), with the doc ids
        of the passages its prompt showed."""
        self._record_step(reasoning_path, {"iteration": state["step"], "think": think, "action_type": action_type,
                                           "docs": [], "component_doc_ids": component_doc_ids})

    # ── Search ────────────────────────────────────────────────────────────────

    def _citation_number(self, state: Dict[str, Any], text: str, doc_id: str) -> int:
        """The passage's citation number, the same for the same text across
        searches (``SurveyCPMCitationRegistry``)."""
        key = text.strip()
        number = state["citation_registry"].get(key)
        if number is None:
            number = len(state["citation_registry"]) + 1
            state["citation_registry"][key] = number
        if doc_id and number not in state["citation_to_doc_id"]:
            state["citation_to_doc_id"][number] = doc_id
        return number

    def _cited_passages(self, state: Dict[str, Any], per_keyword: List[List[Dict[str, Any]]]):
        """The passages of the keywords' results as the prompt shows them,
        and their docs (``surveycpm_process_passages_with_citation``): up to
        ``seen_top_k // keywords`` per keyword, then the rest in order, a
        text shown once."""
        top_k = self.seen_top_k
        per_query_limit = max(1, top_k // len(per_keyword))
        seen, cited, shown = set(), [], []

        def add(doc: Dict[str, Any]) -> None:
            text = doc_text(doc, None)
            if text in seen:
                return
            seen.add(text)
            number = self._citation_number(state, text, doc["doc_id"])
            cited.append(f"bibkey:textid{number}\n{cut_passage(text, self.max_passage_tokens)}")
            shown.append(doc)

        for docs in per_keyword:
            for doc in docs[:per_query_limit]:
                add(doc)
        for docs in per_keyword:
            for doc in docs[per_query_limit:]:
                if len(shown) < top_k:
                    add(doc)
        return "\n\n".join(cited).strip(), shown

    def _search(self, state: Dict[str, Any], reasoning_path: List[Dict[str, Any]]) -> None:
        survey, step = state["survey"], state["step"]
        prompt = self.prompts["search"].render(
            user_query=state["query"],
            current_outline=print_tasknote(survey),
            current_instruction=f"You need to update {state['cursor']}",
        )
        result = parse_response(self._generate(prompt), is_json=True, valid_actions=["search"],
                                hard_mode=self.hard_mode)
        state["parsed"] = result["parse_success"]
        if not result["parse_success"]:
            # The original searches no keyword then: no passages.
            state["retrieved_info"], state["shown_doc_ids"] = "", []
            self._vprint(step, "search-error", "the reply failed the checks")
            return

        keywords = result["action"]["keywords"]
        self._vprint(step, "search", "; ".join(keywords))
        reasoning = print_tasknote(survey) if survey else None
        per_keyword: List[List[Dict[str, Any]]] = []
        for keyword in keywords:
            try:
                per_keyword.append(self.retrieve_documents(keyword, original_query=state["query"],
                                                           reasoning=reasoning))
            except Exception as e:  # noqa: BLE001 - the query fails
                raise RetrievalFailed(f"search {keyword!r} failed: {e}") from e
        state["retrieved_info"], shown = self._cited_passages(state, per_keyword)
        state["shown_doc_ids"] = [d["doc_id"] for d in shown if d["doc_id"]]

        # Every document retrieved, the shown ones first.
        shown_set = {id(d) for d in shown}
        all_docs = shown + [d for docs in per_keyword for d in docs if id(d) not in shown_set]
        self._vprint_docs(step, shown)
        self._record_step(reasoning_path, {
            "iteration": step,
            "think": result["thought"],
            "action_type": "search",
            "search_step": self._next_search_step(),
            "search_query": "; ".join(keywords),
            "docs": all_docs,
            "all_docs": all_docs,
            "component_doc_ids": list(state["shown_doc_ids"]),
        })

    # ── Plan ──────────────────────────────────────────────────────────────────

    def _init_plan(self, state: Dict[str, Any], reasoning_path: List[Dict[str, Any]]) -> None:
        step = state["step"]
        prompt = self.prompts["init_plan"].render(user_query=state["query"],
                                                  current_information=state["retrieved_info"])
        result = parse_response(self._generate(prompt), is_json=True, user_instruction=state["query"],
                                valid_actions=["init-plan"], hard_mode=self.hard_mode)
        action = result["action"]
        state["parsed"] = result["parse_success"]
        if not (result["parse_success"] and action.get("name") == "init-plan"):
            state["cursor"] = "outline"
            self._vprint(step, "plan-error", "the reply failed the checks")
            return
        survey = {"title": action.get("title", ""), "sections": action.get("sections", [])}
        state["survey"] = survey
        state["cursor"] = progress_position(survey)
        titles = [s.get("title", "") for s in survey["sections"]]
        self._vprint(step, "init-plan", f"'{survey['title']}' with {len(titles)} sections: {titles}")
        self._record(reasoning_path, state, "init-plan", result["thought"], list(state["shown_doc_ids"]))

    def _extend_plan(self, state: Dict[str, Any], reasoning_path: List[Dict[str, Any]]) -> None:
        survey, cursor, step = state["survey"], state["cursor"], state["step"]
        prompt = self.prompts["extend_plan"].render(user_query=state["query"], current_survey=print_tasknote(survey))
        result = parse_response(self._generate(prompt), is_json=True, current_survey=survey, cursor=cursor,
                                user_instruction=state["query"], valid_actions=["extend-plan", "nop"],
                                hard_mode=self.hard_mode)
        action = result["action"]
        name = action.get("name", "") if isinstance(action, dict) else ""
        state["parsed"] = result["parse_success"]
        state["extend_result"] = "retry"
        if result["parse_success"] and name == "extend-plan":
            position, subsections = action.get("position", ""), action.get("subsections", [])
            if position and subsections:
                state["survey"] = update_position(survey, position, {"subsections": copy.deepcopy(subsections)})
                state["cursor"] = progress_position(state["survey"])
                state["extend_result"] = "extended"
                titles = [s.get("title", "") for s in subsections]
                self._vprint(step, "extend-plan", f"{position} + {len(subsections)} subsections: {titles}")
                self._record(reasoning_path, state, "extend-plan", result["thought"], [])
        elif result["parse_success"] and name == "nop":
            state["extend_result"] = "nop"
            self._vprint(step, "extend-plan", "no extension (nop)")
            self._record(reasoning_path, state, "nop", result["thought"], [])
        else:
            self._vprint(step, "extend-error", "the reply failed the checks")

    # ── Write ─────────────────────────────────────────────────────────────────

    def _write(self, state: Dict[str, Any], reasoning_path: List[Dict[str, Any]]) -> None:
        survey, cursor, step = state["survey"], state["cursor"], state["step"]
        prompt = self.prompts["write"].render(
            user_query=state["query"],
            current_survey=print_tasknote_hire(survey),
            current_instruction=f"You need to update {cursor}",
            current_information=state["retrieved_info"],
        )
        # The original also checks the cited keys against those its \cite
        # matcher reads from the passages; they carry none ("bibkey:textidN"),
        # so the check never rejects a reply.
        result = parse_response(self._generate(prompt), is_json=False, current_survey=survey, cursor=cursor,
                                user_instruction=state["query"], valid_actions=["write"], hard_mode=self.hard_mode)
        state["parsed"] = result["parse_success"]
        content = result["action"].get("content", "")
        if not (result["parse_success"] and content):
            if not result["parse_success"]:
                self._vprint(step, "write-error", f"the reply for {cursor} failed the checks")
            return
        state["survey"] = update_position(survey, cursor, {"content": content})
        state["cursor"] = progress_position(state["survey"])
        self._vprint(step, "write", f"{cursor} ({len(content)} chars), next: {state['cursor']}")
        self._record(reasoning_path, state, "write", result["thought"], list(state["shown_doc_ids"]))

    # ── Run ───────────────────────────────────────────────────────────────────

    #: Each state's method and progress label.
    _ACTIONS = {"search": ("_search", "search"), "analyst-init_plan": ("_init_plan", "plan"),
                "analyst-extend_plan": ("_extend_plan", "plan+"), "write": ("_write", "write")}

    def inference(self, query: str, generation_temp: float = 0.7) -> tuple:
        """Run the state machine: (reasoning_path, report, steps run).  The
        sampling settings are the agent's own (``generation_temp`` unused)."""
        self._citations = {}
        state = self._init_state(query)
        reasoning_path: List[Dict[str, Any]] = []
        while state["state"] != "done":
            method, label = self._ACTIONS[state["state"]]
            self._notify_progress(label, state["step"])
            getattr(self, method)(state, reasoning_path)
            self._update_state(state)

        report = format_survey_markdown(state["survey"])
        cited = sorted({int(c) for c in re.findall(r'\[(\d+)\]', report)})
        mapping = state["citation_to_doc_id"]
        if cited:
            lines = [f"[{n}] {mapping[n]}" if mapping.get(n) else f"[{n}] *(Citation mapping not available)*"
                     for n in cited]
            report = report.rstrip() + "\n\n## References\n\n" + "\n".join(lines) + "\n"
        self._citations = {n: mapping[n] for n in cited if mapping.get(n)}
        self._print(f"  → {len(mapping)} passages numbered, {len(self._citations)} cited, {state['step']} steps")
        return reasoning_path, report, state["step"]

    def _result_extras(self) -> Dict[str, Any]:
        """The base extras and the report's citations (``[N]``: the passage's
        document)."""
        return {**super()._result_extras(), "citation_to_doc_id": self._citations}
