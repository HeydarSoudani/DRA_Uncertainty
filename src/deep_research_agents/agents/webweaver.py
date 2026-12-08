"""WebWeaver: a planner that searches and outlines, then a writer.

A port of the original: Alibaba-NLP/DeepResearch ``WebAgent/WebWeaver``
(``react_agent_search_id.py``, ``react_agent_outline_write.py``, ``prompt/``,
``tool/``), run as its scripts run it (``run_search.sh``: temperature 0.6,
top_p 0.95; ``run_write.sh``: temperature 0.7, top_p 0.95; each call stopped
before a ``<tool_response>`` the model would write itself).

Planner: one conversation (system prompt and date, the search user prompt
and the question).  Each turn may write the outline (``<write_outline>``)
and call ``search_and_visit``; its pages come back as ``<material>``, each
under its id (``<id_N>``, numbered as first seen).  It ends at
``<terminate>`` (or an ``<answer>``), past 84000 tokens, or at the turn cap.

Writer: one conversation (writer system prompt and date; a user prompt with
every page's goal and summary, the outline and the question).  Each turn may
``retrieve`` pages by id (their evidence) and write a part of the report
(``<write>``); the evidence of the turn before a write is masked.  It ends at
``<terminate>``, at the turn cap, or past 100000 tokens (then with no report,
as the original).  The report: the written parts, each
``<qwen:cite id="id_N,...">span</qwen:cite>`` turned into ``span[N]...``.

Ours, not the original's: ``search_and_visit`` searches the corpus (the
original: Google, a model that picks the URLs, and a model that reads each
page into its goal, evidence and summary): each query's first ``seen_top_k``
documents are its pages, a document's text (cut to the run's
``max_passage_tokens``) both its summary and its evidence; a page id stands
for a document id, which the outline never names (so the original's URL to
id substitution in the outline is left out); the turn caps are the run's
``max_iteration`` (the original: 40 each); the report's References are the
pipeline's (``[N] doc_id`` of the cited pages; the original lists every
page).
"""

import json
import logging
import os
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import BasicAgent, RetrievalFailed
from utils.documents import doc_text, doc_title
from utils.paths import DATA_ROOT

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts" / "webweaver"


def _prompt(name: str) -> str:
    return (_PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


PLANNER_SYSTEM = _prompt("planner_system")
PLANNER_USER = _prompt("planner_user")
WRITER_SYSTEM = _prompt("writer_system")          # "[TODAY]": today's date
WRITER_USER_INST = _prompt("writer_user_inst")
WRITER_USER_EXAMPLE = _prompt("writer_user_example")

#: The writer's calls (``run_write.sh`` and its ``max_output_tokens``); the
#: planner's are the agent's own (``utils.models.AGENT_SAMPLING``).
WRITER_TEMPERATURE = 0.7
WRITER_MAX_TOKENS = 30000
#: The conversation's token limits (the original's ``count_tokens``).
PLANNER_TOKEN_LIMIT = 84000
WRITER_TOKEN_LIMIT = 100000
#: The retrieve tool's output, in tokens (cut to as many characters).
RETRIEVE_MAX_TOKENS = 20000
#: Empty replies sampled again (the original's API client: 10 tries).
MAX_EMPTY_REPLIES = 10

TOOL_FORMAT_ERROR = 'Error: Tool call is not a valid JSON. Tool call must contain a valid "name" and "arguments" field.'
OUTLINE_REMINDER = "\nTry to make the outline more comprehensive and ensure the citation for each subsection."
OUTLINE_TAG_REPLY = " Please generate outline within tags <write_outline> and </write_outline>!"
WRITE_TAG_REPLY = " Please write within tags <write> and </write>!"
WRITE_AFTER_TOOL = ("\nThink about what insight information can be got from the tool response, "
                    "and then write starting with <write> and ending with </write>.")
MASKED_TOOL_RESPONSE = "The page content for the previous section has been masked for saving the space."

_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CITE = re.compile(r"""<qwen:cite\s+(?:id|url)\s*=\s*["']?(?P<ids>[^"'>]*?)["']?\s*>(?P<span>.*?)</qwen:cite>""",
                   re.DOTALL)


#: The tiktoken cache gpt-4o's encoding (``o200k_base``) is read from when
#: ``TIKTOKEN_CACHE_DIR`` is not set and the folder exists: compute nodes
#: cannot download it.
TIKTOKEN_CACHE = DATA_ROOT / "tiktoken_cache"


@lru_cache(maxsize=1)
def _encoding():
    import tiktoken
    if not (os.environ.get("TIKTOKEN_CACHE_DIR") or os.environ.get("DATA_GYM_CACHE_DIR")) and TIKTOKEN_CACHE.is_dir():
        os.environ["TIKTOKEN_CACHE_DIR"] = str(TIKTOKEN_CACHE)
    try:
        return tiktoken.encoding_for_model("gpt-4o")
    except Exception as e:  # noqa: BLE001 - not cached, and no download
        raise RuntimeError(
            "gpt-4o's tiktoken encoding (o200k_base) could not be loaded: cache it in "
            f"{TIKTOKEN_CACHE} or set TIKTOKEN_CACHE_DIR to a folder that holds it "
            f"(TIKTOKEN_CACHE_DIR={os.environ.get('TIKTOKEN_CACHE_DIR')!r})") from e


def count_tokens(messages: Any) -> int:
    """Tokens of *messages* as the original counts them: its model path is
    not a tokenizer, so gpt-4o's, on qwen-agent's text completion prompt
    (``build_text_completion_prompt``)."""
    if isinstance(messages, str):
        return len(_encoding().encode(messages, disallowed_special=()))
    prompt = ""
    rest = list(messages)
    if rest and rest[0]["role"] == "system":
        prompt = f"<|im_start|>system\n{rest[0]['content']}<|im_end|>"
        rest = rest[1:]
    if rest and rest[-1]["role"] != "assistant":
        rest.append({"role": "assistant", "content": ""})
    for msg in rest:
        prompt += f"\n<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>"
    prompt = prompt[:-len("<|im_end|>")]
    return len(_encoding().encode(prompt, disallowed_special=()))


def _think(content: str) -> str:
    match = _THINK.search(content)
    return match.group(1).strip() if match else ""


def _ends(content: str) -> bool:
    """The original's end of a phase: an answer or ``<terminate>``."""
    return ('<answer>' in content and '</answer>' in content) or "<terminate>" in content


class WebWeaver_Agent(BasicAgent):
    """The WebWeaver planner and writer (see the module docstring)."""

    AGENT_NAME = "WebWeaver"

    def __init__(self, llm_client, retriever: Optional[Any] = None, max_iteration: int = 100, seen_top_k: int = 5,
                 verbose: bool = True) -> None:
        super().__init__(llm_client, retriever, max_iteration, seen_top_k)
        self.verbose = verbose
        self._citations: Dict[int, str] = {}

    def _call(self, messages: List[Dict[str, str]], **params: Any) -> str:
        """One reply (its text as written, cut before a ``<tool_response>``);
        an empty reply is sampled again, its logprobs not kept."""
        for attempt in range(MAX_EMPTY_REPLIES):
            kept = len(self.llm.logprob_calls)
            content = self.generator.complete(messages, strip_think=False, **params)
            if content:
                pos = content.find('<tool_response>')
                return content[:pos] if pos >= 0 else content
            del self.llm.logprob_calls[kept:]
            logger.warning("Empty reply, attempt %d/%d", attempt + 1, MAX_EMPTY_REPLIES)
        raise RuntimeError(f"{MAX_EMPTY_REPLIES} empty replies in a row")

    # ── Planner ───────────────────────────────────────────────────────────────

    def _search_and_visit(self, args: Dict[str, Any], page_info: List[Dict[str, Any]], question: str,
                          think: str, round_: int, reasoning_path: List[Dict[str, Any]]) -> Any:
        """The planner's tool on the corpus: the pages of the queries, those
        already seen first (their first entry), then the new ones; a string
        for a malformed request (the original's)."""
        try:
            query = args["query"]
            goal = args["goal"]
        except (KeyError, TypeError):
            return "[Search] Invalid request format: Input must be a JSON object containing 'query' field"
        queries = [query] if isinstance(query, str) else query
        if not isinstance(queries, list):
            return "[Search] Invalid request format: Input must be a JSON object containing 'query' field"

        url_page = {page["url"]: page for page in page_info}
        existing: List[Dict[str, Any]] = []
        new: List[Dict[str, Any]] = []
        chosen = set()
        steps, subqueries, seen_docs = [], [], []
        n = len(queries)
        for idx, q in enumerate(str(q) for q in queries):
            sub_iter = idx if n > 1 else None
            self._vprint(round_, "search", q, sub_iter=sub_iter)
            try:
                docs = self.retrieve_documents(q, original_query=question, reasoning=think or None)
            except Exception as e:  # noqa: BLE001 - the query fails
                raise RetrievalFailed(f"search {q!r} failed: {e}") from e
            shown = docs[:self.seen_top_k]
            self._vprint_docs(round_, shown, sub_iter=sub_iter)
            for doc in shown:
                url = doc.get("doc_id", "")
                if not url or url in chosen:
                    continue
                chosen.add(url)
                if url in url_page:
                    existing.append(url_page[url])
                else:
                    text = doc_text(doc, self.max_passage_tokens)
                    new.append({"url": url, "goal": goal, "title": doc_title(doc), "summary": text,
                                "evidence": text})
            steps.append({
                "action_type": "search",
                "phase": "planner",
                "search_query": q,
                "think": think if not steps else "",
                "docs": docs,
                "all_docs": docs,
                "component_doc_ids": [d.get("doc_id", "") for d in shown],
                "sub_iter": sub_iter,
            })
            subqueries.append(q)
            seen_docs.extend(shown)
        self._record_iteration(reasoning_path, steps, subqueries, seen_docs, round_)
        return existing + new

    @staticmethod
    def _material(pages: List[Dict[str, Any]], url2id: Dict[str, int]) -> str:
        """The pages as the planner reads them (``parse_visit_result``)."""
        out = "<material>"
        for page in pages:
            idx = url2id[page["url"]]
            out += f"\n<id_{idx}>\n" + "Summary: \n" + page["summary"] + "\n" + f"\n</id_{idx}>\n"
        return out + "</material>"

    def _plan(self, question: str, reasoning_path: List[Dict[str, Any]]):
        """The planner's run (``MultiTurnReactAgentSearch._run``): the
        outline, the pages and their ids, the last round."""
        system = PLANNER_SYSTEM + "\nCurrent date: " + datetime.now().strftime("%Y-%m-%d")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": PLANNER_USER + question + "\nPlease start to think and tool call."}]
        page_info: List[Dict[str, Any]] = []
        url2id: Dict[str, int] = {}
        outline, outline_first_part = "", ""
        round_ = 0
        for round_ in range(1, self.max_iteration + 1):
            self._notify_progress("plan", round_)
            content = self._call(messages)
            messages.append({"role": "assistant", "content": content.strip()})
            think = _think(content)
            previous = outline
            if "<write_outline>" in content and "</write_outline>" not in content:
                outline_first_part = messages[-1]["content"].split('<write_outline>')[1]
            if "<write_outline>" not in content and "</write_outline>" in content:
                if len(outline_first_part) > 100:
                    outline = outline_first_part + messages[-1]["content"].split('</write_outline>')[0]
                    messages[-1]["content"] = "<write_outline>" + outline + "</write_outline>"
                else:
                    messages[-1]["content"] = OUTLINE_TAG_REPLY
            if '<write_outline>' in content and '</write_outline>' in content:
                outline = ''.join(re.findall(r'<write_outline>(.*?)</write_outline>', content, flags=re.S))
                messages[-1]["content"] += OUTLINE_REMINDER
            if outline != previous:
                self._vprint(round_, "outline", f"{len(outline)} chars")
                self._record_step(reasoning_path, {"action_type": "write_outline", "phase": "planner",
                                                   "think": think, "outline": outline, "iteration": round_})

            if '<tool_call>' in content and '</tool_call>' in content:
                result: Any = TOOL_FORMAT_ERROR
                try:
                    tool_call = json.loads(content.split('<tool_call>')[1].split('</tool_call>')[0])
                    name = tool_call.get('name', '')
                    if "arguments" in tool_call:
                        tool_args = tool_call.get('arguments', {})
                    elif "goal" in tool_call:
                        tool_args = {"goal": tool_call.get("goal", "")}
                    else:
                        raise ValueError("Invalid tool call format")
                    if name == "search_and_visit":
                        found = self._search_and_visit(tool_args, page_info, question, think, round_,
                                                       reasoning_path)
                        # The original reads the tool's reply as JSON: only
                        # its list of pages gets through.
                        if isinstance(found, list):
                            result = found
                except RetrievalFailed:
                    raise
                except Exception:  # noqa: BLE001 - the original's catch-all
                    result = TOOL_FORMAT_ERROR
                if isinstance(result, list):
                    if result:
                        known = {page["url"] for page in page_info}
                        page_info += [page for page in result if page["url"] not in known]
                        for page in result:
                            url2id.setdefault(page["url"], len(url2id) + 1)
                        result = "<tool_response>\n" + self._material(result, url2id) + "\n</tool_response>"
                    else:
                        result = "<tool_response>\n" + "No useful information found." + "\n</tool_response>"
                else:
                    result = "<tool_response>\n" + result + "\n</tool_response>"
                messages.append({"role": "user", "content": result})
            if _ends(content):
                break
            if count_tokens(messages) > PLANNER_TOKEN_LIMIT:
                self._vprint(round_, "plan", f"token limit reached (> {PLANNER_TOKEN_LIMIT})")
                break
        return outline, page_info, url2id, round_

    # ── Writer ────────────────────────────────────────────────────────────────

    @staticmethod
    def _writer_prompt(question: str, outline: str, page_info: List[Dict[str, Any]], url2id: Dict[str, int]) -> str:
        """The writer's user prompt (``get_user_prompt``)."""
        prompt = (f'We have explored some subqueries related to the query "{question}". To write a comprehensive and '
                  'informative article on this topic, we also provide url_id, title, and some statements with '
                  'corresponding evidence related to the query and the subqueries. Please write a comprehensive and '
                  'informative article for the query based on the provided information.\n'
                  'The collected materials are as follows:\n<material>\n')
        for page in page_info:
            summary = "Goal: " + page["goal"] + "\nSummary: " + page["summary"]
            prompt += f'<id_{url2id[page["url"]]}>\n{summary}\n</id_{url2id[page["url"]]}>\n'
        prompt += "\n</material>\n"
        if outline:
            prompt += ("You must strictly follow the outline and fill in the contents as detailed as possible.\n"
                       f"<outline>\n\n{outline}</outline>\n\n")
        return prompt + f"User query:\n{question}"

    @staticmethod
    def _retrieve(args: Any, url2id: Dict[str, int], url2page: Dict[str, str]) -> Tuple[str, List[int]]:
        """The writer's tool: the evidence of the pages with the ids asked for,
        and the ids of the pages it returned."""
        try:
            target = args["url_id"]
            if isinstance(target, list):
                target = [int(id_.replace("id_", "")) for id_ in target]
            elif isinstance(target, str):
                target = [int(target.replace("id_", ""))]
            else:
                raise ValueError("Invalid url_id type")
            args["goal"]
        except Exception:  # noqa: BLE001 - the original's check
            return "[retrieve] Invalid request format: must contain 'url2id', 'url_id', and 'goal'.", []
        urls = [url for url, id_ in url2id.items() if id_ in target]
        if not urls:
            return f"[retrieve] id '{target}' not found in url2id.", []
        urls = [url for url in urls if url in url2page]
        out = "".join(f"<id_{url2id[url]}>\nContent:\n{url2page[url]}\n</id_{url2id[url]}>\n\n" for url in urls)
        if count_tokens(out) > RETRIEVE_MAX_TOKENS:
            out = out[:RETRIEVE_MAX_TOKENS]
        return out, [url2id[url] for url in urls]

    def _write(self, question: str, outline: str, page_info: List[Dict[str, Any]], url2id: Dict[str, int],
               first_iteration: int, reasoning_path: List[Dict[str, Any]]) -> Tuple[str, List[int]]:
        """The writer's run (``MultiTurnReactAgentWrite._run``): the report
        and the page ids it retrieved.  Each call is one iteration, from
        *first_iteration* on."""
        url2page = {page["url"]: page["evidence"] for page in page_info}
        user = WRITER_USER_INST + self._writer_prompt(question, outline, page_info, url2id) + WRITER_USER_EXAMPLE + question
        today = datetime.now().strftime("%Y-%m-%d")
        system = WRITER_SYSTEM.replace("[TODAY]", today) + "\nCurrent date: " + today
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prediction = ""
        retrieved: List[int] = []
        for turn in range(self.max_iteration):
            iteration = first_iteration + turn
            self._notify_progress("write", iteration)
            content = self._call(messages, temperature=WRITER_TEMPERATURE, max_tokens=WRITER_MAX_TOKENS)
            messages.append({"role": "assistant", "content": content.strip()})
            think = _think(content)
            if '<write>' in content and '</write>' not in content:
                messages[-1]['content'] = WRITE_TAG_REPLY
            if '<write>' in content and '</write>' in content:
                previous = messages[-2]['content']
                if "<tool_response>" in previous and "</tool_response>" in previous:
                    masked = previous.split("<tool_response>")[1].split("</tool_response>")[0]
                    messages[-2]['content'] = previous.replace(masked, MASKED_TOOL_RESPONSE)
                part = ''.join(re.findall(r'<write>(.*?)</write>', content, flags=re.S))
                prediction += part
                self._vprint(iteration, "write", f"{len(part)} chars ({len(prediction)} total)")
                self._record_step(reasoning_path, {"action_type": "write", "phase": "writer", "think": think,
                                                   "iteration": iteration})
            if '<tool_call>' in content and '</tool_call>' in content:
                try:
                    tool_call = json.loads(content.split('<tool_call>')[1].split('</tool_call>')[0])
                    name = tool_call.get('name', '')
                    if "arguments" in tool_call:
                        tool_args = tool_call.get('arguments', {})
                    elif "url_id" in tool_call and "goal" in tool_call:
                        tool_args = {"url_id": tool_call.get("url_id", []), "goal": tool_call.get("goal", "")}
                    else:
                        raise ValueError("Invalid tool call format")
                    tool_args["url2id"] = url2id
                    if name == "retrieve":
                        result, found = self._retrieve(tool_args, url2id, url2page)
                        retrieved.extend(found)
                        self._vprint(iteration, "retrieve", str(tool_args.get("url_id")))
                        self._record_step(reasoning_path, {"action_type": "retrieve", "phase": "writer",
                                                           "think": think, "iteration": iteration})
                    else:
                        result = f'Tool {name} does not exists.'
                except Exception:  # noqa: BLE001 - the original's catch-all
                    result = TOOL_FORMAT_ERROR
                messages.append({"role": "user",
                                 "content": "<tool_response>\n" + result + "\n</tool_response>" + WRITE_AFTER_TOOL})
            if _ends(content):
                self._record_step(reasoning_path, {"action_type": "terminate", "phase": "writer", "think": think,
                                                   "iteration": iteration})
                break
            if count_tokens(messages) > WRITER_TOKEN_LIMIT:
                self._vprint(iteration, "write", f"token limit reached (> {WRITER_TOKEN_LIMIT}): no report")
                return "", retrieved
        return prediction, retrieved

    # ── Run ───────────────────────────────────────────────────────────────────

    def inference(self, question: str, generation_temp: float = 0.7) -> tuple:
        """The planner, then the writer: (reasoning_path, report, turns).  The
        sampling settings are the agent's own (``generation_temp`` unused)."""
        reasoning_path: List[Dict[str, Any]] = []
        self._print(f"Query: {question}")
        outline, page_info, url2id, rounds = self._plan(question, reasoning_path)
        self._print(f"Planner done: {rounds} turns, {len(page_info)} pages, outline {len(outline)} chars")
        # The writer's calls are the iterations after the planner's.
        report, retrieved = self._write(question, outline, page_info, url2id, rounds + 1, reasoning_path)

        url_of = {id_: url for url, id_ in url2id.items()}
        citations: Dict[int, str] = {}

        def number(match: re.Match) -> str:
            markers = []
            for token in re.split(r"[\s,;]+", match.group("ids").strip()):
                try:
                    id_ = int(token.replace("id_", ""))
                except ValueError:
                    continue
                if id_ in url_of:
                    citations[id_] = url_of[id_]
                    if f"[{id_}]" not in markers:
                        markers.append(f"[{id_}]")
            return match.group("span") + "".join(markers)

        report = _CITE.sub(number, report)
        if not citations:
            # No cite tags: the pages the writer retrieved.
            citations = {id_: url_of[id_] for id_ in retrieved if id_ in url_of}
        self._citations = dict(sorted(citations.items()))
        self._print(f"Writer done: report {len(report)} chars, {len(self._citations)} cited pages")
        return reasoning_path, report, rounds

    def _result_extras(self) -> Dict[str, Any]:
        """The base extras and the report's citations (``[N]``: page N's document)."""
        return {**super()._result_extras(), "citation_to_doc_id": self._citations}
