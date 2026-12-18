"""openresearcher's source: the MiroVerse Voyager1.0 and WebDancer questions
of OpenResearcher's Gold-Doc release (``OpenResearcher/OpenResearcher-
Corpus-Gold-Doc``: question, answer, the Serper pages found by searching
the question with its answer), with the pages their MiroVerse trajectory
scraped (``ZhuofengLi/MiroVerse-v0.1``, an open mirror of the gated
``miromind-ai/MiroVerse-v0.1``; the question's source is the trajectory's
``split``).  A question and its trajectory are joined by the question text
(whitespace collapsed, lower case).  An answer that is a whole
``\\boxed{...}`` loses the wrapper (``clean_answer``).

The gold pages are the Serper pages then the pages scraped with a text, in
order, without repeats (a failed scrape is left out).  The page texts the
release holds go with the record (``meta.texts``, per gold key), for the
pages that are not English Wikipedia ones (those are found in corpus_wiki
by title): the scraped text (the ``text`` field of the scrape reply,
without what the trajectory appended to it) or the Serper text, the longer
one when both exist, with the page title of a scrape reply (its metadata
title, as a fetched page's; Serper gives none).
"""

import json
import re
from typing import Dict, Iterator, List, Optional, Tuple

import pyarrow.parquet as pq

from ...corpus.pages import dedup_gold, url_gold
from ...pipeline.checks import norm_spaces
from ...pipeline.source import hf_file

GOLD_DOC = ("OpenResearcher/OpenResearcher-Corpus-Gold-Doc", "data/train-00000-of-00001.parquet",
            "2553b57dad00254390ae04b91cd7ffc320da65dd")
MIROVERSE_REPO, MIROVERSE_REVISION, MIROVERSE_SHARDS = ("ZhuofengLi/MiroVerse-v0.1",
                                                        "a3a616f0cdec6fffd69034fa43a7f08a3654fde9", 32)
MIROVERSE = tuple((MIROVERSE_REPO, f"data/train-{i:05d}-of-{MIROVERSE_SHARDS:05d}.parquet", MIROVERSE_REVISION)
                  for i in range(MIROVERSE_SHARDS))

# The MiroVerse sources kept (the trajectory's ``split``).
SPLITS = ("MiroVerse-Voyager1.0", "MiroVerse-WebDancer")

_TOOL = re.compile(r"<tool_name>(.*?)</tool_name>", re.S)
_URL = re.compile(r'"url"\s*:\s*"([^"]+)"')
_TEXT_FIELD = re.compile(r'^\s*\{\s*"text"\s*:\s*"')
# A JSON string body: up to its closing quote, or the end of a cut reply.
_STRING_BODY = re.compile(r'(?:[^"\\]|\\.)*', re.S)
_TRUNCATED = "\n... [Result truncated]"
_BOXED = re.compile(r"\s*\\boxed\{(.*)\}\s*", re.S)
_LATEX_TEXT = re.compile(r"\\text\{([^{}]*)\}")


def info() -> dict:
    return {"inputs": [{"repo": GOLD_DOC[0], "file": GOLD_DOC[1], "revision": GOLD_DOC[2]},
                       {"repo": MIROVERSE_REPO, "file": f"data/train-*-of-{MIROVERSE_SHARDS:05d}.parquet",
                        "revision": MIROVERSE_REVISION}],
            "splits": list(SPLITS)}


def clean_answer(answer) -> str:
    """The release answer without its LaTeX wrapper: some answers are a
    whole ``\\boxed{...}``, at times with ``\\text{...}`` inside."""
    answer = str(answer).strip()
    boxed = _BOXED.fullmatch(answer)
    if boxed:
        answer = _LATEX_TEXT.sub(r"\1", boxed.group(1)).strip()
    return answer


def _title(title) -> Optional[str]:
    return " ".join(title.split()) if isinstance(title, str) and title.strip() else None


def scraped_page(reply: str) -> Tuple[str, Optional[str]]:
    """The page text and title of a scrape reply (``{"text": "...",
    "metadata": {"title": ...}}``), ("", None) for a failed scrape.  Some
    replies have a note of the trajectory after the JSON; a reply cut at
    its length cap ends inside it (``text`` comes first: the string is
    read up to its closing quote or the end of the reply; no title)."""
    head = _TEXT_FIELD.match(reply)
    if not head:
        return "", None
    try:
        page, _ = json.JSONDecoder().raw_decode(reply.lstrip())
        return str(page["text"]).strip(), _title((page.get("metadata") or {}).get("title"))
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        pass
    body = reply[head.end():]
    if body.endswith(_TRUNCATED.strip()) and _TRUNCATED in body:
        body = body[:body.rindex(_TRUNCATED)]
    body = _STRING_BODY.match(body).group(0)
    for cut in range(8):  # a cut reply may end inside an escape (\, \u00)
        try:
            return json.loads('"' + body[:len(body) - cut] + '"').strip(), None
        except json.JSONDecodeError:
            continue
    return "", None


def _trajectories(questions: Dict[str, int]) -> Dict[int, dict]:
    """The trajectory of each Gold-Doc question of ``SPLITS``, by query id:
    its split and the pages it scraped (url, text, title)."""
    out: Dict[int, dict] = {}
    for pinned in MIROVERSE:
        shard = pq.ParquetFile(hf_file(pinned))
        for group in range(shard.num_row_groups):
            for row in shard.read_row_group(group, columns=["split", "query", "messages"]).to_pylist():
                if row["split"] not in SPLITS:
                    continue
                qid = questions.get(norm_spaces(row["query"]))
                if qid is None:
                    continue
                if qid in out:
                    raise ValueError(f"MiroVerse: two trajectories of Gold-Doc question {qid}")
                messages = row["messages"]
                scraped = []
                for i, message in enumerate(messages[:-1]):
                    if message["role"] != "assistant" or "scrape" not in [n.strip() for n in _TOOL.findall(message["content"])]:
                        continue
                    url = _URL.search(message["content"])
                    if url:
                        text, title = scraped_page(messages[i + 1]["content"])
                        scraped.append({"url": url.group(1), "text": text, "title": title})
                out[qid] = {"split": row["split"], "scraped": scraped}
    return out


def _is_en_wiki(entry: dict) -> bool:
    return entry["kind"] == "wiki" and entry["lang"] == "en"


def load() -> Iterator[dict]:
    rows = pq.read_table(hf_file(GOLD_DOC)).to_pylist()
    trajectories = _trajectories({norm_spaces(r["query"]): r["query_id"] for r in rows})
    for row in sorted(rows, key=lambda r: r["query_id"]):
        trajectory = trajectories.get(row["query_id"])
        if trajectory is None:
            continue
        pages: List[tuple] = [(d["url"], "serper", (d.get("text") or "").strip(), None)
                              for d in sorted(row["gold_docs"] or [], key=lambda d: d["position"])]
        pages += [(p["url"], "scrape", p["text"], p["title"]) for p in trajectory["scraped"] if p["text"]]
        entries: List[Optional[dict]] = []
        origin: Dict[str, List[str]] = {}
        texts: Dict[str, dict] = {}
        titles: Dict[str, str] = {}
        for url, source, text, title in pages:
            entry = url_gold(url)
            entries.append(entry)
            if entry is None:
                continue
            key = entry["key"]
            if source not in origin.setdefault(key, []):
                origin[key].append(source)
            if title:
                titles.setdefault(key, title)
            if text and not _is_en_wiki(entry) and len(text) > len(texts.get(key, {}).get("text", "")):
                texts[key] = {"text": text, "from": source}
        for key, page in texts.items():
            page["title"] = titles.get(key)
        yield {
            "id": f"openresearcher_{row['query_id']}", "source": "openresearcher",
            "question": row["query"].strip(), "answer": clean_answer(row["answer"]),
            "gold": dedup_gold(entries),
            "annotation": {"entity_names": []},
            "meta": {"ignored_urls": entries.count(None), "split": trajectory["split"],
                     "pass_rate": row["pass_rate"],
                     "failed_scrapes": sum(not p["text"] for p in trajectory["scraped"]),
                     "origin": origin, "texts": texts},
        }
