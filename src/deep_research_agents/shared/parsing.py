"""Parse the agents' LLM output: XML tags and function-call actions."""

import re
from typing import Optional


def extract_tag_content(text: str, tag: str) -> Optional[str]:
    """Extract the content of the first ``<tag>…</tag>`` block in *text*."""
    pattern = re.compile(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", re.DOTALL)
    match = pattern.search(text)
    return match.group(1).strip() if match else None


def get_think(text: str) -> Optional[str]:
    return extract_tag_content(text, "think")


def get_query(text: str) -> Optional[str]:
    return extract_tag_content(text, "search")


def get_answer(text: str) -> Optional[str]:
    return extract_tag_content(text, "answer")


def get_action(text: str) -> Optional[str]:
    return extract_tag_content(text, "action")


def parse_action_call(text: str) -> Optional[tuple]:
    """Parse ``search(query="...")`` or ``finish(answer="...")`` function-call syntax."""
    if not text:
        return None
    text = text.strip()
    for func, param in [("search", "query"), ("finish", "answer")]:
        for quote in ['"', "'"]:
            m = re.match(rf'{func}\s*\(\s*{param}\s*=\s*{quote}(.*){quote}\s*\)', text, re.DOTALL)
            if m:
                return (func, m.group(1).strip())
    for func in ["search", "finish"]:
        for quote in ['"', "'"]:
            m = re.match(rf'{func}\s*\(\s*{quote}(.*){quote}\s*\)', text, re.DOTALL)
            if m:
                return (func, m.group(1).strip())
    return None


def extract_think_and_clean(text: str) -> tuple:
    """Extract ``<think>`` or ``<thought>`` content and return (reasoning, cleaned_text)."""
    for tag in ("think", "thought"):
        pattern = re.compile(rf"<{tag}>(.*?)</{tag}>", re.DOTALL)
        m = pattern.search(text)
        if m:
            return m.group(1).strip(), (text[:m.start()] + text[m.end():]).strip()
    return "", text
