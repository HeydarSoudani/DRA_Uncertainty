"""The Hugging Face tokenizers the agents count their context with.

One tokenizer per name and per thread: the generate stage runs one agent per
thread, and a Rust-backed ("fast") tokenizer raises ``RuntimeError: Already
borrowed`` when two threads use it at once.  Loading is from the local Hugging
Face cache (``HF_HOME``).
"""

import threading
from typing import Any, Dict

_LOCAL = threading.local()


def chat_tokenizer(name: str, **kwargs: Any) -> Any:
    """The tokenizer *name* of this thread (``AutoTokenizer.from_pretrained``
    with *kwargs*), loaded on its first use in the thread."""
    cache: Dict[Any, Any] = getattr(_LOCAL, "tokenizers", None)
    if cache is None:
        cache = _LOCAL.tokenizers = {}
    key = (name, tuple(sorted(kwargs.items())))
    if key not in cache:
        from transformers import AutoTokenizer
        cache[key] = AutoTokenizer.from_pretrained(name, **kwargs)
    return cache[key]


class PrefixTokenCounter:
    """The token count of a text that only grows at its end (a rendered
    conversation, a text completion's context), counted incrementally: only
    the part after the last counted text is tokenized.  A text that is not an
    extension of the last one is counted in full.  The count may differ from
    a full count by a token or two at each join (the tokenizer's merges
    across it), well within the budgets it is checked against."""

    def __init__(self, tokenizer_name: str, **kwargs: Any):
        self.tokenizer_name = tokenizer_name
        self.kwargs = kwargs
        self._text = ""
        self._count = 0

    def count(self, text: str) -> int:
        """The tokens of *text* (no special tokens added)."""
        tokenizer = chat_tokenizer(self.tokenizer_name, **self.kwargs)
        if self._text and text.startswith(self._text):
            new = text[len(self._text):]
            self._count += len(tokenizer.encode(new, add_special_tokens=False)) if new else 0
        else:
            self._count = len(tokenizer.encode(text, add_special_tokens=False)) if text else 0
        self._text = text
        return self._count
