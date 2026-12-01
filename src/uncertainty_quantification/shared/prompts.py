"""The prompt files of the uq methods: one convention for every method.

A method's prompts are in its ``prompts/`` folder: ``system.txt`` (the
system message, when it has one) and ``user.txt`` (the user message
template), copied from the original as they are, read as UTF-8 and never
stripped (a file ends where the original's text ends).  A template's
placeholders are ``{name}``; :func:`fill` replaces the given ones in one
pass, so a value that contains ``{other}`` is never substituted again.
:func:`prompt_hash` identifies a folder's prompts in a method's settings
(``UQMethod.settings``): editing a prompt makes the method's runs again.
"""

import hashlib
import re
from pathlib import Path
from typing import Mapping


def read_prompt(path: Path) -> str:
    """The text of the prompt file *path* (UTF-8, as it is)."""
    return path.read_text(encoding="utf-8")


def fill(template: str, values: Mapping[str, str]) -> str:
    """*template* with each ``{name}`` of *values* replaced by its value, in
    one pass; other braces are left as they are."""
    if not values:
        return template
    pattern = re.compile(r"\{(" + "|".join(re.escape(k) for k in values) + r")\}")
    return pattern.sub(lambda m: values[m.group(1)], template)


def prompt_hash(folder: Path) -> str:
    """A short hash of every file under *folder* (its path and bytes)."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(str(path.relative_to(folder)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]
