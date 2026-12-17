"""The file format of the SFT samples (stage filter writes, stage sft reads).

A split's samples are ``sft_samples/{split}.jsonl``, one per line:
``{task, bucket, dataset, qid, [agent_model, step, y], [wep, supported],
system, user, completion}`` (``agent_model``, ``step`` and ``y`` on the
update and score samples only; ``wep`` and ``supported`` on the score
samples only).  The set is the file's (sft: train, val: val).

The system prompts (a few texts: one per call and shape) are kept once,
in ``sft_samples/{split}_system_prompts.json``: ``{id: {tasks, datasets,
text}}``; a sample's ``system`` is its id, the first 16 hex characters of
the text's sha256, so the samples file pins its prompts (stage sft's
fingerprint hashes the samples file only).  ``user`` is the user message,
``completion`` the teacher's reply as given.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from utils.io import atomic_open, read_jsonl, write_jsonl


#: The split of each sample set.
SETS = {"train": "sft", "val": "val"}
#: The keys an init sample leaves out (None on it).
_INIT_NONE = ("agent_model", "step", "y")


def system_prompts_path(samples_path: Path) -> Path:
    """The system prompts file of the samples file *samples_path*."""
    return samples_path.with_name(f"{samples_path.stem}_system_prompts.json")


def prompt_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def write_sft_samples(path: Path, samples: List[Dict[str, Any]]) -> None:
    """Writes *samples* (each with ``messages``: system then user) to
    *path* and their system prompts to its prompts file."""
    prompts: Dict[str, Dict[str, Any]] = {}
    rows = []
    for s in samples:
        messages = s["messages"]
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError(f"{s['dataset']}/{s['qid']} {s['task']}: messages are not system + user")
        system, user = messages[0]["content"], messages[1]["content"]
        pid = prompt_id(system)
        entry = prompts.setdefault(pid, {"tasks": set(), "datasets": set(), "text": system})
        entry["tasks"].add(s["task"])
        entry["datasets"].add(s["dataset"])
        row = {k: v for k, v in s.items()
               if k not in ("messages", "completion") and not (k in _INIT_NONE and v is None)}
        rows.append({**row, "system": pid, "user": user, "completion": s["completion"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {pid: {"tasks": sorted(e["tasks"]), "datasets": sorted(e["datasets"]), "text": e["text"]}
           for pid, e in sorted(prompts.items())}
    with atomic_open(system_prompts_path(path)) as f:   # first: the samples never name a prompt not written
        f.write(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    write_jsonl(path, rows)


def read_sft_samples(path: Path) -> List[Dict[str, Any]]:
    """The samples of *path*, each with its ``messages`` rebuilt (system
    from the prompts file, then user)."""
    prompts_path = system_prompts_path(path)
    if not prompts_path.exists():
        raise SystemExit(f"{path}: no {prompts_path.name} (samples of an older format); run --stage filter again")
    prompts = json.loads(prompts_path.read_text())
    for pid, entry in prompts.items():
        if prompt_id(entry["text"]) != pid:
            raise SystemExit(f"{prompts_path}: prompt {pid} does not match its text; run --stage filter again")
    rows = read_jsonl(path)
    for row in rows:
        pid = row.pop("system")
        if pid not in prompts:
            raise SystemExit(f"{path}: system prompt {pid} not in {prompts_path}; run --stage filter again")
        row["messages"] = [{"role": "system", "content": prompts[pid]["text"]},
                           {"role": "user", "content": row.pop("user")}]
    return rows
