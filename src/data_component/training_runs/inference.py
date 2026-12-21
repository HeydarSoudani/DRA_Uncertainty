"""dra_inference as a child process: the inference pipeline itself, run with
the training's settings as its flags (nothing of the pipeline is repeated
here).  Stage generate runs its generate stage; a training pipeline runs
its other stages the same way (belief model training: the teacher's uq
stage, ``training_component.belief_model.shared.inference``).
"""

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

from utils.paths import REPO_ROOT

from .config import RunsConfig

DRA_INFERENCE = REPO_ROOT / "experiments" / "inference" / "dra_inference.py"


def run_dra_inference(runs: RunsConfig, *, stage: str, dataset: str, subset: Optional[str], agent_model: str,
                      workers: Optional[int] = None, quiet: bool = False, extra: Sequence[str] = (),
                      limit: Optional[int] = None, query_ids: Optional[List[str]] = None,
                      tag: str = "[create_training_data]") -> None:
    """``dra_inference.py --stage {stage}`` on *subset* of *dataset* with
    *agent_model*'s run of *runs* (its inference config, retriever and
    agent backend).  *workers*: the queries run at once (None: dra_inference's
    auto value); *extra*: the stage's own flags (the uq stage's method and
    model); *query_ids*: only these queries (``--query-ids-file``, a
    temporary file; None: every query of the split).  Stops when it fails."""
    cmd = [sys.executable, str(DRA_INFERENCE), "--stage", stage, "--config", str(runs.inference_config_path),
           "--dataset", dataset, "--agent-model", agent_model, "--agent-backend", runs.agent_backend,
           "--retriever", runs.retriever]
    if subset is not None:
        cmd += ["--subset", subset]
    cmd += list(extra)
    if workers is not None:
        cmd += ["--workers", str(workers)]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if quiet:
        cmd += ["--quiet"]
    ids_file = None
    if query_ids is not None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", prefix="query_ids_", delete=False) as f:
            f.write("".join(f"{qid}\n" for qid in query_ids))
        ids_file = Path(f.name)
        cmd += ["--query-ids-file", str(ids_file)]
    print(f"{tag} {' '.join(cmd[1:])}", flush=True)
    try:
        done = subprocess.run(cmd, cwd=str(REPO_ROOT))
    finally:
        if ids_file is not None:
            ids_file.unlink(missing_ok=True)
    if done.returncode != 0:
        raise SystemExit(f"dra_inference --stage {stage} failed (exit {done.returncode})")
