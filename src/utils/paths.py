"""The roots of the project's files: the downloaded data, the run outputs and
the data this repo builds.  Each root can be moved with a ``DRA_*`` env var,
set in the shell, an sbatch script or the project-root ``.env`` (read here on
import, a real environment value winning).  Standard library only.
"""

import os
from pathlib import Path

#: The repository checkout (this file is ``src/utils/paths.py``).
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dra_env_defaults() -> None:
    """Populate ``DRA_*`` env vars from the project-root ``.env`` if unset.

    Every entry point imports this module (inference CLI, downloaders, index
    builder), but the standalone scripts never call ``python-dotenv``, and
    ~/.bashrc is not sourced in non-interactive SLURM jobs.  This tiny,
    dependency-free reader makes ``DRA_DATA_ROOT`` / ``DRA_OUTPUT_ROOT`` set in
    ``.env`` take effect everywhere.  A real environment value always wins, so
    exporting the var (shell or sbatch) still overrides ``.env``.
    """
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("DRA_") and key not in os.environ:
            value = value.split("#", 1)[0].strip().strip('"').strip("'")
            if value:
                os.environ[key] = value


_load_dra_env_defaults()

# The caches of the libraries (models and datasets of Hugging Face, the
# compiled kernels of vLLM and Triton): in the project space, not in the home
# folder (its quota is small).  ``scripts/_activate.sh`` sets the same
# values; set here as well for a process that did not source it.  A value
# already set wins; ``DRA_CACHE_ROOT`` moves them all.
CACHE_ROOT = Path(os.environ.get("DRA_CACHE_ROOT", "/projects/0/prjs0834/heydars/.cache"))
_CACHE_DEFAULTS = {
    "HF_HOME": CACHE_ROOT / "huggingface",
    "HF_DATASETS_CACHE": CACHE_ROOT / "huggingface",
    "VLLM_CACHE_ROOT": CACHE_ROOT / "vllm",
    "TRITON_CACHE_DIR": CACHE_ROOT / "triton",
}
for _key, _value in _CACHE_DEFAULTS.items():
    os.environ.setdefault(_key, str(_value))

# The one canonical dataset root.  Defaults to the cluster project location but
# can be overridden with the ``DRA_DATA_ROOT`` env var (no code edit needed) —
# set it in the shell, in an sbatch script, or in the project-root ``.env``.
# Hardcoded default (not derived from ``__file__`` depth) so it is stable
# regardless of where the package is imported from.
DATA_ROOT = Path(os.environ.get(
    "DRA_DATA_ROOT", "/projects/0/prjs0834/heydars/DRA_training/data"
))

# The one canonical root of the run outputs: the checkout's ``run_outputs``
# (as ``scripts/_activate.sh`` sets it); ``DRA_OUTPUT_ROOT`` overrides it
# like ``DRA_DATA_ROOT`` does for the data.
OUTPUT_ROOT = Path(os.environ.get("DRA_OUTPUT_ROOT", str(REPO_ROOT / "run_outputs")))

# The root of belief training's files (stats, the filter's samples and
# episodes, the SFT and RL runs with their models): in the project space,
# as the trained models are large; ``DRA_TRAINING_OUTPUT_ROOT`` overrides it.
# ``run_outputs/belief_training`` links to it, to browse it with the runs.
TRAINING_OUTPUT_ROOT = Path(os.environ.get(
    "DRA_TRAINING_OUTPUT_ROOT", "/projects/0/prjs0834/heydars/DRA_training/belief_training"
))

# The repo's data folder: the training datasets and the belief banks built
# by this project, and a copy of trqa_test without its corpus and indices;
# it follows the checkout.  The repo's data_raw folder: the build files of
# the training datasets (training_datasets_raw) and a copy of TRQA's release
# (trqa_raw).  DATA_ROOT holds the downloaded inputs and the large built
# data: trqa_raw, trqa_test (built from trqa_raw) and wiki_web
# (corpus_wiki_web and its index).
REPO_DATA_ROOT = REPO_ROOT / "data"
REPO_DATA_RAW_ROOT = REPO_ROOT / "data_raw"

# The training datasets (``BUILT_DATASETS``), all in one folder like an
# inference dataset's: ``TRAINING_DATASETS_ROOT/queries/{dataset}.jsonl``,
# ``qrels/{dataset}.txt``, ``belief_bank/{gold,silver}/{model}/{dataset}.jsonl`` and
# ``annotations/{dataset}.jsonl`` (their corpus: ``DATA_ROOT/wiki_web``'s for
# ``layout.WIKI_WEB_DATASETS``, trqa_test's for the TRQA ones).  Each is
# built in its own folder of ``TRAINING_RAW_ROOT/{dataset}``: the source as
# loaded, the caches, the prepared questions (stage data_prepare), the LLM
# memories (stage data_relevance), the dropped questions and the build
# stats.
TRAINING_DATASETS_ROOT = REPO_DATA_ROOT / "training_datasets"
TRAINING_RAW_ROOT = REPO_DATA_RAW_ROOT / "training_datasets_raw"

# Root of the belief banks, in the repo's data folder; ``DRA_BELIEF_ROOT``
# overrides it.
BELIEF_ROOT = Path(os.environ.get("DRA_BELIEF_ROOT", str(REPO_DATA_ROOT)))
