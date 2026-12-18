# shellcheck shell=bash
# ──────────────────────────────────────────────────────────────────────────────
# Single source of truth for the DRA runtime environment.
#
#   source scripts/_activate.sh
#
# Loads the Snellius 2025 module stack (Python 3.13.5 + CUDA + Java), activates
# the project venv, and exports the project env vars. Used identically by the
# interactive helper (scripts/run_interactive_node.sh) and the SBATCH scripts
# (scripts/run_*.sh), so interactive and batch runs share one environment.
#
# Replaces the old Anaconda3/2024.06 `base` conda env (Python 3.12). The venv is
# built from the module Python — see scripts/build_venv.sh to (re)create it.
# ──────────────────────────────────────────────────────────────────────────────

# ── Project venv location (on /projects: big-file friendly, shared with batch) ─
export DRA_VENV="${DRA_VENV:-/projects/0/prjs0834/heydars/DRA_training/venvs/dra313_vllm034}"

# ── Make `module` available in non-interactive (sbatch) shells ────────────────
if ! type module >/dev/null 2>&1; then
    for _init in /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
        [ -f "$_init" ] && source "$_init" && break
    done
fi

# ── Deactivate any active conda env — it shadows the module Python / venv ─────
conda deactivate 2>/dev/null || true
conda deactivate 2>/dev/null || true

# ── Load the module stack (stepwise: a single combined `module load` line can
#    silently fail to swap Python on this stack) ───────────────────────────────
module purge 2>/dev/null
module load 2025
module load Python/3.13.5-GCCcore-14.3.0
module load CUDA/12.8.0
module load Java/21.0.7            # pyserini / Anserini JVM

# ── Activate the project venv (if it exists) ──────────────────────────────────
if [ -f "$DRA_VENV/bin/activate" ]; then
    source "$DRA_VENV/bin/activate"
    # torch cu130 wheels ship NVRTC in nvidia/cu13/lib, which is not on the
    # loader path; TorchScript GPU fusion (e.g. DeBERTa NLI judge) needs
    # libnvrtc-builtins.so.13.0 from there.
    _DRA_CU13_LIB="$(echo "$DRA_VENV"/lib/python3*/site-packages/nvidia/cu13/lib)"
    [ -d "$_DRA_CU13_LIB" ] && export LD_LIBRARY_PATH="${_DRA_CU13_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
    echo "[_activate] WARNING: venv not found at $DRA_VENV — run scripts/build_venv.sh first" >&2
fi

# ── Make the project packages importable ──────────────────────────────────────
# One source root (see pyproject.toml): src/ (utils.*, pipeline.*,
# indexing_corpus_dataset.*, deep_research_agents.*, ...). The project is NOT
# pip-installed into the venv, so put it on PYTHONPATH. Anchored on the script
# location, so it is correct regardless of the caller's CWD.
_DRA_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${_DRA_REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

# ── Project env vars (paths previously set inline in each SBATCH script) ──────
export PYTHONUNBUFFERED=1
# Library caches in the project space, not the home folder (its quota is small);
# utils/paths.py sets the same defaults for a process that did not source this.
# DRA_CACHE_ROOT (exported, or in the project's .env) moves them all.
_DRA_CACHE_ROOT="${DRA_CACHE_ROOT:-}"
if [ -z "$_DRA_CACHE_ROOT" ] && [ -f "${_DRA_REPO_ROOT}/.env" ]; then
    _DRA_CACHE_ROOT="$(sed -n 's/^[[:space:]]*\(export[[:space:]]\+\)\?DRA_CACHE_ROOT=//p' "${_DRA_REPO_ROOT}/.env" | tail -n 1 | tr -d "\"'")"
fi
_DRA_CACHE_ROOT="${_DRA_CACHE_ROOT:-/projects/0/prjs0834/heydars/.cache}"
export HF_HOME="${_DRA_CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${_DRA_CACHE_ROOT}/huggingface"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${_DRA_CACHE_ROOT}/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${_DRA_CACHE_ROOT}/triton}"
unset _DRA_CACHE_ROOT
# Defaults only: a value set before sourcing wins (utils/paths.py reads them).
export DRA_DATA_ROOT="${DRA_DATA_ROOT:-/projects/0/prjs0834/heydars/DRA_training/data}"
export DRA_OUTPUT_ROOT="${DRA_OUTPUT_ROOT:-${_DRA_REPO_ROOT}/run_outputs}"
# Belief training (stats, prepared samples, SFT / RL runs and their models): large, in the project space.
export DRA_TRAINING_OUTPUT_ROOT="${DRA_TRAINING_OUTPUT_ROOT:-/projects/0/prjs0834/heydars/DRA_training/belief_training}"

echo "[_activate] ready: $(command -v python) ($(python --version 2>&1))"
