"""Settings of the training data creation, shared by every training pipeline.

The YAML file (``experiments/configs/training_data.yaml``) has the sections
``runs`` and ``generate`` (the dataclasses below) and ``data``: the settings
of the training dataset build (stages data_prepare and data_relevance),
whose sub-sections are those of
``indexing_corpus_dataset.training_datasets.config``.  An unknown section or
key is an error.  The command line's flags overwrite their keys
(``load_config`` overrides: --retriever, --agent-backend, --quiet).

``runs`` names the inference runs stage generate makes: a training pipeline
reads the same section to find them (belief model training:
``belief_model_training.shared.config``, its ``shared.training_data_config``),
so the datasets, agents, retriever and agent backend have one home.
"""

import dataclasses
import functools
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from indexing_corpus_dataset.shared.layout import BUILT_DATASETS
from utils.models import AGENT_BACKENDS, AGENT_MODEL_TO_LLM
from utils.paths import OUTPUT_ROOT, REPO_ROOT, TRAINING_OUTPUT_ROOT
from utils.yaml_config import load_sectioned

#: The default settings file.
DEFAULT_CONFIG = REPO_ROOT / "experiments" / "configs" / "training_data.yaml"
#: The statistics of the generated runs (``stats``).
STATS_DIR = TRAINING_OUTPUT_ROOT / "stats"


@dataclass
class RunsConfig:
    """The generated runs: what stage generate runs and every later stage
    of a training pipeline reads."""
    # Training datasets (stages data_prepare and data_relevance build them;
    # their train / val splits feed stage generate and the training
    # pipelines).  Their episodes are pooled: one model for every shape.
    training_datasets: List[str] = field(default_factory=lambda: ["infoseek_hard", "trqa_wiki12_val", "trqa_ecommerce_val", "frames", "webshaper", "openresearcher"])
    # The agents an empty --agent-model means.
    agent_models: List[str] = field(default_factory=lambda: ["oss_20b", "glm"])
    retriever: str = "qwen3_emb_4b"
    # Where the agents run (dra_inference --agent-backend: vllm | api); names
    # the inference run directories (``runs.find_run``).
    agent_backend: str = "vllm"
    # The inference settings of stage generate (agent, retriever) and of the
    # stages of a training pipeline that run dra_inference (belief model
    # training: its teacher's uq stage); its ``output`` is where the runs are
    # (null = OUTPUT_ROOT).
    inference_config: str = "experiments/configs/dra_inference.yaml"

    @property
    def inference_config_path(self) -> Path:
        path = Path(self.inference_config)
        return path if path.is_absolute() else REPO_ROOT / path

    @functools.cached_property
    def inference_output(self) -> Path:
        """The root of the inference runs: ``output`` of the inference
        config (null = OUTPUT_ROOT; relative to the repo root).  Read once."""
        data = yaml.safe_load(self.inference_config_path.read_text()) or {}
        return REPO_ROOT / data["output"] if data.get("output") else OUTPUT_ROOT


@dataclass
class GenerateConfig:
    """Stage generate: dra_inference --stage generate on a split (the agents'
    trajectories and the correctness y of their answers)."""
    # Query threads of the generate stage (dra_inference's workers override; null = auto).
    workers: Optional[int] = None
    quiet: bool = False


SECTIONS = {"runs": RunsConfig, "generate": GenerateConfig}
#: The section with the dataset build settings (stages data_prepare, data_relevance).
DATA_SECTION = "data"


@dataclass
class TrainingDataConfig:
    runs: RunsConfig = field(default_factory=RunsConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)
    # The ``data`` section as written (stages data_prepare, data_relevance hand it to the build).
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def build_config(self):
        """The dataset build settings of the ``data`` section
        (``training_datasets.config.load_config``, with its checks)."""
        from indexing_corpus_dataset.training_datasets.config import load_config as load_build_config

        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            yaml.safe_dump(self.data, f)
            f.flush()
            return load_build_config(f.name)


def config_path(path: Optional[str]) -> Path:
    """*path* (None: the default file), relative to the repo root."""
    if path is None:
        return DEFAULT_CONFIG
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> TrainingDataConfig:
    """The config of *path* (YAML; None = ``DEFAULT_CONFIG``), then
    *overrides* (``{"section.key": value}``, the command line's flags)."""
    file = config_path(path)
    if not file.exists():
        raise ValueError(f"training data config {file} not found")
    data = yaml.safe_load(file.read_text()) or {}
    build = data.pop(DATA_SECTION, None) or {}
    items = {f"{s}.{k}": v for s, values in data.items() for k, v in (values or {}).items()}
    items.update(overrides or {})
    cfg = load_sectioned(TrainingDataConfig(), SECTIONS, None, items)
    cfg.data = build
    runs = cfg.runs
    unknown = sorted(set(runs.training_datasets) - BUILT_DATASETS)
    if unknown:
        raise ValueError(f"runs.training_datasets: {unknown} are not training datasets ({sorted(BUILT_DATASETS)})")
    unknown = sorted(set(runs.agent_models) - set(AGENT_MODEL_TO_LLM))
    if unknown:
        raise ValueError(f"runs.agent_models: unknown agents {unknown}")
    if runs.agent_backend not in AGENT_BACKENDS:
        raise ValueError(f"runs.agent_backend: expected one of {list(AGENT_BACKENDS)}, got {runs.agent_backend!r}")
    return cfg
