"""Settings of the agent's training, one section per stage plus ``shared``.

The YAML file (``experiments/configs/dra_training.yaml``) has the same
sections and keys as the dataclasses below.  An unknown section or key is an
error.  The command line's flags overwrite their keys (``load_config``
overrides: --dra-teacher, --teacher-backend, --dra-student, --belief-model,
--init-model, --lr, --seed, --epochs, --fraction, --patience).

The datasets, the retriever and the inference config are the ``runs``
section of the training data config (``shared.training_data_config``,
``experiments/configs/training_data.yaml``), as in belief model training.
Its ``agent_models`` and ``agent_backend`` name the frozen agents' runs and
are not read here: the runs of this training are the teacher's own.

Hyperparameters follow the search agent literature where it agrees (SFT on
the teacher's correct trajectories, then outcome RL with a group baseline;
LoRA r 64 / alpha 128 as in belief model training); the values not checked
on a GPU yet are marked in the YAML.
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from data_component.layout import TRAINING_SPLITS
from data_component.training_runs.config import RunsConfig, load_config as load_data_config
from utils.models import (
    AGENT_BACKENDS, DRA_RL_RUN, DRA_TRAINING_ROOT, SFT_DIR, SFT_LAST_DIR, SFT_RUNS_DIR, STUDENT_DRA_MODELS,
    TEACHER_DRA_MODELS, TRAINED_FINAL_DIR, UQ_BACKENDS, UQ_MODEL_ROUTES, resolve_uq_model, rl_run_folder,
    rl_served_name, uq_model_label,
)
from utils.yaml_config import load_sectioned

TRAIN, VAL = TRAINING_SPLITS
#: ``shared.belief_model`` of the run without the belief block, and its label.
NO_BELIEF, NO_BELIEF_LABEL = "none", "nobelief"


@dataclass
class SharedConfig:
    training_data_config: str = "experiments/configs/training_data.yaml"
    dra_teacher: str = "belief_dra_27b"
    teacher_backend: str = "vllm"
    dra_student: str = "belief_dra_9b"
    belief_model: str = "qwen3.8_27b"
    belief_backend: str = "vllm"
    seed: int = 0
    max_seq_len: int = 32768


@dataclass
class GenerateStageConfig:
    """Stage teacher: dra_inference --stage generate with the teacher agent."""
    workers: Optional[int] = None
    quiet: bool = False


@dataclass
class SamplesPrepareConfig:
    """Stage samples_prepare: the rules of an SFT sample (``samples_prepare.rules``)."""
    max_searches: Optional[int] = None


@dataclass
class SFTConfig:
    """Stage sft: one SFT run of the student per call (LoRA, then merged), on one GPU."""
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    learning_rate: float = 1e-4
    seed: int = 0
    num_epochs: int = 3
    query_fraction: float = 1.0
    early_stopping_patience: Optional[int] = None
    global_batch_size: int = 8
    warmup_ratio: float = 0.03
    logging_steps: int = 5
    max_tokens_per_micro_batch: Optional[int] = None
    gradient_checkpointing: float = 1.0


@dataclass
class RLConfig:
    """Stage rl: outcome training on live rollouts of the agent (``rl.loop``)."""
    init_model: Optional[str] = None
    num_iterations: int = 200
    questions_per_batch: int = 16
    group_size: int = 4
    temperature: float = 1.0
    max_turns: Optional[int] = None
    max_turn_tokens: int = 8192
    turns_per_trajectory: Optional[int] = 8
    judge_model: Optional[str] = None
    lora_r: int = 64
    lora_alpha: int = 128
    learning_rate: float = 1e-5
    ppo_epochs: int = 1
    ppo_mini_batch_trajectories: int = 16
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0
    grad_clip: float = 1.0
    max_tokens_per_micro_batch: Optional[int] = None
    gradient_checkpointing: float = 1.0
    val_every: int = 10
    val_max_questions: Optional[int] = 100
    vllm_gpu_memory_utilization: float = 0.45
    vllm_max_num_seqs: int = 64
    save_every: int = 1


SECTIONS = {
    "shared": SharedConfig,
    "generate_stage": GenerateStageConfig,
    "samples_prepare": SamplesPrepareConfig,
    "sft": SFTConfig,
    "rl": RLConfig,
}
RUNS_SECTION = "runs"


@dataclass
class TrainingConfig:
    shared: SharedConfig = field(default_factory=SharedConfig)
    generate_stage: GenerateStageConfig = field(default_factory=GenerateStageConfig)
    samples_prepare: SamplesPrepareConfig = field(default_factory=SamplesPrepareConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    runs: RunsConfig = field(default_factory=RunsConfig)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def with_belief(self) -> bool:
        return self.shared.belief_model != NO_BELIEF

    @property
    def belief_label(self) -> str:
        """The belief model on its backend (``utils.models.uq_model_label``,
        e.g. ``qwen3.8_27b_vllm``), as dra_inference names the agent's runs
        with it; ``nobelief`` for the run without the block."""
        if not self.with_belief:
            return NO_BELIEF_LABEL
        return uq_model_label(self.shared.belief_model, self.shared.belief_backend)

    @property
    def belief_model_id(self) -> Optional[str]:
        """The belief model's full id (``vllm/...`` or ``openrouter/...``); None without one."""
        if not self.with_belief:
            return None
        return resolve_uq_model(self.shared.belief_model, self.shared.belief_backend)

    @property
    def agent_belief(self) -> Optional[Dict[str, str]]:
        """The belief model as dra_inference passes it to the agent's run
        (``args.agent_belief``: name, model, label, backend)."""
        if not self.with_belief:
            return None
        return {"name": self.shared.belief_model, "model": self.belief_model_id, "label": self.belief_label,
                "backend": self.shared.belief_backend}

    @property
    def teacher(self) -> str:
        """The label of the teacher's runs and prepared samples:
        ``{teacher}_{backend}_{belief label}``, e.g.
        ``belief_dra_27b_vllm_qwen3.8_27b_vllm``."""
        return f"{self.shared.dra_teacher}_{self.shared.teacher_backend}_{self.belief_label}"

    @property
    def teacher_runs(self) -> RunsConfig:
        """The runs config of the teacher's dra_inference calls: the
        training data config's, on the teacher's backend."""
        return dataclasses.replace(self.runs, agent_backend=self.shared.teacher_backend)

    @property
    def inference_output(self) -> Path:
        return self.runs.inference_output


def _share(value: Any, key: str) -> float:
    """A share in [0, 1]; true = 1, false = 0."""
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{key}: a share in [0, 1] (or true / false), got {value!r}")
    return float(value)


def load_config(path: Optional[str], overrides: Optional[Dict[str, Any]] = None) -> TrainingConfig:
    """The config of *path* (YAML; None = the defaults), then *overrides*
    (``{"section.key": value}``, the command line's flags; a ``runs.`` key
    overwrites the training data config's), with the ``runs`` section of
    its training data config."""
    data = (yaml.safe_load(Path(path).read_text()) or {}) if path else {}
    items = {f"{s}.{k}": v for s, values in data.items() for k, v in (values or {}).items()}
    runs_overrides = {k: v for k, v in (overrides or {}).items() if k.partition(".")[0] == RUNS_SECTION}
    items.update({k: v for k, v in (overrides or {}).items() if k not in runs_overrides})
    cfg = load_sectioned(TrainingConfig(), SECTIONS, None, items)
    cfg.runs = load_data_config(cfg.shared.training_data_config, runs_overrides).runs
    sh = cfg.shared
    if sh.dra_teacher not in TEACHER_DRA_MODELS:
        raise ValueError(f"shared.dra_teacher: {sh.dra_teacher!r} is no teacher ({list(TEACHER_DRA_MODELS)})")
    if sh.teacher_backend not in AGENT_BACKENDS:
        raise ValueError(f"shared.teacher_backend: expected one of {list(AGENT_BACKENDS)}, got {sh.teacher_backend!r}")
    if sh.dra_student not in STUDENT_DRA_MODELS:
        raise ValueError(f"shared.dra_student: {sh.dra_student!r} is no student ({list(STUDENT_DRA_MODELS)})")
    if sh.belief_model is None:
        sh.belief_model = NO_BELIEF
    if sh.belief_model != NO_BELIEF:
        if sh.belief_model not in UQ_MODEL_ROUTES:
            raise ValueError(f"shared.belief_model: {sh.belief_model!r} is neither {NO_BELIEF!r} nor a --uq-model "
                             f"name of dra_inference ({sorted(UQ_MODEL_ROUTES)})")
        if sh.belief_backend not in UQ_BACKENDS:
            raise ValueError(f"shared.belief_backend: expected one of {list(UQ_BACKENDS)}, got {sh.belief_backend!r}")
        resolve_uq_model(sh.belief_model, sh.belief_backend)  # a belief model without that route stops
    sc = cfg.sft
    if isinstance(sc.learning_rate, bool) or not isinstance(sc.learning_rate, (int, float)) or sc.learning_rate <= 0:
        raise ValueError(f"sft.learning_rate: a positive rate, got {sc.learning_rate!r}")
    sc.learning_rate = float(sc.learning_rate)
    if isinstance(sc.seed, bool) or not isinstance(sc.seed, int):
        raise ValueError(f"sft.seed: an integer, got {sc.seed!r}")
    if isinstance(sc.query_fraction, bool) or not isinstance(sc.query_fraction, (int, float)) \
            or not 0 < sc.query_fraction <= 1:
        raise ValueError(f"sft.query_fraction: a share in (0, 1], got {sc.query_fraction!r}")
    sc.query_fraction = float(sc.query_fraction)
    if sc.global_batch_size < 1 or sc.num_epochs < 1:
        raise ValueError("sft.global_batch_size and sft.num_epochs must be >= 1")
    if sc.early_stopping_patience is not None and (
            isinstance(sc.early_stopping_patience, bool) or not isinstance(sc.early_stopping_patience, int)
            or sc.early_stopping_patience < 1):
        raise ValueError(f"sft.early_stopping_patience: null (off) or an integer >= 1, got {sc.early_stopping_patience!r}")
    rc = cfg.rl
    for section, name in ((sc, "sft"), (rc, "rl")):
        section.gradient_checkpointing = _share(section.gradient_checkpointing, f"{name}.gradient_checkpointing")
        if section.max_tokens_per_micro_batch is not None and section.max_tokens_per_micro_batch < 1:
            raise ValueError(f"{name}.max_tokens_per_micro_batch must be >= 1 (or null)")
    sp = cfg.samples_prepare
    if sp.max_searches is not None and sp.max_searches < 1:
        raise ValueError("samples_prepare.max_searches must be >= 1 (or null)")
    if rc.group_size < 2:
        raise ValueError("rl.group_size must be >= 2 (the group's mean is the baseline of a trajectory's reward)")
    if min(rc.num_iterations, rc.questions_per_batch, rc.ppo_epochs, rc.ppo_mini_batch_trajectories, rc.lora_r,
           rc.val_every, rc.save_every, rc.max_turn_tokens) < 1:
        raise ValueError("rl.num_iterations, questions_per_batch, ppo_epochs, ppo_mini_batch_trajectories, lora_r, "
                         "val_every, save_every and max_turn_tokens must be >= 1")
    if rc.max_turns is not None and rc.max_turns < 1:
        raise ValueError("rl.max_turns must be >= 1 (or null: the inference config's max_iteration)")
    if rc.turns_per_trajectory is not None and rc.turns_per_trajectory < 1:
        raise ValueError("rl.turns_per_trajectory must be >= 1 (or null: every turn)")
    if not 0 < rc.vllm_gpu_memory_utilization < 1:
        raise ValueError("rl.vllm_gpu_memory_utilization must be in (0, 1)")
    return cfg


class RunPaths:
    """The files of the agent's training under ``DRA_TRAINING_ROOT``
    (``utils.models``): ``samples/{retriever}/{teacher}/`` (stage
    samples_prepare on the teacher's runs with that retriever, teacher and
    belief model: what the training stages train on, for every student), and
    per student ``{student}/sft/runs/{name}/`` (stage sft) with ``rl/`` in
    it (stage rl from that run); the ``final/`` of each run is what
    dra_inference serves (``utils.models.TRAINED_DRA_RUNS``)."""

    def __init__(self, student: Optional[str] = None, teacher: Optional[str] = None,
                 retriever: Optional[str] = None) -> None:
        self.root = DRA_TRAINING_ROOT
        self.student = student
        self.teacher = teacher
        self.retriever = retriever

    @classmethod
    def of(cls, cfg: "TrainingConfig", student: Optional[str] = None) -> "RunPaths":
        """The paths of *cfg*'s teacher, retriever and (optionally) *student*."""
        return cls(student=student, teacher=cfg.teacher, retriever=cfg.runs.retriever)

    def _student(self) -> str:
        if self.student is None:
            raise ValueError("RunPaths without a student has no training run")
        return self.student

    @property
    def samples_dir(self) -> Path:
        if self.teacher is None or self.retriever is None:
            raise ValueError("RunPaths without a teacher and a retriever has no prepared samples")
        return self.root / "samples" / self.retriever / self.teacher

    def sft_samples(self, split: str) -> Path:
        """The SFT samples of *split* (train or val)."""
        return self.samples_dir / "sft_samples" / f"{split}.jsonl"

    def rl_questions(self, split: str) -> Path:
        """The RL questions of *split* (train or val)."""
        return self.samples_dir / "rl_questions" / f"{split}.jsonl"

    @property
    def samples_stats(self) -> Path:
        return self.samples_dir / "stats.json"

    @property
    def sft_dir(self) -> Path:
        return self.root / self._student() / SFT_DIR

    def sft_run_dir(self, name: str) -> Path:
        return self.sft_dir / SFT_RUNS_DIR / name

    def sft_run_final(self, name: str) -> Path:
        """The merged model of the best epoch of SFT run *name* (served as ``{student}_sft_{name}``)."""
        return self.sft_run_dir(name) / TRAINED_FINAL_DIR

    def sft_run_last(self, name: str) -> Path:
        """The folder of the last epoch of SFT run *name* (its merged model ``final/``,
        served as ``{student}_sft_{name}_last``)."""
        return self.sft_run_dir(name) / SFT_LAST_DIR

    def rl_dir(self, sft_run: str) -> Path:
        """The RL run that started from SFT run *sft_run*."""
        return self.root / self._student() / rl_run_folder(DRA_RL_RUN, sft_run)

    def rl_final(self, sft_run: str) -> Path:
        return self.rl_dir(sft_run) / TRAINED_FINAL_DIR

    def rl_name(self, sft_run: str) -> str:
        """The served name of that RL run."""
        return rl_served_name(self._student(), DRA_RL_RUN, sft_run)
