"""Settings of belief model training, one section per stage plus ``shared``.

The YAML file (``experiments/configs/belief_training.yaml``) has the same
sections and keys as the dataclasses below.  An unknown section or key is
an error.  The command line's flags overwrite their keys (``load_config``
overrides: --belief-teacher, --teacher-backend, --belief-student,
--init-model, --beliefs, --lr, --seed, --epochs, --fraction, --patience).

The generated runs training reads (the datasets, the agents, the retriever,
the agent backend, the inference config) are not settings of this file:
they are the ``runs`` section of the training data config
(``data_component.training_runs.config``, ``experiments/configs/training_data.yaml``,
named by ``shared.training_data_config``), read into
``TrainingConfig.runs``, so stage generate and training cannot disagree on
them.  The flags --retriever and --agent-backend overwrite its keys.

SFT hyperparameters follow Agent-BRACE (arXiv 2605.11436): LoRA r 64 /
alpha 128, batch 32, 5 epochs (lr: 1e-4, the usual LoRA rate; Agent-BRACE, full: 2e-5).  Stage rl keeps its PPO clip
0.2, dual-clip 3.0, no critic and temperature 0.7; the reward, the advantage (no std normalization) and the label
loss are ours (``RLConfig``, ``rl.loop``).
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from data_component.layout import TRAINING_SPLITS
from data_component.training_runs.config import RunsConfig, load_config as load_data_config
from utils.models import (
    BELIEF_TRAINING_ROOT, SFT_DIR, SFT_LAST_DIR, SFT_RUNS_DIR, TRAINED_FINAL_DIR,
    STUDENT_BELIEF_MODELS, TRAINED_RUN_NAMES, UQ_BACKENDS, UQ_MODEL_ROUTES, resolve_uq_model, rl_run_folder, rl_served_name,
    trained_belief_checkpoint, uq_model_label,
)
from utils.yaml_config import load_sectioned

#: The split trained on and the one that validates it (the prepared samples: one file each).
TRAIN, VAL = TRAINING_SPLITS
#: Starting beliefs of an RL run: the dataset's gold beliefs, or the
#: student's own init call (trained with the chain's advantage).
GOLD_INIT, OWN_INIT = "gold", "own"
RL_BELIEFS = (GOLD_INIT, OWN_INIT)
#: The training run of each RL starting-belief choice: from the base student
#: its folder under BELIEF_TRAINING_ROOT/{student}, served as {student}_{run};
#: from an SFT run a folder of that name in the SFT run's, served as
#: {student}_sft_{name}_{run} (utils.models.TRAINED_BELIEF_RUNS).
RL_RUNS = {GOLD_INIT: "rl", OWN_INIT: "rl_own_init"}
#: The tasks of the one student model (the call kinds of ``chain``: init, update, score).
SFT_TASKS = ("init", "update", "score")
#: The metrics ``sft.select_metric`` and ``rl.select_metric`` may name, each with True when higher
#: is better: the teacher-forced ``val_mean_loss`` (stage sft only), or one of the validation chains' (``shared.validation``):
#: the final score s_T (no prefix) or the rule-based score (``rule_``) against y, the evidence
#: and false uptake of the belief updates, the gate rate.
SELECT_METRICS = {
    "val_mean_loss": False,
    **{f"{prefix}{name}": higher for prefix in ("", "rule_") for name, higher in (
        ("auroc", True), ("auroc_pooled", True), ("brier", False), ("ece", False), ("prr", True),
        ("tau_b", True), ("prr_g_last", True), ("prr_g_traj", True))},
    "evidence_uptake": True, "false_uptake": False, "gate_rate": True,
}
assert set(RL_RUNS.values()) == set(TRAINED_RUN_NAMES)


@dataclass
class SharedConfig:
    # The training data config (data_component.training_runs.config; relative to the repo
    # root): its ``runs`` section names the generated runs training reads
    # (TrainingConfig.runs).
    training_data_config: str = "experiments/configs/training_data.yaml"
    # Teacher belief model (a --uq-model short name of dra_inference, run as --uq-method belief_model):
    # its replies on the train and val splits are the SFT samples (--belief-teacher).
    belief_teacher: str = "qwen3.8_27b"
    # Where the teacher runs (dra_inference's hidden uq_backend: vllm | api); with its name it labels the teacher's runs and files
    # (TrainingConfig.teacher: uq/belief_model/{label}_gold/, samples/{label}/), which
    # the stages samples_prepare, sft and rl read.  vllm: the teacher runs where the
    # student is served.
    teacher_backend: str = "vllm"
    # The student: a local base --uq-model of dra_inference
    # (utils.models.STUDENT_BELIEF_MODELS), the SFT start; its runs are
    # under BELIEF_TRAINING_ROOT/{student} and served as {student}_{run} (--belief-student).
    belief_student: str = "qwen3.5_4b"
    seed: int = 0
    # Longest student sequence (prompt + reply, tokens): longer SFT samples
    # are dropped, an RL prompt longer than this gets an empty reply.
    max_seq_len: int = 32768


@dataclass
class UQStageConfig:
    """Stage teacher: dra_inference --stage uq --uq-method belief_model
    over the generated trajectories of the train and val splits."""
    # Queries the uq stage runs at once (dra_inference's workers override); null = auto.
    workers: Optional[int] = None
    quiet: bool = False


@dataclass
class SamplesPrepareConfig:
    """Stage samples_prepare: what the training stages train on, the SFT
    samples (the teacher's good calls and the gold init of the queries its
    teacher ran on) and the RL episodes, of the train and the val split,
    from the --dataset / --subset of the call.  The rules are
    ``samples_prepare.rules``."""
    # RL train episodes with more search iterations (with a document) than this
    # are left out (null = none): set from the generate stage statistics.
    rl_max_chain_steps: Optional[int] = None
    # Threads replaying the teacher's beliefs (the documents are read from the corpus).
    workers: int = 8


@dataclass
class SFTConfig:
    """Stage sft: one SFT run of the student per call on the prepared samples
    (LoRA, then merged), on one GPU."""
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    # Attention, Gated DeltaNet (Qwen3.5: in_proj_qkv, in_proj_z, out_proj) and
    # MLP projections; names a model lacks are skipped.
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    # The run of a call (the flags --lr, --seed, --epochs): 1e-4, the usual
    # LoRA rate (about 10x a full fine-tune's; Agent-BRACE: 2e-5, full).  The
    # seed sets the LoRA init, the dropout and the sample order.
    learning_rate: float = 1e-4
    seed: int = 0
    # Epochs of the run (fewer with early stopping); the epoch best on
    # select_metric is merged.
    num_epochs: int = 5
    # The share of the queries of the prepared samples a run uses (the flag
    # --fraction; 1: all): the same share of each dataset's queries, in the
    # train and the val set alike, a query with all its samples (sft.select_queries).
    # A shorter run to try settings; below 1 it is part of the run's name.
    query_fraction: float = 1.0
    # Early stopping (the flag --patience): null = off, every epoch trains;
    # n >= 1 = stop after n epochs in a row without a better select_metric
    # (the learning-rate schedule still spans num_epochs; the best epoch is
    # merged either way).  Set, it is part of the run's name (``_p{n}``).
    early_stopping_patience: Optional[int] = None
    # Validation chains, before training and after every epoch (``shared.validation``): the
    # student's own chain (its init call, its updates, the final update and score; greedy, as at
    # inference) on each val RL episode (the frozen agent's val trajectories), on at most
    # val_max_episodes of them (a seeded pick; null = all; 0 = none, then select_metric must be
    # val_mean_loss), on a vLLM engine started for each validation with this share of the GPU.
    val_max_episodes: Optional[int] = None
    val_vllm_gpu_memory_utilization: float = 0.6
    # The metric that picks the epoch merged and drives early stopping (SELECT_METRICS: a metric of
    # the validation chains, e.g. auroc, the mean per-dataset AUROC of s_T; or val_mean_loss, the
    # teacher-forced loss); on a tie the lower Brier score of s_T wins, then the earlier epoch.
    select_metric: str = "auroc"
    # Samples per optimizer step (Agent-BRACE: 32), whatever the GPUs: a run
    # trains on one GPU.
    global_batch_size: int = 32
    warmup_ratio: float = 0.03
    logging_steps: int = 5
    # Times each train sample of a task (init, update, score) is used per
    # epoch (``{task: n}``; a task not listed: 1), to weigh the three tasks
    # of the one model; set from the reply tokens per task (the run's metrics.json).
    task_repeat: Dict[str, int] = field(default_factory=dict)
    # How the samples of a step share a forward pass (the loss is the same):
    # false: padded rows of samples of similar length (the faster here, see
    # the YAML); packed (true): flattened into one row, each sample its own
    # sequence (position ids restart, the attention and the DeltaNet state
    # stop at its end), checked against one row per sample at the start of every run.
    packing: bool = False
    # Tokens of one forward pass (packed: the sum of the lengths; padded:
    # rows x the longest); null = shared.max_seq_len.  A longer sample goes alone.
    max_tokens_per_micro_batch: Optional[int] = None
    # The share of the decoder layers whose activations are recomputed in the
    # backward pass (0-1, evenly spread; true = 1, false = 0): less memory,
    # about a third more compute per checkpointed layer.  null: by the GPU's
    # memory (``common.student.checkpointing_share``).
    gradient_checkpointing: Optional[float] = 1.0


@dataclass
class RLConfig:
    """Stage rl: outcome training on belief chains, a LoRA on the start
    model, on every GPU of the job (``rl.loop``): the expected Brier score
    of the final score's word (a supervised loss) and a group policy
    gradient on the sampled text, reward = 1 - that Brier score."""
    # Starting beliefs: gold (run ``rl``) or own (the student's init call,
    # run ``rl_own_init``) (--beliefs).
    beliefs: str = GOLD_INIT
    # Start model (--init-model): None or the student's name = the base student;
    # or a finished SFT run of the student (e.g. lr0.0001_s0_ep5).  It names the run.
    init_model: Optional[str] = None
    num_iterations: int = 200
    # Episodes per iteration (over all GPUs) and chains per episode (the group:
    # the baseline of a chain's reward is its group's mean).  The chains of a
    # group share one outcome y, so more episodes, not more chains, average
    # the outcome noise out.
    episodes_per_batch: int = 16
    group_size: int = 4
    temperature: float = 0.7
    # The most tokens of a sampled reply (rollout and validation); null = the call's own budget
    # (the update call's: 12288).  Above every reply of the teacher (its longest clean update
    # reply: 3046 tokens), so it cuts runaway replies only, which fail the gate anyway.
    max_reply_tokens: Optional[int] = 4096
    # A training chain stops at its first failed gate (its reward is 0 already) and asks no
    # parse retry (never trained): its calls up to there are trained, it has no final score.
    # false: every chain runs to its final score.  Validation chains always run as at inference.
    stop_failed_chains: bool = True
    # The sampled text (the init and update calls, the final-score reply up to
    # its word) is trained by the policy gradient; false: only the final
    # score's word is trained (the label loss), on the chains the student samples.
    train_belief_text: bool = True
    # The init / update calls of a chain the policy gradient is taken on: a random pick of this
    # many per chain per iteration, their advantage scaled by calls / picked (the same expected
    # gradient, less compute); null = every call.
    text_calls_per_chain: Optional[int] = None
    # The weight of the label loss's gradient next to the policy gradient's.
    label_loss_coef: float = 1.0
    # A fresh LoRA on the start model (its target modules: sft.lora_target_modules), no dropout
    # (the PPO ratio compares the same network).  The rate of LoRA RL and of label-token tuning
    # in the literature: 1e-6 to 3e-5 (Agent-BRACE's belief RL: 1e-5).
    lora_r: int = 64
    lora_alpha: int = 128
    learning_rate: float = 1e-5
    ppo_epochs: int = 1
    # Chains per optimizer step, over all GPUs (all the calls of a chain in one mini-batch).
    ppo_mini_batch_chains: int = 16
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0
    grad_clip: float = 1.0
    # log pi_old: false = recomputed by the trainer before the update (veRL's default); true =
    # vLLM's sampling log-probs (one forward pass less; set it once the gap, logged as
    # rollout_logprob_gap with false, is small on a GPU).
    use_rollout_log_probs: bool = False
    # Tokens of one forward pass (rows x the longest, padded); null = shared.max_seq_len.
    max_tokens_per_micro_batch: Optional[int] = 16384
    gradient_checkpointing: float = 1.0                # the share of the decoder layers (as sft's)
    # Validation (stage sft's validation chains, ``shared.validation``: greedy, from the student's own
    # init call whatever ``beliefs``) before training and every val_every iterations, on at most
    # val_max_episodes episodes (the seeded pick of stage sft; null = all; 0 = none: the last
    # iteration is merged).  select_metric picks the iteration merged (SELECT_METRICS, a metric of
    # the validation chains; on a tie the lower Brier score of s_T wins, then the earlier one).
    val_every: int = 10
    val_max_episodes: Optional[int] = 120
    select_metric: str = "auroc"
    # The vLLM engine on each GPU, next to the trainer (no sleep: a fixed share of the memory).
    vllm_gpu_memory_utilization: float = 0.45
    vllm_max_num_seqs: int = 256
    vllm_enable_prefix_caching: bool = True
    # Resume checkpoint (adapter, optimizer, sampler, best validation) every save_every
    # iterations; a copy of the adapter (adapters/step_{n}) at every validation.
    save_every: int = 1


SECTIONS = {
    "shared": SharedConfig,
    "uq_stage": UQStageConfig,
    "samples_prepare": SamplesPrepareConfig,
    "sft": SFTConfig,
    "rl": RLConfig,
}
#: The section of the training data config read into ``TrainingConfig.runs``
#: (the override keys ``runs.retriever``, ``runs.agent_backend``).
RUNS_SECTION = "runs"


@dataclass
class TrainingConfig:
    shared: SharedConfig = field(default_factory=SharedConfig)
    uq_stage: UQStageConfig = field(default_factory=UQStageConfig)
    samples_prepare: SamplesPrepareConfig = field(default_factory=SamplesPrepareConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    # The generated runs training reads: the ``runs`` section of the training
    # data config (shared.training_data_config), not a section of this file.
    runs: RunsConfig = field(default_factory=RunsConfig)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def teacher(self) -> str:
        """The teacher's label (``utils.models.uq_model_label``: its name on
        its backend, ``qwen3.8_27b_vllm``): its uq runs
        (``uq/belief_model/{label}_gold/``) and prepared samples (``samples/{label}/``)."""
        return uq_model_label(self.shared.belief_teacher, self.shared.teacher_backend)

    @property
    def inference_output(self) -> Path:
        """The root of the inference runs (``RunsConfig.inference_output``)."""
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
    its training data config (``shared.training_data_config``)."""
    data = (yaml.safe_load(Path(path).read_text()) or {}) if path else {}
    items = {f"{s}.{k}": v for s, values in data.items() for k, v in (values or {}).items()}
    runs_overrides = {k: v for k, v in (overrides or {}).items() if k.partition(".")[0] == RUNS_SECTION}
    items.update({k: v for k, v in (overrides or {}).items() if k not in runs_overrides})
    cfg = load_sectioned(TrainingConfig(), SECTIONS, None, items)
    cfg.runs = load_data_config(cfg.shared.training_data_config, runs_overrides).runs
    sh = cfg.shared
    if sh.belief_teacher not in UQ_MODEL_ROUTES:
        raise ValueError(f"shared.belief_teacher: {sh.belief_teacher!r} is no --uq-model name of dra_inference ({sorted(UQ_MODEL_ROUTES)})")
    if sh.teacher_backend not in UQ_BACKENDS:
        raise ValueError(f"shared.teacher_backend: expected one of {list(UQ_BACKENDS)}, got {sh.teacher_backend!r}")
    resolve_uq_model(sh.belief_teacher, sh.teacher_backend)  # a teacher without that route stops
    if sh.belief_student not in STUDENT_BELIEF_MODELS:
        raise ValueError(f"shared.belief_student: {sh.belief_student!r} is no student ({list(STUDENT_BELIEF_MODELS)})")
    if cfg.rl.beliefs not in RL_BELIEFS:
        raise ValueError(f"rl.beliefs: expected one of {list(RL_BELIEFS)}, got {cfg.rl.beliefs!r}")
    repeat = cfg.sft.task_repeat or {}
    if not isinstance(repeat, dict):
        raise ValueError(f"sft.task_repeat: expected a map {{task: n}}, got {repeat!r}")
    unknown = sorted(set(repeat) - set(SFT_TASKS))
    if unknown:
        raise ValueError(f"sft.task_repeat: {unknown} are not tasks ({list(SFT_TASKS)})")
    bad = {k: v for k, v in repeat.items() if not isinstance(v, int) or v < 1}
    if bad:
        raise ValueError(f"sft.task_repeat: a repeat is an integer >= 1, got {bad}")
    cfg.sft.task_repeat = repeat
    sc = cfg.sft
    if isinstance(sc.learning_rate, bool) or not isinstance(sc.learning_rate, (int, float)) or sc.learning_rate <= 0:
        raise ValueError(f"sft.learning_rate: a positive rate, got {sc.learning_rate!r}")
    if isinstance(sc.seed, bool) or not isinstance(sc.seed, int):
        raise ValueError(f"sft.seed: an integer, got {sc.seed!r}")
    sc.learning_rate = float(sc.learning_rate)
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
    if sc.max_tokens_per_micro_batch is not None and sc.max_tokens_per_micro_batch < 1:
        raise ValueError("sft.max_tokens_per_micro_batch must be >= 1 (or null)")
    if sc.select_metric not in SELECT_METRICS:
        raise ValueError(f"sft.select_metric: one of {sorted(SELECT_METRICS)}, got {sc.select_metric!r}")
    if sc.val_max_episodes is not None and (isinstance(sc.val_max_episodes, bool)
                                            or not isinstance(sc.val_max_episodes, int) or sc.val_max_episodes < 0):
        raise ValueError(f"sft.val_max_episodes: null (all) or an integer >= 0, got {sc.val_max_episodes!r}")
    if sc.val_max_episodes == 0 and sc.select_metric != "val_mean_loss":
        raise ValueError(f"sft.val_max_episodes 0 runs no validation chain: sft.select_metric must be val_mean_loss, "
                         f"not {sc.select_metric!r}")
    if not 0 < sc.val_vllm_gpu_memory_utilization < 1:
        raise ValueError("sft.val_vllm_gpu_memory_utilization must be in (0, 1)")
    for section in (sc, cfg.rl):
        if section is sc and sc.gradient_checkpointing is None:
            continue    # by the GPU's memory
        section.gradient_checkpointing = _share(section.gradient_checkpointing,
                                                f"{'sft' if section is sc else 'rl'}.gradient_checkpointing")
    if cfg.samples_prepare.workers < 1:
        raise ValueError("samples_prepare.workers must be >= 1")
    rc = cfg.rl
    if not isinstance(rc.train_belief_text, bool):
        raise ValueError(f"rl.train_belief_text: true or false, got {rc.train_belief_text!r}")
    if rc.group_size < (2 if rc.train_belief_text else 1):
        raise ValueError("rl.group_size must be >= 2 (the group's mean is the baseline of a chain's reward; "
                         ">= 1 with rl.train_belief_text false)")
    if min(rc.num_iterations, rc.episodes_per_batch, rc.ppo_epochs, rc.ppo_mini_batch_chains, rc.lora_r,
           rc.val_every, rc.save_every) < 1:
        raise ValueError("rl.num_iterations, episodes_per_batch, ppo_epochs, ppo_mini_batch_chains, lora_r, "
                         "val_every and save_every must be >= 1")
    if rc.select_metric not in SELECT_METRICS or rc.select_metric == "val_mean_loss":
        raise ValueError(f"rl.select_metric: one of {sorted(m for m in SELECT_METRICS if m != 'val_mean_loss')}, "
                         f"got {rc.select_metric!r}")
    if rc.val_max_episodes is not None and (isinstance(rc.val_max_episodes, bool)
                                            or not isinstance(rc.val_max_episodes, int) or rc.val_max_episodes < 0):
        raise ValueError(f"rl.val_max_episodes: null (all) or an integer >= 0, got {rc.val_max_episodes!r}")
    if rc.max_tokens_per_micro_batch is not None and rc.max_tokens_per_micro_batch < 1:
        raise ValueError("rl.max_tokens_per_micro_batch must be >= 1 (or null)")
    if not 0 < rc.vllm_gpu_memory_utilization < 1:
        raise ValueError("rl.vllm_gpu_memory_utilization must be in (0, 1)")
    return cfg


class RunPaths:
    """The files of the training runs under ``BELIEF_TRAINING_ROOT``
    (``utils.models``): ``samples/{teacher}/`` (stage samples_prepare with
    that teacher: what the training stages train on, for every student),
    and per student
    ``{student}/sft/`` (stage sft: its runs) and ``{student}/rl/`` or
    ``{student}/rl_own_init/`` (stage rl from the base student; from an SFT
    run, the folder of that name in the SFT run's); the ``final/`` of each run is what
    dra_inference serves (``utils.models.TRAINED_BELIEF_RUNS``)."""

    def __init__(self, student: Optional[str] = None, teacher: Optional[str] = None) -> None:
        self.root = BELIEF_TRAINING_ROOT
        self.student = student
        self.teacher = teacher

    def _student(self) -> str:
        if self.student is None:
            raise ValueError("RunPaths without a student has no training run")
        return self.student

    @property
    def samples_dir(self) -> Path:
        if self.teacher is None:
            raise ValueError("RunPaths without a teacher has no prepared samples")
        return self.root / "samples" / self.teacher

    def sft_samples(self, split: str) -> Path:
        """The SFT samples of *split* (train or val)."""
        return self.samples_dir / "sft_samples" / f"{split}.jsonl"

    def rl_episodes(self, split: str) -> Path:
        """The RL episodes of *split* (train or val)."""
        return self.samples_dir / "rl_episodes" / f"{split}.jsonl"

    @property
    def samples_stats(self) -> Path:
        return self.samples_dir / "stats.json"

    @property
    def sft_dir(self) -> Path:
        """The SFT runs of the student: ``runs/{name}/``, ``runs.json``."""
        return self.root / self._student() / SFT_DIR

    @property
    def sft_runs_dir(self) -> Path:
        return self.sft_dir / SFT_RUNS_DIR

    def sft_run_dir(self, name: str) -> Path:
        return self.sft_runs_dir / name

    def sft_run_final(self, name: str) -> Path:
        """The merged model of the best epoch of SFT run *name* (served as ``{student}_sft_{name}``)."""
        return self.sft_run_dir(name) / TRAINED_FINAL_DIR

    def sft_run_last(self, name: str) -> Path:
        """The folder of the last epoch of SFT run *name*: its merged model ``final/`` (served as
        ``{student}_sft_{name}_last``) and LoRA ``adapter/``."""
        return self.sft_run_dir(name) / SFT_LAST_DIR

    def rl_dir(self, beliefs: str, sft_run: Optional[str] = None) -> Path:
        """The RL run of *beliefs* from the base student (*sft_run* None) or from SFT run *sft_run*."""
        return self.root / self._student() / rl_run_folder(RL_RUNS[beliefs], sft_run)

    def rl_final(self, beliefs: str, sft_run: Optional[str] = None) -> Path:
        return trained_belief_checkpoint(self._student(), rl_run_folder(RL_RUNS[beliefs], sft_run))

    def rl_name(self, beliefs: str, sft_run: Optional[str] = None) -> str:
        """The served name of that RL run."""
        return rl_served_name(self._student(), RL_RUNS[beliefs], sft_run)
