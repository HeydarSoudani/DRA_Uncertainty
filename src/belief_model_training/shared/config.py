"""Settings of belief model training, one section per stage plus ``shared``.

The YAML file (``experiments/configs/belief_training.yaml``) has the same
sections and keys as the dataclasses below, plus the ``data`` section: the
settings of the training dataset build (stages data_prepare and
data_relevance), whose sub-sections are those of
``indexing_corpus_dataset.training_datasets.config``.  An unknown section
or key is an error.  The command line's flags overwrite
their keys (``load_config`` overrides: --belief-teacher, --belief-student,
--init-model, --beliefs).

Hyperparameters follow Agent-BRACE (arXiv 2605.11436): SFT LoRA r 64 /
alpha 128, batch 32, 5 epochs, lr 2e-5 (swept with 1e-4, the usual LoRA rate); RL PPO clip 0.2, dual-clip 3.0,
no critic, group-normalized advantage, temperature 0.7 (RL lr: a LoRA's, see ``RLConfig``).
"""

import dataclasses
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from indexing_corpus_dataset.shared.layout import BUILT_DATASETS
from utils.paths import OUTPUT_ROOT, REPO_ROOT
from utils.models import (
    AGENT_BACKENDS, BELIEF_TRAINING_ROOT, AGENT_MODEL_TO_LLM, SFT_DIR, SFT_SWEEP_DIR, TRAINED_FINAL_DIR,
    STUDENT_BELIEF_MODELS, TRAINED_RUN_NAMES, UQ_BACKENDS, UQ_MODEL_ROUTES, resolve_uq_model, trained_belief_checkpoint, uq_model_label,
)
from utils.yaml_config import load_sectioned

#: Starting beliefs of an RL run: the dataset's gold beliefs, or the
#: student's own init call (trained with the chain's advantage).
GOLD_INIT, OWN_INIT = "gold", "own"
RL_BELIEFS = (GOLD_INIT, OWN_INIT)
#: The training run of each RL starting-belief choice (its folder under
#: BELIEF_TRAINING_ROOT/{student}, and its served name {student}_{run} in
#: utils.models.TRAINED_BELIEF_RUNS).
RL_RUNS = {GOLD_INIT: "rl", OWN_INIT: "rl_own_init"}
#: The file of the SFT sweep naming the run RL starts from (``--stage sft --select``).
SFT_SELECTED_FILE = "selected.json"
#: The tasks of the one student model (the call kinds of ``chain``: init, update, score).
SFT_TASKS = ("init", "update", "score")
#: How a PPO mini-batch's token losses are aggregated (veRL's ``loss_agg_mode``).
LOSS_AGG_MODES = ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean")
assert set(RL_RUNS.values()) == set(TRAINED_RUN_NAMES)


@dataclass
class SharedConfig:
    # Training datasets (stages data_prepare and data_relevance build them;
    # their sft / rl / val splits feed the stages generate to rl).  Their episodes are pooled: one model
    # for every shape.
    training_datasets: List[str] = field(default_factory=lambda: ["infoseek_hard", "trqa_wiki12_val", "trqa_ecommerce_val", "frames", "webshaper", "openresearcher"])
    # The agents an empty --agent-model means (stages generate, teacher, filter,
    # evaluate); the agents trained on are the ones stage filter took.
    agent_models: List[str] = field(default_factory=lambda: ["oss_20b", "glm"])
    retriever: str = "qwen3_emb_4b"
    # Where the agents run (dra_inference --agent-backend: vllm | api); names
    # the inference run directories the stages read (shared.runs.find_run).
    agent_backend: str = "vllm"
    # Teacher belief model (a --uq-model short name of dra_inference, run as --uq-method belief_model):
    # its replies on the sft and val splits are the SFT samples (--belief-teacher).
    belief_teacher: str = "qwen3.8_27b"
    # Where the teacher runs (dra_inference's hidden uq_backend: vllm | api); with its name it labels the teacher's runs and files
    # (TrainingConfig.teacher: uq/belief_model/{label}_gold/, filter/{label}/), which
    # the stages filter, sft and rl read.  vllm: the teacher runs where the
    # student is served and evaluated (uq_stage.eval_backend).
    teacher_backend: str = "vllm"
    # The student: a local base --uq-model of dra_inference
    # (utils.models.STUDENT_BELIEF_MODELS), the SFT start; its runs are
    # under BELIEF_TRAINING_ROOT/{student} and served as {student}_{run} (--belief-student).
    belief_student: str = "qwen3.5_4b"
    # The inference settings of the stages generate, teacher and evaluate
    # (agent, retriever, uq stage); its ``output`` is where the runs are
    # (null = OUTPUT_ROOT).
    inference_config: str = "experiments/configs/dra_inference.yaml"
    seed: int = 0
    # Longest student sequence (prompt + reply, tokens): longer SFT samples
    # are dropped, an RL prompt longer than this gets an empty reply.
    max_seq_len: int = 32768


@dataclass
class GenerateConfig:
    """Stage generate: dra_inference --stage generate on a split (the agents'
    trajectories and the correctness y of their answers)."""
    # Query threads of the generate stage (dra_inference's workers override; null = auto).
    workers: Optional[int] = None
    quiet: bool = False


@dataclass
class UQStageConfig:
    """Stages teacher and evaluate: dra_inference --stage uq --uq-method
    belief_model over the generated trajectories (teacher: on the sft and
    val splits; evaluate: the belief model evaluated)."""
    # Queries the uq stage runs at once (dra_inference's workers override); null = auto.
    workers: Optional[int] = None
    quiet: bool = False
    # Where stage evaluate runs the evaluated belief model (dra_inference's
    # hidden uq_backend: vllm | api; a trained model: vllm only).
    # The teacher's is shared.teacher_backend.
    eval_backend: str = "vllm"


@dataclass
class FilterConfig:
    """Stage filter: what the training stages train on, the SFT samples
    (sft, val: the teacher's good calls and the gold init of every query)
    and the RL episodes (rl, val; with the teacher's labels), from the
    --dataset / --subset of the call.  The rules are ``filtering.rules``."""
    # RL episodes with more search iterations (with a document) than this
    # are left out (null = none): set from the generate stage statistics.
    rl_max_chain_steps: Optional[int] = None
    # Threads replaying the teacher's beliefs (the documents are read from the corpus).
    workers: int = 8


@dataclass
class SFTConfig:
    """Stage sft: a sweep of SFT runs of the student on the filtered samples
    (LoRA, then merged), one run per (learning rate, seed), one GPU each."""
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    # Attention, Gated DeltaNet (Qwen3.5: in_proj_qkv, in_proj_z, out_proj) and
    # MLP projections; names a model lacks are skipped.
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    # The sweep: one run per (learning rate, seed).  2e-5: Agent-BRACE; 1e-4:
    # the usual LoRA rate (about 10x a full fine-tune's).  The seed sets the
    # LoRA init, the dropout and the sample order.
    learning_rates: List[float] = field(default_factory=lambda: [2e-5, 1e-4])
    seeds: List[int] = field(default_factory=lambda: [0, 1])
    # Upper bound: the epoch with the lowest validation loss is merged.
    num_epochs: int = 5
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
    # Recompute the activations in the backward pass (less memory, about a
    # third more compute; off, Qwen3.5-4B runs out of memory above ~8k tokens per pass).
    gradient_checkpointing: bool = True


@dataclass
class RLConfig:
    """Stage rl: GRPO over belief chains, reward = Brier of the final score;
    a LoRA on the start model, on every GPU of the job (``rl.loop``)."""
    # Starting beliefs: gold (run ``rl``) or own (the student's init call,
    # run ``rl_own_init``) (--beliefs).
    beliefs: str = GOLD_INIT
    # Start checkpoint; null = the selected SFT sweep run (``--stage sft --select``) (--init-model).
    init_model: Optional[str] = None
    num_iterations: int = 200
    # Episodes per iteration (over all GPUs), chains per episode (the GRPO
    # group), and final-score replies per chain (each scored; their mean is the chain's reward).
    episodes_per_batch: int = 8
    group_size: int = 8
    scorer_samples: int = 4
    temperature: float = 0.7
    # Rollouts per iteration to replace groups whose chains all have the same reward.
    refill_rounds: int = 2
    # A fresh LoRA on the start model (its target modules: sft.lora_target_modules), no dropout
    # (the PPO ratio compares the same network); the usual LoRA rate, about 10x a full fine-tune's
    # (Agent-BRACE, full: 1e-5).
    lora_r: int = 64
    lora_alpha: int = 128
    learning_rate: float = 1e-4
    ppo_epochs: int = 1
    # Chains per optimizer step, over all GPUs (all the calls of a chain in one mini-batch).
    ppo_mini_batch_chains: int = 16
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0
    # token-mean | seq-mean-token-sum | seq-mean-token-mean, over a mini-batch of every GPU.
    loss_agg_mode: str = "token-mean"
    grad_clip: float = 1.0
    # KL to the start model (the LoRA switched off: no second model).
    use_kl_loss: bool = False
    kl_loss_coef: float = 0.001
    kl_loss_type: str = "low_var_kl"
    # log pi_old: false = recomputed by the trainer before the update (veRL's default); true =
    # vLLM's sampling log-probs (one forward pass less; the gap is logged as rollout_logprob_gap).
    use_rollout_log_probs: bool = False
    # Tokens of one forward pass (rows x the longest, padded); null = shared.max_seq_len.
    max_tokens_per_micro_batch: Optional[int] = 16384
    gradient_checkpointing: bool = True
    # Validation (greedy chains on the val episodes; selects the merged model
    # by s_T AUROC) before training and every val_every iterations, on at most
    # val_max_episodes episodes (a seeded pick; null = all).
    val_every: int = 10
    val_max_episodes: Optional[int] = 120
    # The vLLM engine on each GPU, next to the trainer (no sleep: a fixed share of the memory).
    vllm_gpu_memory_utilization: float = 0.45
    vllm_max_num_seqs: int = 256
    vllm_enable_prefix_caching: bool = True
    # Resume checkpoint (adapter, optimizer, sampler, best validation) and a
    # copy of the adapter (adapters/step_{n}) every save_every iterations.
    save_every: int = 10


SECTIONS = {
    "shared": SharedConfig,
    "generate": GenerateConfig,
    "uq_stage": UQStageConfig,
    "filter": FilterConfig,
    "sft": SFTConfig,
    "rl": RLConfig,
}
#: The section with the dataset build settings (stages data_prepare, data_relevance).
DATA_SECTION = "data"


@dataclass
class TrainingConfig:
    shared: SharedConfig = field(default_factory=SharedConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)
    uq_stage: UQStageConfig = field(default_factory=UQStageConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    # The ``data`` section as written (stages data_prepare, data_relevance hand it to the build).
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def teacher(self) -> str:
        """The teacher's label (``utils.models.uq_model_label``: its name on
        its backend, ``qwen3.8_27b_vllm``): its uq runs
        (``uq/belief_model/{label}_gold/``) and filter files (``filter/{label}/``)."""
        return uq_model_label(self.shared.belief_teacher, self.shared.teacher_backend)

    @property
    def inference_config_path(self) -> Path:
        path = Path(self.shared.inference_config)
        return path if path.is_absolute() else REPO_ROOT / path

    @property
    def inference_output(self) -> Path:
        """The root of the inference runs: ``output`` of the inference
        config (null = OUTPUT_ROOT; relative to the repo root)."""
        data = yaml.safe_load(self.inference_config_path.read_text()) or {}
        return REPO_ROOT / data["output"] if data.get("output") else OUTPUT_ROOT

    def build_config(self):
        """The dataset build settings of the ``data`` section
        (``training_datasets.config.load_config``, with its checks)."""
        from indexing_corpus_dataset.training_datasets.config import load_config as load_build_config

        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            yaml.safe_dump(self.data, f)
            f.flush()
            return load_build_config(f.name)


def load_config(path: Optional[str], overrides: Optional[Dict[str, Any]] = None) -> TrainingConfig:
    """The config of *path* (YAML; None = the defaults), then *overrides*
    (``{"section.key": value}``, the command line's flags)."""
    data = (yaml.safe_load(Path(path).read_text()) or {}) if path else {}
    build = data.pop(DATA_SECTION, None) or {}
    items = {f"{s}.{k}": v for s, values in data.items() for k, v in (values or {}).items()}
    items.update(overrides or {})
    cfg = load_sectioned(TrainingConfig(), SECTIONS, None, items)
    cfg.data = build
    sh = cfg.shared
    unknown = sorted(set(sh.training_datasets) - BUILT_DATASETS)
    if unknown:
        raise ValueError(f"shared.training_datasets: {unknown} are not training datasets ({sorted(BUILT_DATASETS)})")
    unknown = sorted(set(sh.agent_models) - set(AGENT_MODEL_TO_LLM))
    if unknown:
        raise ValueError(f"shared.agent_models: unknown agents {unknown}")
    if sh.agent_backend not in AGENT_BACKENDS:
        raise ValueError(f"shared.agent_backend: expected one of {list(AGENT_BACKENDS)}, got {sh.agent_backend!r}")
    if sh.belief_teacher not in UQ_MODEL_ROUTES:
        raise ValueError(f"shared.belief_teacher: {sh.belief_teacher!r} is no --uq-model name of dra_inference ({sorted(UQ_MODEL_ROUTES)})")
    if sh.teacher_backend not in UQ_BACKENDS:
        raise ValueError(f"shared.teacher_backend: expected one of {list(UQ_BACKENDS)}, got {sh.teacher_backend!r}")
    resolve_uq_model(sh.belief_teacher, sh.teacher_backend)  # a teacher without that route stops
    if cfg.uq_stage.eval_backend not in UQ_BACKENDS:
        raise ValueError(f"uq_stage.eval_backend: expected one of {list(UQ_BACKENDS)}, "
                         f"got {cfg.uq_stage.eval_backend!r}")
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
    if not sc.learning_rates or any(not isinstance(lr, (int, float)) or lr <= 0 for lr in sc.learning_rates):
        raise ValueError(f"sft.learning_rates: a non-empty list of positive rates, got {sc.learning_rates!r}")
    if not sc.seeds or any(not isinstance(s, int) for s in sc.seeds):
        raise ValueError(f"sft.seeds: a non-empty list of integers, got {sc.seeds!r}")
    sc.learning_rates = [float(lr) for lr in dict.fromkeys(sc.learning_rates)]
    sc.seeds = list(dict.fromkeys(sc.seeds))
    if sc.global_batch_size < 1 or sc.num_epochs < 1:
        raise ValueError("sft.global_batch_size and sft.num_epochs must be >= 1")
    if sc.max_tokens_per_micro_batch is not None and sc.max_tokens_per_micro_batch < 1:
        raise ValueError("sft.max_tokens_per_micro_batch must be >= 1 (or null)")
    if cfg.filter.workers < 1:
        raise ValueError("filter.workers must be >= 1")
    if cfg.rl.group_size < 2 or cfg.rl.scorer_samples < 1:
        raise ValueError("rl.group_size must be >= 2 and rl.scorer_samples >= 1")
    rc = cfg.rl
    if rc.loss_agg_mode not in LOSS_AGG_MODES:
        raise ValueError(f"rl.loss_agg_mode: expected one of {list(LOSS_AGG_MODES)}, got {rc.loss_agg_mode!r}")
    if min(rc.num_iterations, rc.episodes_per_batch, rc.ppo_epochs, rc.ppo_mini_batch_chains, rc.lora_r,
           rc.val_every, rc.save_every) < 1:
        raise ValueError("rl.num_iterations, episodes_per_batch, ppo_epochs, ppo_mini_batch_chains, lora_r, "
                         "val_every and save_every must be >= 1")
    if rc.max_tokens_per_micro_batch is not None and rc.max_tokens_per_micro_batch < 1:
        raise ValueError("rl.max_tokens_per_micro_batch must be >= 1 (or null)")
    if not 0 < rc.vllm_gpu_memory_utilization < 1:
        raise ValueError("rl.vllm_gpu_memory_utilization must be in (0, 1)")
    return cfg


class RunPaths:
    """The files of the training runs under ``BELIEF_TRAINING_ROOT``
    (``utils.models``): ``stats/`` (stage generate statistics),
    ``filter/{teacher}/`` (stage filter with that teacher: what the
    training stages train on, for every student), and per student
    ``{student}/sft/`` (stage sft: the sweep's runs, the one rl starts from) and ``{student}/rl/`` or
    ``{student}/rl_own_init/`` (stage rl); the ``final/`` of each run is what
    dra_inference serves (``utils.models.TRAINED_BELIEF_RUNS``)."""

    def __init__(self, student: Optional[str] = None, teacher: Optional[str] = None) -> None:
        self.root = BELIEF_TRAINING_ROOT
        self.stats_dir = self.root / "stats"
        self.student = student
        self.teacher = teacher

    def _student(self) -> str:
        if self.student is None:
            raise ValueError("RunPaths without a student has no training run")
        return self.student

    @property
    def filter_dir(self) -> Path:
        if self.teacher is None:
            raise ValueError("RunPaths without a teacher has no filter files")
        return self.root / "filter" / self.teacher

    def sft_samples(self, split: str) -> Path:
        """The SFT samples of *split* (sft: the train set, val)."""
        return self.filter_dir / "sft_samples" / f"{split}.jsonl"

    def rl_episodes(self, split: str) -> Path:
        """The RL episodes of *split* (rl: the train set, val)."""
        return self.filter_dir / "rl_episodes" / f"{split}.jsonl"

    @property
    def filter_stats(self) -> Path:
        return self.filter_dir / "stats.json"

    @property
    def sft_dir(self) -> Path:
        """The SFT sweep of the student: ``runs/{name}/``, ``selected.json``, ``sweep.json``."""
        return self.root / self._student() / SFT_DIR

    def sft_run_dir(self, name: str) -> Path:
        return self.sft_dir / SFT_SWEEP_DIR / name

    @property
    def sft_selected(self) -> Path:
        return self.sft_dir / SFT_SELECTED_FILE

    def sft_run_final(self, name: str) -> Path:
        """The merged model of sweep run *name* (served as ``{student}_sft_{name}``)."""
        return self.sft_run_dir(name) / TRAINED_FINAL_DIR

    @property
    def sft_selected_run(self) -> Optional[str]:
        """The sweep run RL starts from (``--stage sft --select``), or None."""
        try:
            return json.loads(self.sft_selected.read_text())["run"]
        except FileNotFoundError:
            return None

    @property
    def sft_final(self) -> Optional[Path]:
        """The merged model of the selected sweep run, the RL start (None: no run selected)."""
        run = self.sft_selected_run
        return self.sft_run_final(run) if run is not None else None

    def rl_dir(self, beliefs: str) -> Path:
        return self.root / self._student() / RL_RUNS[beliefs]

    def rl_final(self, beliefs: str) -> Path:
        return trained_belief_checkpoint(self._student(), RL_RUNS[beliefs])
