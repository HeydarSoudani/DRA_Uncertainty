"""Stage sft: one SFT run of the student per call on the teacher's good calls
(Agent-BRACE's belief SFT: completion-only loss, LoRA, merged into full
weights).

The samples are stage samples_prepare's (``samples/{teacher}/sft_samples/train.jsonl``,
the train set, and ``sft_samples/val.jsonl``, the val set; its stats in
``samples/{teacher}/stats.json``).  The input is the chat-template prompt the
inference belief model sends, then the reply and the end-of-turn token; the
loss is on the reply and end-of-turn token only.  One student for the three
tasks (init, update, score: each has its own prompt); ``sft.task_repeat``
weighs them.

The run is ``sft.learning_rate``, ``sft.seed`` and ``sft.num_epochs`` (the
flags --lr, --seed, --epochs), named ``lr{lr}_s{seed}_ep{epochs}``
(``runs``), on the job's GPU (the first one when it has several).  With
``sft.query_fraction`` below 1 (the flag --fraction) it uses that share of
the queries of each dataset, train and val alike (a shorter run to try
settings; ``runs.select_queries``), and its name ends with the share
(``..._q25``).  With ``sft.early_stopping_patience`` set (the flag
--patience) it stops after that many epochs without a better
``sft.select_metric``, and its name ends with the patience (``..._p1``).

The epoch merged is the best on ``sft.select_metric``: by default
``auroc``, the mean per-dataset AUROC of s_T of the validation chains (the
student's own belief chains on the val RL episodes, run after every epoch
on a vLLM engine started for them; ``shared.validation``); ``val_mean_loss``
picks by the teacher-forced validation loss.  A
finished run is not trained again; a stopped or failed one resumes from its
last epoch; a run another job holds stops the call.

Each finished run is served as ``{student}_sft_{run}`` (its best epoch) and
``{student}_sft_{run}_last`` (its last epoch): compare the runs
with dra_inference's uq stage on the val split; stage rl starts from one with
``--init-model {run}``.

Outputs (``{student}/sft/``): ``runs/{run}/`` (``trainer``), ``samples.json``
(the samples, dropped samples and reply tokens per set and task, written
before training: what ``sft.task_repeat`` is set from; those of every
query, so written by the runs on all of them only), ``runs.json`` (one
row per run of the student).
"""

from utils.models import student_weights

from ..samples_prepare.run import read_samples_stats
from ..shared.config import SFT_TASKS, TRAIN, RunPaths, TrainingConfig
from .runs import (
    DONE, LOCK_FILE, RUNS_FILE, SAMPLES_FILE, check_fingerprint, claim, data_digests, fingerprint, format_rows,
    mark_failed, read_json, release, remove_leftovers, run_spec, run_status, write_json, write_summary,
)

TAG = "[stage sft]"


def _summary(cfg: TrainingConfig, paths: RunPaths) -> None:
    rows = write_summary(cfg, paths)
    print(f"{TAG} runs of {cfg.shared.belief_student} ({paths.sft_dir / RUNS_FILE}):\n{format_rows(rows)}",
          flush=True)


def run_sft(cfg: TrainingConfig) -> None:
    paths = RunPaths(cfg.shared.belief_student, cfg.teacher)
    spec = run_spec(cfg)
    run_dir = paths.sft_run_dir(spec.name)
    samples_stats = read_samples_stats(cfg, paths, TAG)
    train_file = paths.sft_samples(TRAIN)
    if not train_file.exists() or train_file.stat().st_size == 0:
        raise SystemExit(f"{TAG} no train sample in {train_file}: run the stages generate "
                         "(create_training_data.py) and teacher on the train and val splits, then samples_prepare")
    digests = data_digests(paths)
    fp = fingerprint(cfg, paths, digests)
    check_fingerprint(run_dir, fp)  # a run of other settings or samples stops the stage before any training
    status = run_status(run_dir)
    if status == DONE:
        remove_leftovers(run_dir)
        print(f"{TAG} run {spec.name} is already done ({paths.sft_run_final(spec.name)})", flush=True)
        _summary(cfg, paths)
        return
    from training_component.common.student import visible_gpus

    gpus = visible_gpus()
    if not gpus:
        raise SystemExit(f"{TAG} no GPU: stage sft trains on a GPU")
    if not claim(run_dir):
        raise SystemExit(f"{TAG} run {spec.name} is being trained by {read_json(run_dir / LOCK_FILE)}: "
                         "wait for that job, or cancel it")
    print(f"{TAG} run {spec.name} (learning rate {spec.learning_rate:g}, seed {spec.seed}, {spec.num_epochs} "
          f"epochs" + (f", early stop after {spec.patience} without a gain" if spec.patience is not None else "")
          + (f", {100 * spec.query_fraction:g}% of the queries" if spec.query_fraction < 1 else "")
          + f") on GPU {gpus[0]}" + (f" (the job has {len(gpus)}; one is used)" if len(gpus) > 1 else "")
          + (f" ({status} before: resumed from its last epoch)" if status else ""), flush=True)

    from training_component.common.student import load_processor, quiet_libraries
    from .trainer import describe_counts, load_sample_sets, train_run

    quiet_libraries()
    try:
        processor = load_processor(student_weights(cfg.shared.belief_student))
        sets = load_sample_sets(processor, paths, cfg.shared.max_seq_len, spec.query_fraction, cfg.shared.seed)
        unvalidated = [t for t in SFT_TASKS if sets.train.get(t) and not sets.val.get(t)]
        if unvalidated and any(sets.val.values()):
            print(f"{TAG} warning: no val sample of {', '.join(unvalidated)}"
                  + (f" at {100 * spec.query_fraction:g}% of the queries" if spec.query_fraction < 1 else "")
                  + ": val_mean_loss is over the other tasks only", flush=True)
        if spec.query_fraction >= 1:
            # Before any training: the counts sft.task_repeat is set from (those of every query).
            write_json(paths.sft_dir / SAMPLES_FILE, {"max_seq_len": cfg.shared.max_seq_len,
                                                      "samples_sha256": digests, **sets.counts()})
            print(describe_counts(sets, paths.sft_dir / SAMPLES_FILE), flush=True)
        train_run(cfg, spec, paths, processor, sets, fp, samples_stats)
    except BaseException as exc:
        mark_failed(run_dir, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        release(run_dir)

    _summary(cfg, paths)
    print(f"{TAG} compare the finished runs with dra_inference --stage uq --uq-method belief_model --uq-model "
          f"{cfg.shared.belief_student}_sft_{{run}} (the best epoch) or ..._sft_{{run}}_last (the last epoch) on the val split, then --stage rl --init-model {{run}}", flush=True)
