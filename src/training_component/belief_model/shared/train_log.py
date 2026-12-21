"""The per-item logs of a training run, in its ``train_log/`` folder, for
plots and analysis after the run (the run's summary files stay at its top).

* stage sft (``{student}/sft/runs/{name}/train_log/``): ``steps.jsonl``,
  one row per logged optimizer step; ``val_scores.jsonl``, one row per val
  score sample and epoch (the student's distribution over the words of the
  scale where the teacher's reply writes its word; ``sft.score_check``);
  ``val_chains.jsonl``, one row per validation chain and epoch, and
  ``val_chain_samples.jsonl``, the replies of a few fixed validation chains
  at every epoch (``shared.validation``);
* stage rl (the RL run's folder, ``train_log/``): ``chains.jsonl``, one row
  per training chain; ``validation_rows.jsonl``, one row per val chain and
  validation; ``validation_samples.jsonl``, the replies of a few fixed val
  chains at every validation (``rl.chain_log``; the validation's rows:
  ``shared.validation``, as stage sft's).

Every row carries its step, epoch or iteration: a resumed run drops the
rows after its checkpoint (``training_component.common.train_log.drop_rows_after``)
and writes them again.  This module names the files; the helpers that write
them are ``training_component.common.train_log``'s.
"""

SFT_STEPS, SFT_VAL_SCORES = "steps.jsonl", "val_scores.jsonl"
SFT_VAL_CHAINS, SFT_VAL_CHAIN_SAMPLES = "val_chains.jsonl", "val_chain_samples.jsonl"
#: The files of stage sft cut by epoch when a run resumes.
SFT_EPOCH_FILES = (SFT_VAL_SCORES, SFT_VAL_CHAINS, SFT_VAL_CHAIN_SAMPLES)
RL_CHAINS, RL_VAL_ROWS, RL_VAL_SAMPLES = "chains.jsonl", "validation_rows.jsonl", "validation_samples.jsonl"
#: The files of stage rl (a resumed run cuts them all by iteration).
RL_FILES = (RL_CHAINS, RL_VAL_ROWS, RL_VAL_SAMPLES)
