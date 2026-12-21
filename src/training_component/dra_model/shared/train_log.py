"""The log files of the agent's training runs, in a run's ``train_log/``
folder (written with ``training_component.common.train_log``).

* stage sft: ``steps.jsonl``, one row per logged optimizer step;
* stage rl: ``trajectories.jsonl``, one row per training trajectory (its
  dataset and query id, turns, turns cut at the token cap, searches, how it
  ended, its answer, reward and advantage);
  ``validation_rows.jsonl``, one row per validation trajectory and validation.
"""

SFT_STEPS = "steps.jsonl"
RL_TRAJECTORIES, RL_VAL_ROWS = "trajectories.jsonl", "validation_rows.jsonl"
#: The files of stage rl (a resumed run cuts them all by iteration).
RL_FILES = (RL_TRAJECTORIES, RL_VAL_ROWS)
