"""Belief model training (agent frozen): SFT on a teacher's calls as Agent-BRACE
(arXiv 2605.11436), then outcome training of our own (Agent-BRACE trains an
agent's belief module, not a predictor of the answer's correctness).

One student model (``shared.belief_student``, Qwen3.5-4B) learns the belief model's
calls with the inference prompts: belief update, final score, and belief
init (SFT: the teacher's good update and score calls, the gold beliefs as
the init targets; RL: the own-init run).  It trains on the training data
every pipeline shares (``data_component``, ``experiments/training/create_training_data.py``:
the training datasets with their train / val split, and the frozen agents'
generated runs on them).  Four stages,
``experiments/training/train_belief_model.py --stage NAME``:

    teacher          dra_inference --stage uq --uq-method belief_model with
                     the teacher over the generated runs: the val split, and
                     the train queries that get SFT samples (teacher/)
    samples_prepare  what is trained on, from the train split (and, to
                     validate, the val split): SFT samples from the
                     teacher's gated replies, RL episodes (samples_prepare/)
    sft              LoRA SFT on the prepared samples, merged (sft/)
    rl               outcome training on belief chains of the prepared
                     episodes: a Brier loss on the final score's word and a
                     group policy gradient (GRPO without the std
                     normalization) on the sampled text, reward = 1 - that
                     Brier score behind a format gate (rl/, shared/reward.py)

The train split feeds both phases: SFT learns the teacher's transitions on
the queries the teacher ran on, RL the outcome on every generated query;
their inputs and targets differ, so a query may serve both.  The val split
is trained on by neither.

Evaluation is no stage: dra_inference --stage uq --uq-method belief_model
--uq-model {trained model} on a generated run (the training README).

Shared across stages (shared/):
    config      settings (experiments/configs/belief_training.yaml; the
                generated runs: the training data config), run paths
    runs        the episodes of the generated runs with their gold beliefs
    chain       one chain = the inference BeliefModel with a recording client
    reward      gate and Brier reward
    inference   the dra_inference call of stage teacher; the uq method of
                training (UQ_METHOD = belief_model) and its files, the
                baselines run next to it (BASELINE_UQ_METHODS =
                verbalized_confidence)

What knows nothing of the belief model is in ``training_component.common``, shared
with the agent's training (``training_component.dra_model``): the student's weights and
tokenization, the batches and their loss, the PPO loss, the ranks of a
multi-GPU run, the vLLM rollout engine and the log helpers.

The belief model, the agents and dra_inference are used as they are.
Training uses one uncertainty method only, the belief model
(``uncertainty_quantification.methods.belief_model``): stage teacher
runs it through dra_inference's uq stage (with the agent's
verbalized confidence as a baseline, read by no training stage), and a chain is the
same ``BeliefModel``, built by the same ``build_belief_model``, with only
its LLM client swapped.
"""
