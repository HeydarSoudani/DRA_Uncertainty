"""Belief model training (agent frozen): SFT on a teacher's calls as Agent-BRACE
(arXiv 2605.11436), then outcome training of our own (Agent-BRACE trains an
agent's belief module, not a predictor of the answer's correctness).

One student model (``shared.belief_student``, Qwen3.5-4B) learns the belief model's
calls with the inference prompts: belief update, final score, and belief
init (SFT: the teacher's good update and score calls, the gold beliefs as
the init targets; RL: the own-init run).  Eight stages,
``experiments/training/train_belief_model.py --stage NAME``:

    data_prepare    the questions of a training dataset worth its gold
                    annotation (indexing_corpus_dataset.training_datasets)
    data_relevance  its gold annotation, qrels and sft / rl / val splits
                    (indexing_corpus_dataset.training_datasets)
    generate        dra_inference --stage generate on a split (trajectories/)
    teacher         dra_inference --stage uq --uq-method belief_model with the
                    teacher on sft and val (teacher/)
    filter          what is trained on: SFT samples from the teacher's gated
                    replies, RL episodes (filtering/)
    sft             LoRA SFT on the filtered samples, merged (sft/)
    rl              outcome training on belief chains of the filtered
                    episodes: a Brier loss on the final score's word and a
                    group policy gradient (GRPO without the std
                    normalization) on the sampled text, reward = 1 - that
                    Brier score behind a format gate (rl/, shared/reward.py)

Evaluation is no stage: dra_inference --stage uq --uq-method belief_model
--uq-model {trained model} on a generated run (the training README).

Shared across stages (shared/):
    config      settings (experiments/configs/belief_training.yaml), run paths
    runs        the episodes of the generated runs, their documents
    chain       one chain = the inference BeliefModel with a recording client
    reward      gate and Brier reward
    student     chat prompt, weights, tokenization
    inference   dra_inference child process; the uq method of training
                (UQ_METHOD = belief_model) and its files, the baselines run
                next to it (BASELINE_UQ_METHODS = verbalized_confidence)

The belief model, the agents and dra_inference are used as they are.
Training uses one uncertainty method only, the belief model
(``uncertainty_quantification.methods.belief_model``): stage teacher
runs it through dra_inference's uq stage (with the agent's
verbalized confidence as a baseline, read by no training stage), and a chain is the
same ``BeliefModel``, built by the same ``build_belief_model``, with only
its LLM client swapped.
"""
