"""Training of the uncertainty-aware deep research agent, one stage per call
(``experiments/training/train_dra_model.py``).

The agent (``deep_research_agents.agents.belief_dra``) thinks, searches and
reads, and after every search is shown the belief a frozen belief model holds
(a ``<belief_state>`` block).  Only the agent is trained; the belief model
(``shared.belief_model``, a ``--uq-model`` of dra_inference, base or trained)
is never updated.  ``shared.belief_model: none`` trains the same agent
without the block: the control of the same budget.

    teacher          dra_inference --stage generate with the teacher agent
                     (``shared.dra_teacher``) beside the belief model on the
                     train and val splits of the training datasets: its
                     trajectories, each query's conversation as sent
                     (``chat/{qid}.json``) and the correctness y of its answer
    samples_prepare  what is trained on (CPU): the SFT samples (the teacher's
                     conversations that pass the rules: answered by itself,
                     judged correct, every turn one action, no search asked
                     twice, within the search cap) and the RL questions (every
                     query of the split with a gold answer)
    sft              one LoRA SFT run of the student (``shared.dra_student``)
                     on the SFT samples: the loss on the agent's turns only
                     (its reasoning and its action), never on the passages or
                     the belief block; the epoch with the lowest validation
                     loss is merged and served
    rl               outcome training on live rollouts: the student runs the
                     inference agent itself on a vLLM engine in this process,
                     with the run's retriever and the belief model; reward =
                     the answer judged correct, of a trajectory that ended by
                     its own answer; group policy gradient (PPO clip) on its
                     turns

Evaluation is no stage: dra_inference --agent-model {student}_sft_{run}
(or ..._rl) --belief-model {the run's} on a split.

Shared across stages (shared/):
    config      settings (experiments/configs/dra_training.yaml; the datasets,
                retriever and inference config: the training data config), run paths
    runs        the teacher's run directories and what stage samples_prepare reads from them
    prompt      the student's prompt and tokens of a conversation (native
                reasoning on), the agent's turns as the labels
    train_log   the names of a run's log files

The agent, the belief model and dra_inference are used as they are: a rollout
of stage rl is the inference agent with a sampling client
(``rl.rollout.EngineGenerator``).  What knows nothing of the agent is in
``training_component.common``, shared with the belief model's training.
"""
