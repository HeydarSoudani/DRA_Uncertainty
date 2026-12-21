"""Training of the students, one package per trained model.

    common/        what both trainings share: student loading, batching, PPO,
                   multi-GPU ranks, the rollout engine, checkpoints, run files
    belief_model/  the belief model (teacher, samples_prepare, sft, rl)
    dra_model/     the uncertainty-aware agent (teacher, samples_prepare, sft, rl)
"""
