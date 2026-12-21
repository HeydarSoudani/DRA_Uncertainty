"""Training code shared by the belief model's training
(``training_component.belief_model``) and the uncertainty-aware agent's
(``training_component.dra_model``): nothing here knows what is trained.

    student.py     the student's weights, LoRA files, tokenizer and merged weights
    batching.py    optimizer steps, micro-batches and the reply-token loss (padded or packed)
    ppo.py         the dual-clip PPO policy loss per token
    dist.py        the ranks of a multi-GPU run (one process per GPU)
    engine.py      the student on an in-process vLLM engine, with weight sync
    train_log.py   the jsonl logs of a run (append, cut on resume)
    run_files.py   a run folder's lock, status and file names
    checkpoint.py  an SFT run's checkpoints, merged model and optimizer-step passes
"""
