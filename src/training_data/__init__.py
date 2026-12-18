"""Training data creation: what every training pipeline starts from (the
belief model's, ``belief_model_training``; the deep research agent's, to
come).  Three stages, ``experiments/training/create_training_data.py
--stage NAME``:

    data_prepare    the questions of a training dataset worth its gold
                    annotation (indexing_corpus_dataset.training_datasets)
    data_relevance  its gold annotation, qrels and train / val split
                    (indexing_corpus_dataset.training_datasets)
    generate        dra_inference --stage generate on a split: the frozen
                    agents' trajectories and the judged correctness of
                    their answers (generate, stats)

The train / val split is made here, so every training pipeline holds out
the same queries; a pipeline trains on ``train`` in each of its phases.

    config      settings (experiments/configs/training_data.yaml): the
                runs (datasets, agents, retriever, agent backend), the
                dataset build, stage generate
    build       stages data_prepare and data_relevance
    generate    stage generate
    stats       the statistics of the generated runs
    inference   dra_inference as a child process
    runs        the generated runs and their episodes, their documents
    cli         what the training scripts' command lines share

Nothing here knows a training pipeline: the pipelines import from here,
never the reverse.
"""
