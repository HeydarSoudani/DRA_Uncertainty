"""The generated runs of the training datasets: what every training
pipeline starts from (the belief model's, ``training_component.belief_model``; the
deep research agent's, to come).  The last of the three stages of
``experiments/training/create_training_data.py --stage NAME``:

    data_prepare    the questions of a training dataset worth its gold
                    annotation (``data_component.training_datasets``)
    data_relevance  its gold annotation, qrels and train / val split
                    (``data_component.training_datasets``)
    generate        dra_inference --stage generate on a split: the frozen
                    agents' trajectories and the judged correctness of
                    their answers (generate, stats; here)

The train / val split is made by data_relevance, so every training pipeline
holds out the same queries; a pipeline trains on ``train`` in each of its phases.

    config      settings (experiments/configs/training_data.yaml): the
                runs (datasets, agents, retriever, agent backend), stage
                generate, and the ``data`` section it hands to the dataset
                build
    generate    stage generate
    stats       the statistics of the generated runs
    inference   dra_inference as a child process
    runs        the generated runs and their episodes, their documents
    cli         what the training scripts' command lines share

Nothing here knows a training pipeline: the pipelines import from here,
never the reverse.
"""
