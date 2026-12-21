"""What every training stage uses.

    config      settings (experiments/configs/belief_training.yaml; the
                generated runs: the training data config), run paths
    runs        the episodes of the generated runs with their gold beliefs
    chain       one chain = the inference BeliefModel with a recording client
    reward      gate and Brier reward
    prompt      the student's chat prompt (native reasoning off) and tokens of one call
    inference   the dra_inference call of stage teacher

Nothing here knows a stage: the stages import from here, never the reverse.
(The config's ``shared`` section is the settings counterpart: the settings
every stage reads.)
"""
