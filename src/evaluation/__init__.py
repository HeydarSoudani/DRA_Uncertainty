"""Evaluation of deep-research agent runs: scoring only.

The run's files are written and read by ``utils.run_files``; the evaluation
reads them back and writes its own under ``eval/``.  The groups of the
run's ``metrics.md``, in order (``shared.files.GROUPS``, then the belief
model table, ``shared.files.BELIEF_GROUPS``): one package per
group of the generation, and ``uq`` (mirroring
``uncertainty_quantification``) for those scored per uq run:

    retrieval     Recall@N, Precision@N of the seen documents
    generation    answer accuracy (LLM judge, numeric match) or report nugget
                  coverage (Auto-ARGUE)
    trajectory    searches, tokens, forced answers
    uncertainty   per uq run, its method's scores (and the scores its
                  evaluator fits per run) against correctness, or s_T
                  against nugget coverage
    cost          per uq run, the tokens and LLM calls of its method
    belief init   per belief model run, the silver init's entity precision,
                  recall and F1 (TRQA; names matched with their aliases)
    belief update evidence uptake, false uptake and update issues
    belief score  the belief score vs gold (PRR@0.5 with g_last / g_traj)

Beside them: ``shared`` (what every group uses) and ``runner`` (the
evaluation of a run: which evaluators, in which order).  The overview, the
evaluator interface and how to add one: ``README.md`` in this directory.
"""
