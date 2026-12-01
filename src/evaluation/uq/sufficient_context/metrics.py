"""The names of the Sufficient Context evaluation's own row: the matched
baseline of the selective-generation score (group ``uncertainty``; its
rows are named by ``uq/metrics.py``'s functions, as every score's).  The
headline score's label is ``SufficientContextUQ.calibrated_scores``'."""

#: The agent's confidence alone, through the same cross-validated logistic
#: regression (Joren et al. compare their combination with it).
CONFIDENCE_ALONE = "Confidence alone (CV)"
#: Its per-query column (prefixed with the run).
CONFIDENCE_ALONE_COLUMN = "confidence_alone_cv"
