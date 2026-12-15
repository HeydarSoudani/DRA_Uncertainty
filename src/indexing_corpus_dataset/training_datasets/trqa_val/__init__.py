"""The shared code of the TRQA training datasets (not a dataset itself),
built from the validation files of TRQA's release (``DATA_ROOT/trqa_raw``,
``layout.trqa_raw_files``): ``datasets/trqa_wiki12_val`` (wiki1 + wiki2)
and ``datasets/trqa_ecommerce_val`` (ecommerce), whose stage modules call
the code here with their dataset name.  Both search trqa_test's corpus (``layout._CORPUS_OF``).

    files.py      the TRQA files as the annotation reads them, shared with
                  the trqa_test build and the belief model
    source.py     the validation queries of a dataset's subsets
    prepare.py    the checks of stage data_prepare
    relevance.py  the rows, qrels and annotations of stage data_relevance
"""

from indexing_corpus_dataset.shared.layout import TRQA_WIKI_SUBSETS

# The TRQA subsets whose validation files make each dataset.
VAL_SUBSETS = {"trqa_wiki12_val": TRQA_WIKI_SUBSETS, "trqa_ecommerce_val": ("ecommerce",)}
