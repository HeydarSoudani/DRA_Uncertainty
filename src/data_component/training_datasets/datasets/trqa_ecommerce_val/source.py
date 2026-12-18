"""trqa_ecommerce_val's source (``training_datasets/datasets/trqa_val/source.py``)."""

from ..trqa_val import source as _trqa

DATASET = "trqa_ecommerce_val"
# The shared package whose code makes the records (``pipeline/prepare.source_code_hash``).
SHARED_PACKAGES = ("trqa_val",)


def info() -> dict:
    return _trqa.info(DATASET)


def load():
    return _trqa.load(DATASET)
