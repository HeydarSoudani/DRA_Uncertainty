"""The text of passages of corpus_wiki_web, by id."""

from typing import Dict, Iterable

from ...shared.doc_lookup import CorpusLookup
from ..pipeline.progress import CallBar, batches
from .corpus_file import corpus_file

# Passages read per lookup (one progress step).
_BATCH = 2000


def passage_texts(doc_ids: Iterable[str]) -> Dict[str, Dict[str, str]]:
    """``{doc_id: {"title", "text"}}`` from corpus_wiki_web, with a progress bar."""
    ids = set(doc_ids)
    found: Dict[str, Dict[str, str]] = {}
    with CallBar(len(ids), "[passages]", unit="passage") as bar:
        lookup = CorpusLookup(corpus_file())
        for batch in batches(sorted(ids), _BATCH):
            got = lookup.get(batch)
            found.update(got)
            bar.update("found", len(got))
            if len(got) < len(batch):
                bar.update("missing", len(batch) - len(got))
    return found
