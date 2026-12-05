"""The embedding model of TRACER's semantic signals.

TRACER's code embeds with Vertex AI ``text-embedding-004`` (its
``EmbeddingService.get_embedding``), each text cut to its last 60,000
characters ("Keep most recent content"): :data:`MAX_CHARS`, TRACER's own
cut, kept here.  (DoG App. K.4 instead cut each text to 8k tokens for
OpenAI ``text-embedding-3-large``; we follow TRACER's code.)  Neither
service is reachable here, so the texts are embedded with
Qwen3-Embedding-4B on the local GPU, as our dense retriever embeds a
document (``searcher_component.retriever.Encoder.encode(...,
is_query=False)``: no instruction prefix, left padding, last-token pooling,
L2-normalized), in :data:`EMBED_DTYPE` on a GPU (the uq stage stops before
running without one, ``TracerUQ.check_inputs``).

A text past the model's :data:`MAX_TOKENS` after the character cut (not
expected: 60,000 characters are ~15k tokens) is cut on the left
(``truncation_side`` "left"), so it keeps its tail, as the character cut
does.

Batches: the texts are sorted by token length and packed into batches of
at most :data:`BATCH_TOKENS` padded tokens (texts × the longest text) and
:data:`MAX_BATCH` texts; a batch that runs out of GPU memory is halved and
run again, down to one text (which then fails the query), and the rest of
the call keeps the smaller size.  Batching changes no embedding beyond
floating-point noise (left padding, masked attention).

One model serves every worker thread (a lock around each call); each query
keeps its own cache of embeddings by text.
"""

import logging
import threading
from typing import Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

#: The embedder (``searcher_component.retriever.MODEL2PATH["qwen3_emb_4b"]``).
EMBEDDER_NAME = "qwen3_emb_4b"
EMBEDDER_PATH = "Qwen/Qwen3-Embedding-4B"
#: TRACER's cut (``EmbeddingService.get_embedding``): the last 60,000 characters.
MAX_CHARS = 60_000
#: Tokens per text (Qwen3-Embedding's context; 60,000 characters fit).
MAX_TOKENS = 32_768
#: Padded tokens per forward pass (texts × the batch's longest text).
BATCH_TOKENS = 32_768
#: Texts per forward pass at most.
MAX_BATCH = 64
#: The model's weights and activations, and the device kind.
EMBED_DTYPE = "float16"
EMBED_DEVICE = "cuda"


def is_out_of_memory(exc: BaseException) -> bool:
    """True when *exc* is a CUDA out-of-memory error."""
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def batch_size(lengths: Sequence[int], start: int, order: Sequence[int], limit: int) -> int:
    """The size of the batch of ``order[start:]`` (indices sorted by
    ascending *lengths*): the most texts whose padded size stays within
    :data:`BATCH_TOKENS`, at most *limit*, at least one."""
    size = 0
    longest = 0
    while start + size < len(order) and size < limit:
        longest_next = max(longest, lengths[order[start + size]], 1)
        if size and (size + 1) * longest_next > BATCH_TOKENS:
            break
        longest = longest_next
        size += 1
    return max(size, 1)


class Embedder:
    """Qwen3-Embedding-4B, loaded once (``load``) and shared by the threads."""

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.device = None
        self._lock = threading.Lock()

    def load(self, gpu: Optional[str] = None) -> "Embedder":
        """Load the model on the GPU *gpu* (a real id, ``UQContext.gpu_ids``:
        the one the uq stage's uq model server left room on), else on
        torch's current device."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        from reasoner_component.vllm_server.process import visible_gpus

        if not torch.cuda.is_available():
            raise RuntimeError("tracer embeds on a GPU: none is visible")
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):  # as the retriever (cuDNN SDPA fails on Qwen3)
            torch.backends.cuda.enable_cudnn_sdp(False)
        visible = visible_gpus()
        # The GPU's position among torch's devices (they are the visible ones
        # unless CUDA started under another CUDA_VISIBLE_DEVICES).
        if gpu is not None and gpu in visible and torch.cuda.device_count() == len(visible):
            self.device = f"cuda:{visible.index(gpu)}"
        else:
            self.device = f"cuda:{torch.cuda.current_device()}"
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDER_PATH, use_fast=True, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        self.model = AutoModel.from_pretrained(EMBEDDER_PATH, trust_remote_code=True,
                                               dtype=getattr(torch, EMBED_DTYPE), device_map={"": self.device})
        self.model.eval()
        return self

    def unload(self) -> None:
        import torch
        self.model = self.tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def token_lengths(self, texts: List[str]) -> List[int]:
        """The tokens of each text as the model reads it (cut to :data:`MAX_TOKENS`)."""
        ids = self.tokenizer(texts, max_length=MAX_TOKENS, truncation=True)["input_ids"]
        return [len(i) for i in ids]

    def forward(self, texts: List[str]) -> np.ndarray:
        """Unit embeddings of one batch of *texts*, shape (len, dim), float32."""
        import torch
        from searcher_component.shared.pooling import pooling

        with torch.no_grad():
            inputs = self.tokenizer(texts, max_length=MAX_TOKENS, padding=True, truncation=True,
                                    return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            output = self.model(**inputs, return_dict=True)
            emb = pooling(None, output.last_hidden_state, inputs["attention_mask"], "last_token")
            return torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy()

    def release_memory(self) -> None:
        """Free the GPU's cached blocks after an out-of-memory error."""
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def encode(self, texts: List[str]) -> np.ndarray:
        """Unit embeddings of *texts* (each cut to its last :data:`MAX_CHARS`),
        in token-budget batches (module docstring)."""
        texts = [t[-MAX_CHARS:] if len(t) > MAX_CHARS else t for t in texts]
        out: Dict[int, np.ndarray] = {}
        with self._lock:
            lengths = self.token_lengths(texts) if texts else []
            order = sorted(range(len(texts)), key=lambda i: lengths[i])
            limit, start = MAX_BATCH, 0
            while start < len(order):
                size = batch_size(lengths, start, order, limit)
                idx = order[start:start + size]
                try:
                    emb = self.forward([texts[i] for i in idx])
                except Exception as exc:  # noqa: BLE001 - only out-of-memory is retried
                    if not is_out_of_memory(exc) or size == 1:
                        raise
                    self.release_memory()
                    limit = max(1, size // 2)
                    logger.warning("TRACER embedder: out of GPU memory on %d texts; retrying with %d",
                                   size, limit)
                    continue
                out.update(zip(idx, emb))
                start += size
        dim = next(iter(out.values())).shape[0] if out else 0
        result = np.zeros((len(texts), dim), dtype=np.float32)
        for i, e in out.items():
            result[i] = e
        return result


class QueryEmbeddings:
    """One query's embeddings by text, computed in batches (``prefetch``)
    and looked up by the signals (``__call__``)."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.cache: Dict[str, np.ndarray] = {}

    def prefetch(self, texts: List[str]) -> None:
        todo = list(dict.fromkeys(t for t in texts if t and t.strip() and t not in self.cache))
        if todo:
            for t, e in zip(todo, self.embedder.encode(todo)):
                self.cache[t] = e

    def __call__(self, text: str) -> Optional[np.ndarray]:
        if not text or not text.strip():
            return None
        if text not in self.cache:
            self.prefetch([text])
        return self.cache.get(text)
