"""A FAISS flat index searched on a GPU with torch, exactly (fp32).

The generate stage of an API run (or of a vLLM run whose retriever has a GPU
of its own) has a GPU the agent does not use: the index's vectors go there,
and a search reads them at GPU speed instead of scanning the memory-mapped
file on the CPU (the 60 GB TRQA wiki index: ~750 ms per FAISS call on 16
cores).  ``pipeline.resources.plan_generate`` decides it when the vectors
fit next to the encoder.

The vectors stay fp32 and the products are fp32 (TF32 off while the index
is on the GPU), so the scores are FAISS's up to the summation order: two
documents with almost equal scores can swap ranks, as in a FAISS batch.
``searcher_component.shared.batched_search`` orders each query's rows (exact
ties by document id), the same for this index and FAISS.  The installed
faiss is CPU-only; its GPU clone (fp16 by default here before) is not used.
"""

import time
from typing import Tuple

import numpy as np

#: Rows copied to the GPU per step while loading.  Each step reads its rows
#: from the memory-mapped file (no host copy of the index).
LOAD_ROWS = 1 << 18

#: The most queries of one search call (``BatchedIndexSearch``): a call reads
#: every vector once, so 64 queries cost about as much as 1 on the GPU.
MAX_BATCH = 64

#: The most bytes of the (queries x vectors) score matrix at once: a call
#: with more queries scores them in parts (within the GPU memory the run
#: keeps for the index, ``pipeline.resources.FAISS_GPU_SLACK_GB``).
SCORE_BYTES = 1 << 30


class GpuFlatIndex:
    """``search(queries, k)`` as FAISS's ``IndexFlatIP`` / ``IndexFlatL2``
    gives it, the vectors on a GPU.

    Args:
        index: A FAISS flat index (inner product or L2; memory-mapped is fine).
        device: The torch device (``cuda`` or ``cuda:N``).
    """

    def __init__(self, index, device: str = "cuda") -> None:
        import faiss
        import torch

        flat = faiss.downcast_index(index)
        if not hasattr(flat, "get_xb"):
            raise ValueError(f"{type(flat).__name__}: not a flat index")
        if flat.metric_type not in (faiss.METRIC_INNER_PRODUCT, faiss.METRIC_L2):
            raise ValueError(f"flat index metric {flat.metric_type}: inner product or L2 only")
        self.ntotal, self.d = int(flat.ntotal), int(flat.d)
        self.metric_type = flat.metric_type
        self.inner_product = flat.metric_type == faiss.METRIC_INNER_PRODUCT
        self.device = torch.device(device)
        # Exact fp32 products (TF32 would round the inputs to 10 mantissa
        # bits).  The setting is the process's: restored by release().
        self._allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

        start = time.time()
        rows = faiss.rev_swig_ptr(flat.get_xb(), self.ntotal * self.d).reshape(self.ntotal, self.d)
        self.xb = torch.empty((self.ntotal, self.d), dtype=torch.float32, device=self.device)
        for i in range(0, self.ntotal, LOAD_ROWS):
            self.xb[i:i + LOAD_ROWS].copy_(torch.from_numpy(rows[i:i + LOAD_ROWS]))
        self.norms = None if self.inner_product else (self.xb * self.xb).sum(dim=1)
        print(f"[retriever] index on {self.device}: {self.ntotal:,} vectors x {self.d} (fp32, "
              f"{self.xb.numel() * 4 / 1e9:.1f} GB) in {time.time() - start:.0f}s")

    def release(self) -> None:
        """Drop the vectors from the GPU (the index is unusable after) and
        restore the process's TF32 setting."""
        import torch

        if self.xb is not None:
            torch.backends.cuda.matmul.allow_tf32 = self._allow_tf32
        self.xb = self.norms = None

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(scores, ids)`` of shape (n, min(k, ntotal)): inner products,
        highest first, or squared L2 distances, lowest first (FAISS's
        order).  Exact ties in torch's order (``BatchedIndexSearch`` orders
        them by id)."""
        import torch

        k = min(int(k), self.ntotal)
        q = torch.from_numpy(np.ascontiguousarray(queries, dtype=np.float32)).to(self.device)
        step = max(1, SCORE_BYTES // (4 * max(self.ntotal, 1)))
        scores, ids = [], []
        with torch.no_grad():
            for part in torch.split(q, step):
                sims = part @ self.xb.T
                if self.inner_product:
                    top = torch.topk(sims, k, dim=1, largest=True, sorted=True)
                else:
                    # |q|^2 - 2 q.x + |x|^2, in place (one score matrix).
                    dists = sims.mul_(-2).add_(self.norms).add_((part * part).sum(dim=1, keepdim=True))
                    top = torch.topk(dists, k, dim=1, largest=False, sorted=True)
                scores.append(top.values.cpu().numpy())
                ids.append(top.indices.cpu().numpy().astype(np.int64))
        return np.concatenate(scores), np.concatenate(ids)
