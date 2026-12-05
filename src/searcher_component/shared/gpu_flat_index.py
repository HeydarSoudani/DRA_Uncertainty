"""A FAISS flat index searched on a GPU with torch, exactly (fp32).

The generate stage of an API run (or of a vLLM run whose retriever has a GPU
of its own) has a GPU the agent does not use: the index's vectors go there,
and a search reads them at GPU speed instead of scanning the memory-mapped
file on the CPU (the 60 GB TRQA wiki index: ~750 ms per FAISS call on 16
cores).  ``pipeline.resources.plan_generate`` decides it when the vectors
fit next to the encoder.

The vectors stay fp32 and the products are fp32 (TF32 off), so the scores
are FAISS's up to the summation order: two documents with almost equal
scores can swap ranks, as in a FAISS batch
(``searcher_component.shared.batched_search``).  Equal scores are ordered
by document id (a fixed order).  The installed faiss is CPU-only; its GPU
clone (fp16 by default here before) is not used.
"""

import time
from typing import Tuple

import numpy as np

#: Rows copied to the GPU per step while loading (bounds the host memory a
#: copy takes beyond the memory-mapped file).
LOAD_ROWS = 1 << 18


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
        self.inner_product = flat.metric_type == faiss.METRIC_INNER_PRODUCT
        self.device = torch.device(device)
        # Exact fp32 products (TF32 would round the inputs to 10 mantissa bits).
        torch.backends.cuda.matmul.allow_tf32 = False

        start = time.time()
        rows = faiss.rev_swig_ptr(flat.get_xb(), self.ntotal * self.d).reshape(self.ntotal, self.d)
        self.xb = torch.empty((self.ntotal, self.d), dtype=torch.float32, device=self.device)
        for i in range(0, self.ntotal, LOAD_ROWS):
            self.xb[i:i + LOAD_ROWS].copy_(torch.from_numpy(np.ascontiguousarray(rows[i:i + LOAD_ROWS])))
        self.norms = None if self.inner_product else (self.xb * self.xb).sum(dim=1)
        print(f"[retriever] index on {self.device}: {self.ntotal:,} vectors x {self.d} (fp32, "
              f"{self.xb.numel() * 4 / 1e9:.1f} GB) in {time.time() - start:.0f}s")

    def release(self) -> None:
        """Drop the vectors from the GPU (the index is unusable after)."""
        self.xb = self.norms = None

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(scores, ids)`` of shape (n, k): inner products, highest first,
        or squared L2 distances, lowest first (FAISS's order); equal scores
        by id."""
        import torch

        k = min(int(k), self.ntotal)
        q = torch.from_numpy(np.ascontiguousarray(queries, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            sims = q @ self.xb.T
            if self.inner_product:
                scores, ids = torch.topk(sims, k, dim=1, largest=True, sorted=True)
            else:
                dists = (q * q).sum(dim=1, keepdim=True) - 2 * sims + self.norms
                scores, ids = torch.topk(dists, k, dim=1, largest=False, sorted=True)
        scores, ids = scores.cpu().numpy(), ids.cpu().numpy().astype(np.int64)
        # Equal scores by id (a fixed order across runs).
        sign = -1.0 if self.inner_product else 1.0
        for row in range(len(ids)):
            order = np.lexsort((ids[row], sign * scores[row]))
            scores[row], ids[row] = scores[row][order], ids[row][order]
        return scores, ids
