"""What the searcher's modules use.

    batched_search  work of several threads in batches on one thread (index searches)
    config          the local retrievers' settings (RetrieverConfig) and the rerankers'
    gpu_flat_index  a FAISS flat index searched exactly on a GPU with torch
    models          the encoders' model paths and pooling per retriever (retrievers and index builder)
    normalize       a retriever response as one document schema (doc_id, relevant_text, title)
    pooling         a dense encoder's output as one embedding (retrievers and index builder)

``config``, ``models`` and ``normalize`` are light (no torch, FAISS or
sentence-transformers):
the belief and eval stages import ``normalize`` from here on CPU.
``batched_search`` needs FAISS; ``gpu_flat_index`` and ``pooling`` need torch.
"""
