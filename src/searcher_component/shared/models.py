"""The dense and SPLADE encoders of the retrievers: model path and pooling per
retriever name.  Shared by the retrievers (query side) and the index builder
(document side), so both sides encode with the same model and pooling.  Light
(no torch): the index builder imports it without the retriever module, whose
import boots the JVM (pyserini).
"""

#: Retriever name -> the model encoding the queries (and, except DPR, the
#: documents: ``DOC_MODEL2PATH``).
MODEL2PATH = {
    "contriever": "facebook/contriever-msmarco",
    "dpr": "facebook/dpr-question_encoder-single-nq-base",
    "e5": "intfloat/e5-base-v2",
    "bge": "BAAI/bge-large-en-v1.5",
    "reasonir": "reasonir/ReasonIR-8B",
    "spladepp": "naver/splade-cocondenser-ensembledistil",
    "spladev3": "naver/splade-v3",
    "qwen3_emb_0.6b": "Qwen/Qwen3-Embedding-0.6B",
    "qwen3_emb_4b": "Qwen/Qwen3-Embedding-4B",
    "qwen3_emb_8b": "Qwen/Qwen3-Embedding-8B",
    "agentir_4b": "Tevatron/AgentIR-4B",
}

#: Retriever name -> the model encoding the documents at index build (DPR has
#: a context encoder of its own; BM25 has no model).
DOC_MODEL2PATH = {
    **MODEL2PATH,
    "bm25": "",
    "dpr": "facebook/dpr-ctx_encoder-single-nq-base",
}

#: Retriever name -> the pooling of the encoder's output (``pooling.pooling``);
#: None for SPLADE (max pooling of its MLM logits).
MODEL2POOLING = {
    "bm25": "",
    "contriever": "mean",
    "dpr": "pooler",
    "e5": "mean",
    "bge": "cls",
    "reasonir": "mean",
    "spladepp": None,
    "spladev3": None,
    "qwen3_emb_0.6b": "last_token",
    "qwen3_emb_4b": "last_token",
    "qwen3_emb_8b": "last_token",
    "agentir_4b": "last_token",
}


def left_padded(retriever: str) -> bool:
    """Whether the encoder of *retriever* pads on the left (last-token pooling
    reads the last position)."""
    return MODEL2POOLING.get(retriever) == "last_token"
