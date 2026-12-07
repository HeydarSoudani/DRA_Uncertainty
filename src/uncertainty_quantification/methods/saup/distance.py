"""SAUP's distance Dis(A, B): the inverse of the score a RoBERTa model
fine-tuned on SQuAD v2 gives B as the context answering A.

SAUP (Sec. 3.3): "a pre-trained RoBERTa model, fine-tuned with the SQuAD v2
dataset.  The inverse of the score obtained from this model is used as the
plain distance."  The paper names no checkpoint and no score; we take
``deepset/roberta-base-squad2`` (:data:`MODEL_PATH`, pinned to
:data:`MODEL_REVISION`) and the score its Hugging Face
``question-answering`` pipeline returns for its best answer, with the
pipeline's defaults (transformers 4; transformers 5 dropped the pipeline,
so its scoring is ported here):

* A is the question, B the context.  The context is cut into windows of
  :data:`MAX_SEQ_LEN` tokens (``<s> question </s></s> window </s>``)
  overlapping by :data:`DOC_STRIDE` tokens, as the tokenizer's overflowing
  windows (``truncation="only_second"``, ``stride``).
* Per window: start and end logits outside the window's context tokens
  (but for ``<s>``) are set to -10000, each softmaxed over the window, then
  ``<s>`` (SQuAD v2's "no answer") is zeroed
  (``handle_impossible_answer=False``); the window's score is the largest
  start x end probability of a span of at most :data:`MAX_ANSWER_LEN`
  tokens (``decode_spans``).
* The score is the largest over the windows (the pipeline's top answer).

Dis = 1 / score, in [1, inf).  A score of 0 (float underflow; not
expected) is taken as :data:`MIN_SCORE`.  A question past
:data:`MAX_QUESTION_TOKENS` tokens is cut to them (the pipeline would fail
on a question leaving no room for the context; not expected).

Windows are scored once per query (``QueryDistances``, a cache by question
and window tokens): the trajectory prefixes of one query share their
windows up to the newest step (``method``), so a query's cost grows with
its length, not its square.

One model serves every worker thread (a lock around each forward pass),
float32, on the GPU (the uq stage stops before running without one,
``SaupUQ.check_inputs``: on CPU a query takes minutes); each thread has its
own tokenizer.
"""

import logging
import threading
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: The model (``deepset/roberta-base-squad2``) and its commit.
MODEL_PATH = "deepset/roberta-base-squad2"
MODEL_REVISION = "adc3b06f79f797d1c575d5479d6f5efe54a9e3b4"
#: The question-answering pipeline's defaults (transformers 4).
MAX_SEQ_LEN = 384
DOC_STRIDE = 128
MAX_ANSWER_LEN = 15
#: Question tokens kept (module docstring).
MAX_QUESTION_TOKENS = 200
#: The score taken for 0 (module docstring).
MIN_SCORE = 1e-12
#: Windows per forward pass.
BATCH = 32
#: The model's weights and activations, and the device kind.
DTYPE = "float32"
#: A GPU when one is visible, else the CPU (a base-size model on 512-token
#: windows: fast enough there); fp32 on both.
DEVICE = "cuda if visible, else cpu"
#: Special tokens of a RoBERTa pair: ``<s> q </s></s> c </s>``.
_PAIR_SPECIALS = 4


def settings() -> Dict[str, object]:
    """Every setting that changes a distance (``run_config.json``)."""
    return {"model": MODEL_PATH, "revision": MODEL_REVISION, "dtype": DTYPE, "device": DEVICE,
            "max_seq_len": MAX_SEQ_LEN, "doc_stride": DOC_STRIDE, "max_answer_len": MAX_ANSWER_LEN,
            "handle_impossible_answer": False, "max_question_tokens": MAX_QUESTION_TOKENS,
            "score": "largest start x end probability over the windows (QA pipeline top answer)",
            "distance": "1 / score", "min_score": MIN_SCORE}


def context_windows(n_context: int, n_question: int) -> List[Tuple[int, int]]:
    """``(start, end)`` of the context's windows: as many tokens as fit with
    the question, each starting :data:`DOC_STRIDE` tokens before the end of
    the one before, until the context's end (the tokenizer's overflowing
    windows); none for an empty context."""
    length = MAX_SEQ_LEN - n_question - _PAIR_SPECIALS
    step = length - DOC_STRIDE
    if n_context <= 0:
        return []
    windows = [(0, min(length, n_context))]
    while windows[-1][0] + length < n_context:
        start = windows[-1][0] + step
        windows.append((start, min(start + length, n_context)))
    return windows


class SquadModel:
    """The model, loaded once (``load``) and shared by the threads."""

    def __init__(self) -> None:
        self.model = None
        self.device = None
        self._lock = threading.Lock()

    def load(self, gpu: Optional[str] = None) -> "SquadModel":
        """Load the model on the GPU *gpu* (a real id, ``UQContext.gpu_ids``),
        else on torch's current device; on the CPU when no GPU is visible."""
        import torch
        from transformers import AutoModelForQuestionAnswering

        from reasoner_component.vllm_server.process import visible_gpus

        if not torch.cuda.is_available():
            self.device = "cpu"
            print("[UQ] saup: no GPU visible, the distance model runs on the CPU")
            self.model = AutoModelForQuestionAnswering.from_pretrained(
                MODEL_PATH, revision=MODEL_REVISION, dtype=getattr(torch, DTYPE), device_map={"": self.device})
            self.model.eval()
            return self
        visible = visible_gpus()
        # The GPU's position among torch's devices (they are the visible ones
        # unless CUDA started under another CUDA_VISIBLE_DEVICES).
        if gpu is not None and gpu in visible and torch.cuda.device_count() == len(visible):
            self.device = f"cuda:{visible.index(gpu)}"
        else:
            self.device = f"cuda:{torch.cuda.current_device()}"
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            MODEL_PATH, revision=MODEL_REVISION, dtype=getattr(torch, DTYPE), device_map={"": self.device})
        self.model.eval()
        return self

    def unload(self) -> None:
        import torch
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def new_tokenizer():
        """A tokenizer for one thread (fast tokenizers are not shared)."""
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL_PATH, revision=MODEL_REVISION)

    def window_scores(self, inputs: Sequence[Tuple[List[int], int, int]], pad_id: int) -> List[float]:
        """The best-span score of each window: *inputs* holds per window its
        token ids (``<s> q </s></s> c </s>``) and where its context starts
        and ends among them (module docstring)."""
        import torch

        scores: List[float] = []
        for begin in range(0, len(inputs), BATCH):
            batch = inputs[begin:begin + BATCH]
            width = max(len(ids) for ids, _, _ in batch)
            ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            allowed = torch.zeros((len(batch), width), dtype=torch.bool)
            for row, (tokens, start, end) in enumerate(batch):
                ids[row, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
                allowed[row, start:end] = True
                allowed[row, 0] = True      # <s> stays in the softmax, zeroed after
            attention = (torch.arange(width)[None, :] < torch.tensor([len(t) for t, _, _ in batch])[:, None]).long()
            with self._lock, torch.no_grad():
                out = self.model(input_ids=ids.to(self.device), attention_mask=attention.to(self.device))
                allowed = allowed.to(self.device)
                start_p = out.start_logits.float().masked_fill(~allowed, -10000.0).softmax(-1)
                end_p = out.end_logits.float().masked_fill(~allowed, -10000.0).softmax(-1)
                start_p[:, 0] = 0.0
                end_p[:, 0] = 0.0
                outer = start_p[:, :, None] * end_p[:, None, :]
                band = torch.ones((width, width), dtype=torch.bool, device=self.device)
                band = torch.triu(band) & torch.tril(band, MAX_ANSWER_LEN - 1)
                best = outer.masked_fill(~band, 0.0).flatten(1).max(-1).values
            scores += best.cpu().tolist()
        return scores


class QueryDistances:
    """The distances of one query on one thread: its tokenizer and a cache
    of window scores (module docstring)."""

    def __init__(self, model: SquadModel, tokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], float] = {}
        self.windows_scored = 0

    def tokens(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def distances(self, pairs: Sequence[Tuple[str, str]]) -> List[Optional[float]]:
        """Dis(question, context) of each pair: 1 / the best-span score; None
        for an empty context."""
        tok = self.tokenizer
        keyed: List[List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = []
        todo: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], None] = {}
        for question, context in pairs:
            q = tuple(self.tokens(question)[:MAX_QUESTION_TOKENS])
            c = self.tokens(context) if context else []
            keys = [(q, tuple(c[s:e])) for s, e in context_windows(len(c), len(q))]
            keyed.append(keys)
            todo.update((k, None) for k in keys if k not in self.cache)
        if todo:
            inputs = []
            for q, window in todo:
                ids = [tok.cls_token_id, *q, tok.sep_token_id, tok.sep_token_id, *window, tok.sep_token_id]
                inputs.append((ids, len(q) + 3, len(q) + 3 + len(window)))
            for key, score in zip(todo, self.model.window_scores(inputs, tok.pad_token_id)):
                self.cache[key] = score
            self.windows_scored += len(todo)
        return [1.0 / max(max(self.cache[k] for k in keys), MIN_SCORE) if keys else None for keys in keyed]
