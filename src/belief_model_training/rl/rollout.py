"""Rollouts of RL and validation: the student's belief chains on vLLM.

``AsyncRolloutEngine`` is the student on an in-process vLLM ``AsyncLLM``
(its engine core in a child process, on this rank's GPU, next to the
trainer: a fixed share of the memory, no sleep).  Its event loop runs in a
background thread; any thread submits a call and waits for its reply
only, so the engine batches continuously: a chain's next call is sent as
soon as its last reply is back, never waiting for the other chains
(``run_chains``: one thread per chain, each the inference belief model with
a ``SampledClient``).  The engine schedules by priority: a call of the
chain with the most search steps left goes first, so the longest chains,
which bound the rollout's time, do not queue behind short ones.

The prompts are token ids made here with the student's chat template (the
same as the trainer's and SFT's tokenization), text only: the vision
encoder of a vision-language student (Qwen3.5) is not loaded
(``language_model_only``).  The log-prob of every sampled token is kept.

``update_weights`` writes the trainer's merged weights into the engine
through vLLM's CUDA IPC weight transfer (packed chunks of
``SYNC_BUFFER_BYTES`` on the same GPU, no disk), then empties the prefix cache.
"""

import asyncio
import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from ..shared.chain import SCORE, CallRecord, ChainClient, ChainResult, run_chain
from ..shared.runs import DocumentStore, Episode
from ..shared.student import chat_prompt, text_tokenizer

#: The IPC buffer of a weight update (one chunk of the merged weights at a time).
SYNC_BUFFER_BYTES = 1 << 30
#: The finish reason of a prompt that leaves no room to generate (no reply).
PROMPT_TOO_LONG = "prompt_too_long"

Messages = List[Dict[str, str]]


@dataclass
class Generation:
    prompt_ids: List[int]
    response_ids: List[int]
    logprobs: List[float]
    text: Optional[str]
    finish_reason: Optional[str]


class _EngineClient:
    """The engine's weight-sync calls as vLLM's ``VLLMWeightSyncClient``
    (synchronous, each run on the engine's event loop)."""

    def __init__(self, engine: "AsyncRolloutEngine") -> None:
        self._engine = engine

    def init_weight_transfer_engine(self, init_info: Dict[str, Any]) -> None:
        from vllm.distributed.weight_transfer.base import WeightTransferInitRequest

        self._engine._run(self._engine.llm.init_weight_transfer_engine(WeightTransferInitRequest(init_info=init_info)))

    def start_weight_update(self) -> None:
        self._engine._run(self._engine.llm.start_weight_update())

    def update_weights(self, update_info: Dict[str, Any]) -> None:
        from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest

        self._engine._run(self._engine.llm.update_weights(WeightTransferUpdateRequest(update_info=update_info)))

    def finish_weight_update(self, weight_version: Optional[str] = None) -> None:
        self._engine._run(self._engine.llm.finish_weight_update(weight_version))


def _local_ipc_sender(client: _EngineClient, source: Any):
    """vLLM's IPC trainer engine for this rank's own engine: vLLM merges the
    IPC handles of every trainer rank for one engine spread over them; here
    each rank has its own engine, so a rank sends alone (no handle exchange,
    no barrier with the other ranks)."""
    from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo, IPCTrainerWeightTransferEngine

    class LocalIPCSender(IPCTrainerWeightTransferEngine):
        def _all_gather_and_merge_handles(self, handles):
            return handles

        @staticmethod
        def _post_send_sync() -> None:
            torch.cuda.ipc_collect()

    info = IPCTrainerInitInfo(rank=0, packed=True, packed_buffer_size_bytes=SYNC_BUFFER_BYTES)
    return LocalIPCSender.trainer_init(info, client=client, source=source)


def merged_weight_source(named_tensors):
    """A vLLM ``WeightSource`` over *named_tensors* (a function returning
    ``[(name, shape, dtype)]`` and an iterator of ``(name, tensor)``)."""
    from functools import cached_property

    from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

    metas_fn, iter_fn = named_tensors

    class Source(WeightSource):
        @cached_property
        def metadata(self) -> List[ParamMeta]:
            return [ParamMeta(name, dtype, tuple(shape)) for name, shape, dtype in metas_fn()]

        def iter_full(self) -> Iterator[Tuple[str, torch.Tensor]]:
            return iter_fn()

    return Source()


class AsyncRolloutEngine:
    def __init__(self, model_path: str, *, gpu_memory_utilization: float, max_model_len: int, max_num_seqs: int,
                 enable_prefix_caching: bool = True, seed: int = 0) -> None:
        from ..shared.student import load_processor

        self.max_model_len = max_model_len
        self.tokenizer = load_processor(model_path)
        self._text_tokenizer = text_tokenizer(self.tokenizer)
        self._ids = itertools.count()
        self._sender = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="vllm-loop", daemon=True)
        self._thread.start()

        async def create():
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM

            args = AsyncEngineArgs(
                model=model_path, dtype="bfloat16", seed=seed, gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len, max_num_seqs=max_num_seqs, language_model_only=True,
                enable_prefix_caching=enable_prefix_caching, scheduling_policy="priority",
                weight_transfer_config={"backend": "ipc"}, disable_log_stats=True,
            )
            return AsyncLLM.from_engine_args(args)

        self.llm = self._run(create())

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def prompt_ids(self, messages: Messages) -> List[int]:
        return self._text_tokenizer(chat_prompt(self.tokenizer, messages), add_special_tokens=False)["input_ids"]

    async def _generate(self, ids: List[int], *, temperature: float, max_tokens: int, n: int,
                        priority: int) -> List[Generation]:
        from vllm import SamplingParams

        params = SamplingParams(n=n, temperature=temperature, top_p=1.0, logprobs=0,
                                max_tokens=min(max_tokens, self.max_model_len - len(ids)))
        final = None
        async for out in self.llm.generate({"prompt_token_ids": ids}, params, request_id=f"r{next(self._ids)}",
                                           priority=priority):
            final = out
        gens = []
        for seq in sorted(final.outputs, key=lambda s: s.index):
            tokens = [int(t) for t in seq.token_ids]
            lps = [float(step[tok].logprob) for step, tok in zip(seq.logprobs or [], tokens)]
            if len(lps) != len(tokens):
                raise RuntimeError("vLLM returned no log-prob for some sampled tokens")
            gens.append(Generation(ids, tokens, lps, seq.text, seq.finish_reason))
        return gens

    def generate_many(self, requests: Sequence[Tuple[Messages, int]], *, temperature: float, n: int = 1,
                      priority: int = 0) -> List[List[Generation]]:
        """*n* sampled replies to each ``(messages, max_tokens)`` of
        *requests*, all submitted at once.  A prompt that leaves no room to
        generate in ``max_model_len`` gets *n* empty replies (finish reason
        ``prompt_too_long``)."""
        ids = [self.prompt_ids(m) for m, _ in requests]
        out = [[Generation(p, [], [], "", PROMPT_TOO_LONG) for _ in range(n)] for p in ids]
        fits = [i for i, p in enumerate(ids) if len(p) < self.max_model_len]

        async def run_all():
            return await asyncio.gather(*(self._generate(ids[i], temperature=temperature, max_tokens=requests[i][1],
                                                         n=n, priority=priority) for i in fits))

        if fits:
            for i, gens in zip(fits, self._run(run_all())):
                out[i] = gens
        return out

    def generate(self, messages: Messages, *, temperature: float, max_tokens: int,
                 priority: int = 0) -> Generation:
        """One sampled reply (any thread; waits for this call only)."""
        return self.generate_many([(messages, max_tokens)], temperature=temperature, priority=priority)[0][0]

    def update_weights(self, named_tensors) -> None:
        """The trainer's weights (``trainer.merged_weights()``) into the
        engine (see the module docstring); no call may be running."""
        if self._sender is None:
            self._sender = _local_ipc_sender(_EngineClient(self), merged_weight_source(named_tensors))
        self._sender.send_weights()
        self._run(self.llm.reset_prefix_cache())

    def shutdown(self) -> None:
        self.llm.shutdown()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=30)


class SampledClient(ChainClient):
    """A chain's client whose replies are sampled from the engine; a call's
    priority is the number of the episode's search steps after it (vLLM:
    the lower value first, so the chain with more steps left goes first)."""

    def __init__(self, engine, episode: Episode, temperature: float) -> None:
        super().__init__()
        self._engine = engine
        self._temperature = temperature
        self._steps = max(episode.doc_steps, len(episode.saved.iterations))

    def _reply(self, record: CallRecord, max_tokens: int) -> None:
        left = self._steps + 1 - (record.step or 0)
        gen = self._engine.generate(record.messages, temperature=self._temperature, max_tokens=max_tokens,
                                    priority=-left)
        record.reply = gen.text or ""
        record.prompt_ids = gen.prompt_ids
        record.response_ids = gen.response_ids
        record.logprobs = gen.logprobs
        record.finish_reason = gen.finish_reason


def run_chains(jobs: List[Tuple[Episode, str]], engine, store: DocumentStore, temperature: float,
               on_done: Optional[Callable[[], None]] = None) -> List[ChainResult]:
    """One chain per ``(episode, beliefs)`` of *jobs*, all at once, each in
    its own thread; in the order of *jobs*.  *on_done*: called as each chain
    ends (a progress bar's update; any thread)."""
    if not jobs:
        return []
    with ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="chain") as pool:
        futures = [pool.submit(run_chain, ep, SampledClient(engine, ep, temperature), store, beliefs)
                   for ep, beliefs in jobs]
        if on_done is not None:
            for f in futures:
                f.add_done_callback(lambda _: on_done())
        return [f.result() for f in futures]


def extra_score_replies(chains: List[ChainResult], engine, n: int, temperature: float) -> List[List[CallRecord]]:
    """*n* more replies to each chain's final-score call (its first attempt's
    messages and budget), sampled together; none for a chain without that call."""
    firsts = [next((c for c in r.calls if c.kind == SCORE and c.attempt == 1), None) for r in chains]
    asked = [k for k, c in enumerate(firsts) if c is not None]
    out: List[List[CallRecord]] = [[] for _ in chains]
    if n <= 0 or not asked:
        return out
    gens = engine.generate_many([(firsts[k].messages, firsts[k].max_tokens) for k in asked],
                                temperature=temperature, n=n)
    for k, group in zip(asked, gens):
        f = firsts[k]
        for g in group:
            out[k].append(CallRecord(SCORE, f.step, 1, f.messages, g.text or "", f.max_tokens,
                                     g.prompt_ids, g.response_ids, g.logprobs, g.finish_reason))
    return out
