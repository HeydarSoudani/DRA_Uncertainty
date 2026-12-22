"""The student on vLLM inside a training process: ``AsyncRolloutEngine``.

The engine is an in-process vLLM ``AsyncLLM`` (its engine core in a child
process, on this rank's GPU, next to the trainer: a fixed share of the
memory, no sleep).  Its event loop runs in a background thread; any thread
submits a call and waits for its reply only, so the engine batches
continuously.  It schedules by priority (the lower value first).  Only a
call's final output is asked for (no output per token), and its log-probs
are those of the sampling distribution (``processed_logprobs``: after the
temperature, as a trainer computes them); the log-prob of every sampled
token is kept.

The prompts are token ids made here with the student's chat template
(*chat_prompt_fn*, the training's own: the same as its trainer's and SFT's
tokenization), text only: the vision
encoder of a vision-language student (Qwen3.5) is not loaded
(``language_model_only``).  :meth:`AsyncRolloutEngine.generate_ids` takes a
prompt already tokenized.

``update_weights`` writes the trainer's merged weights into the engine
through vLLM's CUDA IPC weight transfer (packed chunks of
``SYNC_BUFFER_BYTES`` on the same GPU, no disk), then empties the prefix cache.

Used by both trainings (``training_component.belief_model.rl.rollout``,
``training_component.dra_model.rl.rollout``).
"""

import asyncio
import itertools
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from .student import text_tokenizer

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


def sync_buffer_bytes(metas) -> int:
    """The bytes of a weight-transfer chunk: ``SYNC_BUFFER_BYTES``, or the
    largest tensor of *metas* when it is larger (a tensor is never split;
    Qwen3.5-4B's embedding table is 1.27 GB)."""
    return max([SYNC_BUFFER_BYTES, *(math.prod(m.shape) * m.dtype.itemsize for m in metas)])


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

    info = IPCTrainerInitInfo(rank=0, packed=True, packed_buffer_size_bytes=sync_buffer_bytes(source.metadata))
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
    """The student at *model_path* on an in-process vLLM engine (module docstring)."""

    def __init__(self, model_path: str, *, gpu_memory_utilization: float, max_model_len: int, max_num_seqs: int,
                 chat_prompt_fn: Callable[[Any, Messages], str], enable_prefix_caching: bool = True,
                 seed: int = 0) -> None:
        from .student import load_processor

        self.max_model_len = max_model_len
        self._chat_prompt = chat_prompt_fn
        self.tokenizer = load_processor(model_path)
        self._text_tokenizer = text_tokenizer(self.tokenizer)
        self._ids = itertools.count()
        self._sender = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="vllm-loop", daemon=True)
        self._thread.start()

        # The CUDA IPC handles of a weight update reach the engine's process pickled: vLLM refuses that
        # without this flag.  Only this process and its own child engine talk (no network API).
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

        async def create():
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM

            args = AsyncEngineArgs(
                model=model_path, dtype="bfloat16", seed=seed, gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len, max_num_seqs=max_num_seqs, language_model_only=True,
                enable_prefix_caching=enable_prefix_caching, scheduling_policy="priority",
                weight_transfer_config={"backend": "ipc"}, disable_log_stats=True,
                logprobs_mode="processed_logprobs",
            )
            return AsyncLLM.from_engine_args(args)

        self.llm = self._run(create())

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def prompt_ids(self, messages: Messages) -> List[int]:
        return self._text_tokenizer(self._chat_prompt(self.tokenizer, messages), add_special_tokens=False)["input_ids"]

    async def _generate(self, ids: List[int], *, temperature: float, max_tokens: int, priority: int,
                        sampling: Optional[Dict[str, Any]] = None) -> Generation:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        # *sampling*: other SamplingParams of the call (top_p, top_k, stop).
        params = SamplingParams(temperature=temperature, logprobs=0, **{"top_p": 1.0, **(sampling or {})},
                                max_tokens=min(max_tokens, self.max_model_len - len(ids)),
                                output_kind=RequestOutputKind.FINAL_ONLY)
        final = None
        async for out in self.llm.generate({"prompt_token_ids": ids}, params, request_id=f"r{next(self._ids)}",
                                           priority=priority):
            final = out
        seq = final.outputs[0]
        tokens = [int(t) for t in seq.token_ids]
        lps = [float(step[tok].logprob) for step, tok in zip(seq.logprobs or [], tokens)]
        if len(lps) != len(tokens):
            raise RuntimeError("vLLM returned no log-prob for some sampled tokens")
        return Generation(ids, tokens, lps, seq.text, seq.finish_reason)

    def generate_many(self, requests: Sequence[Tuple[Messages, int]], *, temperature: float,
                      priority: int = 0) -> List[Generation]:
        """One sampled reply to each ``(messages, max_tokens)`` of
        *requests*, all submitted at once.  A prompt that leaves no room to
        generate in ``max_model_len`` gets an empty reply (finish reason
        ``prompt_too_long``)."""
        ids = [self.prompt_ids(m) for m, _ in requests]
        out = [Generation(p, [], [], "", PROMPT_TOO_LONG) for p in ids]
        fits = [i for i, p in enumerate(ids) if len(p) < self.max_model_len]

        async def run_all():
            return await asyncio.gather(*(self._generate(ids[i], temperature=temperature, max_tokens=requests[i][1],
                                                         priority=priority) for i in fits))

        if fits:
            for i, gen in zip(fits, self._run(run_all())):
                out[i] = gen
        return out

    def generate_ids(self, ids: List[int], *, temperature: float, max_tokens: int, priority: int = 0,
                     sampling: Optional[Dict[str, Any]] = None) -> Generation:
        """One sampled reply to the prompt token ids *ids* (any thread;
        waits for this call only), with the other sampling settings
        *sampling* (top_p, top_k, stop).  A prompt that leaves no room to
        generate gets an empty reply (finish reason ``prompt_too_long``)."""
        if len(ids) >= self.max_model_len:
            return Generation(list(ids), [], [], "", PROMPT_TOO_LONG)
        return self._run(self._generate(list(ids), temperature=temperature, max_tokens=max_tokens,
                                        priority=priority, sampling=sampling))

    def generate(self, messages: Messages, *, temperature: float, max_tokens: int,
                 priority: int = 0) -> Generation:
        """One sampled reply (any thread; waits for this call only)."""
        return self.generate_many([(messages, max_tokens)], temperature=temperature, priority=priority)[0]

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
