"""Rollouts of RL and validation: the student's belief chains on vLLM.

The student runs on an in-process vLLM engine
(``training_component.common.engine.AsyncRolloutEngine``, next to the trainer on this
rank's GPU).  Any thread submits a call and waits for its reply
only, so the engine batches continuously: a chain's next call is sent as
soon as its last reply is back, never waiting for the other chains
(``run_chains``: one thread per chain, each the inference belief model with
a ``SampledClient``).  The engine schedules by priority: a call of the
chain with the most search steps left goes first, so the longest chains,
which bound the rollout's time, do not queue behind short ones (it matters
only with more chains than ``max_num_seqs`` or a full KV cache).  Only a
call's final output is asked for (no output per token), and its log-probs
are those of the sampling distribution (``processed_logprobs``: after the
temperature, as the trainer computes them).

A reply is cut at ``rl.max_reply_tokens``.  A training chain
(``run_chains`` with *stop_failed*) stops at its first failed gate (a reply
that does not parse, is cut off or has a gate issue: its reward is 0 already)
and asks no parse retry (never trained); a validation chain runs as at
inference.

The prompts are token ids made here with the student's chat template (the
same as the trainer's and SFT's tokenization), text only: the vision
encoder of a vision-language student (Qwen3.5) is not loaded
(``language_model_only``).  The log-prob of every sampled token is kept.

``update_weights`` writes the trainer's merged weights into the engine
through vLLM's CUDA IPC weight transfer (packed chunks of
``SYNC_BUFFER_BYTES`` on the same GPU, no disk), then empties the prefix cache.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from data_component.training_runs.runs import DocumentStore, Episode

from ..shared.chain import CallRecord, ChainClient, ChainResult, run_chain
from ..shared.reward import TRUNCATED, step_passes

#: The finish reason of a parse retry a training chain does not ask (no reply).
NO_RETRY = "no_retry"


class SampledClient(ChainClient):
    """A chain's client whose replies are sampled from the engine; a call's
    priority is the number of the episode's search steps after it (vLLM:
    the lower value first, so the chain with more steps left goes first).
    A reply has at most *max_reply_tokens* tokens (None: the call's own
    budget); with not *retries*, a parse retry gets an empty reply without
    a call (finish reason ``no_retry``)."""

    def __init__(self, engine, episode: Episode, temperature: float, max_reply_tokens: Optional[int] = None,
                 retries: bool = True) -> None:
        super().__init__()
        self._engine = engine
        self._temperature = temperature
        self._max_reply_tokens = max_reply_tokens
        self._retries = retries
        self._steps = max(episode.doc_steps, len(episode.saved.iterations))

    def _reply(self, record: CallRecord, max_tokens: int) -> None:
        if record.attempt > 1 and not self._retries:
            record.finish_reason = NO_RETRY
            return
        if self._max_reply_tokens is not None:
            max_tokens = min(max_tokens, self._max_reply_tokens)
        left = self._steps + 1 - (record.step or 0)
        gen = self._engine.generate(record.messages, temperature=self._temperature, max_tokens=max_tokens,
                                    priority=-left)
        record.reply = gen.text or ""
        record.prompt_ids = gen.prompt_ids
        record.response_ids = gen.response_ids
        record.logprobs = gen.logprobs
        record.finish_reason = gen.finish_reason


def gate_failed(client: ChainClient, record: Dict[str, Any]) -> bool:
    """The step *record* just made fails the chain's gate (``reward.chain_gate``):
    its call did not pass, or the chain's last reply was cut off."""
    return not step_passes(record) or bool(client.calls and client.calls[-1].finish_reason == TRUNCATED)


def run_chains(jobs: List[Tuple[Episode, str]], engine, store: DocumentStore, temperature: float,
               on_done: Optional[Callable[[], None]] = None, max_reply_tokens: Optional[int] = None,
               stop_failed: bool = False) -> List[ChainResult]:
    """One chain per ``(episode, beliefs)`` of *jobs*, all at once, each in
    its own thread; in the order of *jobs*.  *on_done*: called as each chain
    ends (a progress bar's update; any thread).  *stop_failed*: a training
    chain (see the module docstring)."""
    if not jobs:
        return []
    stop = gate_failed if stop_failed else None
    with ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="chain") as pool:
        futures = [pool.submit(run_chain, ep, SampledClient(engine, ep, temperature, max_reply_tokens,
                                                            retries=not stop_failed), store, beliefs, stop)
                   for ep, beliefs in jobs]
        if on_done is not None:
            for f in futures:
                f.add_done_callback(lambda _: on_done())
        return [f.result() for f in futures]
