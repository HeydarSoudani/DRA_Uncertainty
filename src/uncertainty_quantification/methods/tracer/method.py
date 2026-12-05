"""TRACER, text-only, on the agent's trajectory (``--uq-method tracer``).

Paper:        "TRACER: Trajectory Risk Aggregation for Critical Episodes in
              Agentic Reasoning", ICML 2026, arXiv 2602.11409.
Code:         https://github.com/sinatayebati/agent-tracer (commit dba3de2;
              ``src/tau2/metrics/uncertainty.py``,
              ``src/tau2/orchestrator/orchestrator.py``), ported here.
Adapted from: DoG, "Sniffing Out Overconfidence" (NeurIPS 2026), Appendix K.4:
              text-only TRACER (no log-probabilities, no user: U = 0, γ = 0)
              with a Brier-tuned grid and a polarity bit.

What it does (no LLM call).  Each agent message is a step with two
embedding-based signals (``score``, ``signals``): repetition Da (the
message's text against the last 3 agent texts: clip(cosine) × Jaccard of
content words; or an exact repeat of a tool call of the last 5 tool turns)
and coherence Do_agent (1 - cosine between a tool-calling message and its
observations).  A step's risk is the largest weighted signal; the
trajectory's risk mixes the mean of its worst top-k% steps with its worst
step; the confidence is ``1 - clip(risk, 0, 1)``.

This stage saves every step's signals and the score of TRACER's default
configuration (α = β = γ = 1, top 10%, w = 0.1; "TRACER (default)",
label-free).  The tuned score (DoG's grid and polarity, chosen by Brier on
correctness labels) needs labels: the evaluation fits it out of fold
(``evaluation.uq.tracer``).

Where it departs from TRACER's code, and why:
* Embeddings: Qwen3-Embedding-4B in float16 on the local GPU
  (``embedder``; TRACER: Vertex AI text-embedding-004, DoG: OpenAI
  text-embedding-3-large; neither is reachable here), each text cut to its
  last 60,000 characters, TRACER's own cut (DoG K.4 cut to 8k tokens
  instead).  Distances differ between embedders: the tuned weights absorb
  it, the default configuration does not.  The stage stops before running
  when no GPU is visible (``check_inputs``).
* A message's content is the turn's reasoning (TRACER: the agent's visible
  text; our agents' reasoning is their only text); the answer turn's is its
  reasoning and the agent's generation.
* No user steps, no U_i (DoG K.4).
* Steps: one per search iteration and one for the answer turn (``score``;
  DoG's exact step cut is not public).  A trajectory without steps scores
  0 risk, confidence 1.0, as TRACER's ``calculate_tracer_score``.

Per-query file ``uq/tracer/{query_id}.jsonl``, schema_version 1::

    line 1  {"record": "meta", "schema_version": 1, "query_id": "q1", "question": "...",
             "agent_messages": 13, "embedded_texts": 27}
    steps   {"record": "step", "query_id": "q1", "step": 1, "text_repetition": 0.12, "tool_repetition": 0.0,
             "da": 0.12, "do_agent": 0.41, "calls": 1}
    last    {"record": "final", "query_id": "q1", "confidence": 0.58, "tracer_score": 0.42,
             "da": [...], "do_agent": [...]}
"""

from typing import Any, Callable, Dict, Optional

from ...base import DocsOf, Score, UQMethod, UQOutput, UQScorer
from ...shared.saved_query import SavedQuery
from .embedder import EMBED_DEVICE, EMBED_DTYPE, EMBEDDER_NAME, EMBEDDER_PATH, MAX_CHARS, Embedder, QueryEmbeddings
from .score import TracerConfig, agent_messages, canonical_confidence, step_signals, tracer_score
from .signals import TEXT_HISTORY, TOOL_HISTORY


class TracerUQ(UQMethod):
    """TRACER's step signals and its default score (module docstring)."""

    name = "tracer"
    description = ("TRACER: trajectory risk from embedding-based repetition and action-observation coherence per "
                   "step, top-k + max aggregation; text-only as in DoG App. K.4; tuned out of fold in the evaluation")
    tasks = ("qa",)
    uses_llm = False
    reads_documents = True
    schema_version = 1
    eval_min_schema = 1
    scores = (Score("TRACER (default)", "tracer_default", "confidence", headline=True),)
    calibrated_scores = (Score("TRACER (tuned, CV)", "tracer_cv", "confidence", headline=True),)

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.embedder: Optional[Embedder] = None

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        # Not torch's view: CUDA started now would keep every GPU before the
        # stage's plan restricts them.
        from pipeline.resources import count_gpus
        if not count_gpus():
            raise SystemExit("tracer embeds with Qwen3-Embedding-4B on a GPU: none is visible")

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "embedder": EMBEDDER_NAME, "embedder_path": EMBEDDER_PATH,
                "embed_dtype": EMBED_DTYPE, "embed_device": EMBED_DEVICE, "embed_max_chars": MAX_CHARS,
                "embed_truncation": "left", "max_passage_tokens": self.max_passage_tokens(),
                "default_config": vars(TracerConfig()), "history": {"text": TEXT_HISTORY, "tool": TOOL_HISTORY},
                "message_content": "turn reasoning", "user_steps": False, "code": "sinatayebati/agent-tracer@dba3de2"}

    def local_gpu_gb(self) -> float:
        """Its embedder's (``pipeline.resources.encoder_gpu_gb``)."""
        from pipeline.resources import encoder_gpu_gb
        return encoder_gpu_gb(EMBEDDER_NAME)

    def serve(self):
        import contextlib

        @contextlib.contextmanager
        def loaded():
            self.embedder = Embedder().load(self.ctx.gpu_ids[0] if self.ctx.gpu_ids else None)
            try:
                yield
            finally:
                self.embedder.unload()
                self.embedder = None
        return loaded()

    def new_scorer(self) -> "TracerScorer":
        if self.embedder is None:
            raise RuntimeError("tracer: enter serve() first (it loads the embedder)")
        return TracerScorer(self.embedder, self.max_passage_tokens())


class TracerScorer(UQScorer):
    """The signals of one query at a time on the shared embedder."""

    def __init__(self, embedder: Embedder, max_passage_tokens: Optional[int]) -> None:
        self.embedder = embedder
        self.max_passage_tokens = max_passage_tokens

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        messages = agent_messages(saved, docs_of, self.max_passage_tokens)
        embed = QueryEmbeddings(self.embedder)
        progress(f"TRACER embeddings ({len(messages)} messages)")
        embed.prefetch([t for m in messages for t in (m.text(), m.observation_text() if m.calls else "")])
        steps = step_signals(messages, embed)
        da = [s["da"] for s in steps]
        do_agent = [s["do_agent"] for s in steps]
        score = tracer_score(da, do_agent, TracerConfig())
        meta = {"agent_messages": len(messages), "embedded_texts": len(embed.cache)}
        final = {"confidence": canonical_confidence(score), "tracer_score": score, "da": da, "do_agent": do_agent}
        return UQOutput(meta=meta, steps=[{"step": i + 1, **s} for i, s in enumerate(steps)], final=final)
