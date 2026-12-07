"""TRACER on the agent's trajectory, in two variants: the original, with the
agent's token uncertainty U_i (``--uq-method tracer``), and DoG's text-only
one (``--uq-method tracer_text``).

Paper:        "TRACER: Trajectory Risk Aggregation for Critical Episodes in
              Agentic Reasoning", ICML 2026, arXiv 2602.11409 (Sec. III-B,
              Eq. 7: U_t).
Code:         https://github.com/sinatayebati/agent-tracer (commit dba3de2;
              ``src/tau2/metrics/uncertainty.py``,
              ``src/tau2/orchestrator/orchestrator.py``), ported here.
Adapted from: DoG, "Sniffing Out Overconfidence" (NeurIPS 2026), Appendix K.4:
              text-only TRACER (no log-probabilities, no user: U = 0, γ = 0)
              with a Brier-tuned grid and a polarity bit (``tracer_text``).

What it does (no LLM call).  Each agent message is a step with two
embedding-based signals (``score``, ``signals``): repetition Da (the
message's text against the last 3 agent texts: clip(cosine) × Jaccard of
content words; or an exact repeat of a tool call of the last 5 tool turns)
and coherence Do_agent (1 - cosine between a tool-calling message and its
observations); ``tracer`` adds the step's U_i.  A step's risk is the
largest weighted signal, ``max(U_i, α·Da_i, β·Do_agent_i)``; the
trajectory's risk mixes the mean of its worst top-k% steps with its worst
step.

U_i (``tracer``): TRACER's Eq. 7, the mean -log p of the step's content
tokens (p <= π0, not a stop word, punctuation or a number), as agent-tracer's
``calculate_normalized_entropy`` computes it (π0 = exp(-0.05), its stop
words; ``shared.token_measures.tracer_u``; 1e-4 when no content token is
left), over the tokens the agent generated at the step
(``shared.agent_logprobs``: its reasoning and its tool call or answer, the
chat template's markup dropped), each token's text decoded alone as an API
returns it.  agent-tracer's orchestrator feeds ``get_uncertainty_stats``
(the unfiltered mean of every token) instead; the paper's Eq. 5-7 is the
filtered one ("Averaging token-level surprisal over all tokens can be
dominated by structural and function-word tokens ... We thus only aggregate
on content-bearing tokens"), and so is the code's own tuning script
(``optimize_tracer_parameters.py``: ``calculate_normalized_entropy``).
The paper gives no π0, stop words or ε: the code's.

Scores.  The label-free ones are at TRACER's default configuration
(``TRACERConfig()``: α = β = γ = 1, top 10%, w = 0.1; the paper states no
values):
* ``tracer``: "TRACER (default)", the confidence ``-score`` (TRACER ranks
  trajectories by its risk; U_i has no upper bound, so DoG's
  ``1 - clip(score, 0, 1)`` would tie most of them at 0): AUROC only.
  Its tuned score, "TRACER (tuned, CV)", is TRACER's own: the paper tunes
  θ on labelled trajectories (App. A-G; "tuned on held-out validation
  episodes", Sec. IV-C), its code by a coarse grid, a fine search and then
  w, each by AUROC (``score.tune_tracer``); the evaluation runs it out of
  fold (``evaluation.uq.tracer``), AUROC only.  At the default θ, U_i is
  the step's largest risk almost everywhere: U_i runs 0.4-3.5 (median
  1.5-2.5) against Da <= 1 and Do_agent = 1 - cosine (rarely past 1), and
  it was the risk of 167 of 171 steps on 3 queries per dataset
  (2026-12-07), so the default score is close to a top-10% + max
  aggregate of U_i alone; the tuned θ decides how much the embedding
  signals count;
* ``tracer_text``: "TRACER text-only (default)", ``1 - clip(score, 0, 1)``
  (DoG's canonical mapping).  Its tuned score (DoG's grid and polarity,
  chosen by Brier on correctness labels) needs labels: the evaluation fits
  it out of fold (``evaluation.uq.tracer``).  Re-checked against K.4
  (2026-12-07): its α, β, top-k and w values, the (0, 0) exclusion, the
  polarity bit, γ = 0 and the Brier choice are the grid's (63,778
  configurations).  The polarity bit matters: every configuration DoG
  tuned chose the reversed mapping c = clip(score, 0, 1) (its Table 21).
  On 3 queries per dataset (2026-12-07) the longest step text was 8.3k
  characters and the longest observation 14.8k (about 4k tokens), so
  neither DoG's 8k-token cut nor TRACER's 60,000-character one cuts
  anything; and every message had one search call, so our step (one per
  message) is DoG's step (one per tool call) in practice.

Where it departs from TRACER's code, and why:
* Embeddings: Qwen3-Embedding-4B in float16 on the local GPU
  (``embedder``; TRACER: Vertex AI text-embedding-004, DoG: OpenAI
  text-embedding-3-large; neither is reachable here), each text cut to its
  last 60,000 characters, TRACER's own cut (DoG K.4 cut to 8k tokens
  instead).  Distances differ between embedders: the tuned weights absorb
  it, the default configuration does not.  A GPU method (``needs_gpu``):
  it runs in the uq stage's own-GPU phase, and the embedder refuses to load
  without a GPU.
* A message's content is the turn's reasoning (TRACER: the agent's visible
  text; our agents' reasoning is their only text); the answer turn's is its
  reasoning and the agent's generation.
* No user steps (γ has nothing to weigh).
* Steps: one per search iteration and one for the answer turn (``score``;
  DoG's exact step cut is not public).  A trajectory without steps scores
  0 risk, as TRACER's ``calculate_tracer_score``.

Records of a query (its line of ``uq/tracer_text/queries.jsonl``, read back by ``utils.run_files.uq``), schema_version 1, and
``uq/tracer/queries.jsonl``, schema_version 2 (``tokens_scored``,
``markup_tokens`` and ``dropped_calls`` in the meta line, ``u`` and
``tokens`` per step, ``u`` in the final line, its confidence
``-tracer_score``)::

    line 1  {"record": "meta", "schema_version": 1, "query_id": "q1", "question": "...",
             "agent_messages": 13, "embedded_texts": 27}
    steps   {"record": "step", "query_id": "q1", "step": 1, "text_repetition": 0.12, "tool_repetition": 0.0,
             "da": 0.12, "do_agent": 0.41, "calls": 1}
    last    {"record": "final", "query_id": "q1", "confidence": 0.58, "tracer_score": 0.42,
             "da": [...], "do_agent": [...]}

A ``tracer`` query without its logprobs file, without agent steps, or with
a step without tokens, has ``error`` and no score
(``shared.agent_logprobs.step_uncertainties``).  Schema 2 of ``tracer`` (2026-12-07):
the original TRACER with U_i; its schema 1 was the text-only variant, now
``tracer_text``.  Its tuned score (2026-12-07) reads the saved ``u``,
``da`` and ``do_agent``: no rerun.
"""

from typing import Any, Callable, ClassVar, Dict, List, Optional

from utils.run_files.uq import Precise

from ...base import DocsOf, Score, UQMethod, UQOutput, UQScorer
from ...shared.agent_logprobs import AgentTokenizer, agent_tokenizer, step_uncertainties
from ...shared.saved_query import SavedQuery
from ...shared.token_measures import TRACER_LOGPROB_CUT, tracer_u
from .embedder import EMBED_DEVICE, EMBED_DTYPE, EMBEDDER_NAME, EMBEDDER_PATH, MAX_CHARS, Embedder, QueryEmbeddings
from .score import TracerConfig, agent_messages, canonical_confidence, step_signals, tracer_score
from .signals import TEXT_HISTORY, TOOL_HISTORY

#: The code ported.
CODE = "sinatayebati/agent-tracer@dba3de2"


class TracerTextUQ(UQMethod):
    """DoG's text-only TRACER: the step signals and its default score
    (module docstring)."""

    name = "tracer_text"
    description = ("TRACER text-only (DoG App. K.4): trajectory risk from embedding-based repetition and "
                   "action-observation coherence per step, top-k + max aggregation; tuned out of fold in the "
                   "evaluation")
    tasks = ("qa",)
    uses_llm = False
    reads_documents = True
    #: Its embedder (a 4B model on long step texts): too slow on a CPU.
    needs_gpu = True
    schema_version = 1
    eval_min_schema = 1
    scores = (Score("TRACER text-only (default)", "tracer_text_default", "confidence", headline=True),)
    calibrated_scores = (Score("TRACER text-only (tuned, CV)", "tracer_text_cv", "confidence", headline=True),)
    #: The step uncertainty: none (U_i = 0).
    u_source: ClassVar[str] = "none (U_i = 0, DoG App. K.4)"

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.embedder: Optional[Embedder] = None

    def settings(self) -> Dict[str, Any]:
        return {**super().settings(), "embedder": EMBEDDER_NAME, "embedder_path": EMBEDDER_PATH,
                "embed_dtype": EMBED_DTYPE, "embed_device": EMBED_DEVICE, "embed_max_chars": MAX_CHARS,
                "embed_truncation": "left", "max_passage_tokens": self.max_passage_tokens(),
                "default_config": vars(TracerConfig()), "history": {"text": TEXT_HISTORY, "tool": TOOL_HISTORY},
                "message_content": "turn reasoning", "user_steps": False, "code": CODE, "u": self.u_source}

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
            raise RuntimeError(f"{self.name}: enter serve() first (it loads the embedder)")
        return TracerScorer(self.embedder, self.max_passage_tokens())


class TracerUQ(TracerTextUQ):
    """The original TRACER: the step signals and the agent's U_i (module
    docstring)."""

    name = "tracer"
    description = ("TRACER: trajectory risk from the agent's step token uncertainty (Eq. 7), embedding-based "
                   "repetition and action-observation coherence per step, top-k + max aggregation")
    needs_logprobs = True
    schema_version = 2
    eval_min_schema = 2
    scores = (Score("TRACER (default)", "tracer_default", "confidence", headline=True, probability=False),)
    #: TRACER's own search, out of fold (``evaluation/uq/tracer``; module docstring).
    calibrated_scores = (Score("TRACER (tuned, CV)", "tracer_cv", "confidence", headline=True, probability=False),)
    u_source = (f"Eq. 7: mean -logprob of the step's content tokens (logprob <= {TRACER_LOGPROB_CUT}, "
                "not a stop word, punctuation or a number; calculate_normalized_entropy), markup dropped")

    def new_scorer(self) -> "TracerScorer":
        if self.embedder is None:
            raise RuntimeError("tracer: enter serve() first (it loads the embedder)")
        return TracerScorer(self.embedder, self.max_passage_tokens(), self.ctx.run_dir,
                            agent_tokenizer(self.ctx.run_config))


class TracerScorer(UQScorer):
    """The signals of one query at a time on the shared embedder, and its
    U_i when given the agent's tokenizer (``tracer``)."""

    def __init__(self, embedder: Embedder, max_passage_tokens: Optional[int], run_dir=None,
                 tokenizer: Optional[AgentTokenizer] = None) -> None:
        self.embedder = embedder
        self.max_passage_tokens = max_passage_tokens
        self.run_dir = run_dir
        self.tokenizer = tokenizer

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        u: Optional[List[float]] = None
        us = None
        if self.tokenizer is not None:
            # U_i per agent step: the messages' order (agent_messages and
            # agent_steps cut the same steps).
            us = step_uncertainties(self.run_dir, saved, self.tokenizer,
                                    lambda t: tracer_u(t, self.tokenizer.token_text))
            if us.error:
                return UQOutput(meta=us.meta, steps=us.lines,
                                final={"confidence": None, "tracer_score": None, "da": None, "do_agent": None,
                                       "u": [line["u"] for line in us.lines] or None, "error": us.error})
            u = us.u
        messages = agent_messages(saved, docs_of, self.max_passage_tokens)
        if u is not None and len(u) != len(messages):
            raise RuntimeError(f"{saved.qid}: {len(u)} agent steps with U, {len(messages)} TRACER messages")
        embed = QueryEmbeddings(self.embedder)
        progress(f"TRACER embeddings ({len(messages)} messages)")
        embed.prefetch([t for m in messages for t in (m.text(), m.observation_text() if m.calls else "")])
        steps = step_signals(messages, embed)
        da = [s["da"] for s in steps]
        do_agent = [s["do_agent"] for s in steps]
        score = tracer_score(da, do_agent, TracerConfig(), u)
        meta = {"agent_messages": len(messages), "embedded_texts": len(embed.cache)}
        if u is None:
            final = {"confidence": canonical_confidence(score), "tracer_score": score, "da": da, "do_agent": do_agent}
            return UQOutput(meta=meta, steps=[{"step": i + 1, **s} for i, s in enumerate(steps)], final=final)
        lines = [{"step": i + 1, **s, "tokens": line["tokens"], "u": line["u"]}
                 for i, (s, line) in enumerate(zip(steps, us.lines))]
        final = {"confidence": Precise(-score), "tracer_score": Precise(score), "da": da, "do_agent": do_agent,
                 "u": [line["u"] for line in us.lines], "error": None}
        meta.update({k: v for k, v in us.meta.items() if k not in ("agent_steps", "searches")})
        return UQOutput(meta=meta, steps=lines, final=final)
