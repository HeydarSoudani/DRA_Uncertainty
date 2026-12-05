"""SAUP on the agent's trajectory, its training-free variants SAUP-P and
SAUP-D (``--uq-method saup``; its U_i from ``--step-u``, default ``p_true_local``).

Paper:  "SAUP: Situation Awareness Uncertainty Propagation on LLM Agent"
        (Zhao et al., ACL 2025), arXiv 2412.01033.
Code:   none released by its authors (``NOTICE.md``); this follows the
        paper's text (arXiv v1 source: Eq. 1, Algorithm 1, Sec. 3.3).
        Another group's version, agent-tracer's ``calculate_saup_score``
        (in the TRACER and RUPA repositories), weighs U_i by
        1 + alpha*Da + beta*Do_agent + gamma*Do_user from embedding
        distances; RUPA's GAIA evaluation has no Da/Do and so scores the
        uniform RMS, our "RMS (uniform)".  Not run here.

What it does.  Each agent step (``shared.agent_steps``: one per search
iteration, all its searches in it, then the answer turn) has its step
uncertainty U_i and a situational weight W_i; the agent's uncertainty is
their weighted root mean square, U_agent = sqrt((1/N) sum (W_i U_i)^2)
(``aggregate``).  Three weightings, three scores:

* "SAUP-P": position weights, W_i = i / N; confidence 1 - U_agent;
* "SAUP-D": distance weights, W_i = D_a,i + D_o,i, with D_a,i =
  Dis(question, Z_i) (the question against the trajectory up to and
  including step i) and D_o,i = Dis(A_i, O_i) (a search query against its
  documents; the mean over the step's searches that returned documents, 0
  when none did and at the answer step, which observes nothing); Dis is the
  inverse of a RoBERTa SQuAD v2 score (``distance``, texts in
  ``trajectory``); confidence 1 / (1 + U_agent);
* "RMS (uniform)": W_i = 1, the paper's unweighted propagation (its
  Table 3); confidence 1 - U_agent.

U_i is the same as RUPA's (``shared.step_u``, the U function ``--step-u``
with ``--uq-model``): a query whose ``uq/rupa/{model}/`` file exists, of
RUPA's schema, made with the same U settings as this stage's (its
``run_config.json`` entry's ``step_u``) and the same agent steps, takes its
U values and U error from that file (``u_source`` "rupa"; no LLM call);
any other query computes them here, one call per step (for the ablation
``p_true_prefix``, the answer step's taken from the ``p_true`` run when it
has it, as RUPA does) (``u_source`` "computed").  The step-local functions'
observation uncertainty (``u_obs``) is RUPA's: SAUP's D_o is its own.  ``rupa`` and ``p_true`` run first when asked in the
same stage (``reuses``).  The values are the same either way: U is
rounded to 4 decimals before the propagation, as RUPA's file holds it.
A query's ``tokens`` are its U calls' usage in both cases (taken from
RUPA's meta line when reused), so the cost rows show the method's cost.

A step whose U call fails (an API error, a reply without logprobs) leaves
the query unsaved, and the next uq stage runs it again; a query with a
step without U (a prompt past the model's window ends its U; a reply
without a True/False token) is saved with ``error`` and no score, as RUPA.
A query without agent steps has no score either.

Where it departs from the paper, and why:
* U_i is the U function's value (``p_true_local``: 1 - P(True) that the
  step is sound, judged on the step before and the step; ``p_true_prefix``:
  1 - P(True) of the answer given τ up to the step), not the normalized log-likelihood of the step's
  thought and action tokens (Eq. 3): the agents' token logprobs are not
  saved.
* Steps: one per search iteration (the paper's ReAct step has one action);
  D_o is the mean over its searches.
* What the paper leaves out, chosen here: SAUP-P's W_i = i / N (it says
  only "greater weight to steps closer to the final answer"); no "extra
  logical term" (named, never defined); Dis's checkpoint and score
  (``distance``); the question as the question and Z_i as the context in
  D_a (the paper writes Dis(Z_n, Q)); the confidence maps.
* Not run: SAUP-PD (its balance factor is not given) and SAUP-HMMD (an HMM
  trained on hand-labelled trajectory states).

Run: ``uq/saup/{model}/`` (``{model}`` the short ``--uq-model`` name, the
U function's LLM).  The U function and the distance model are recorded in
the run's settings: other ones run every query again.

Per-query file ``uq/saup/{model}/{query_id}.jsonl``, schema_version 1::

    line 1  {"record": "meta", "schema_version": 1, "query_id": "q1", "question": "...",
             "u_function": "p_true_local", "u_source": "rupa", "agent_steps": 7, "searches": 12,
             "distance_windows": 85,
             "tokens": {"input_tokens": .., "output_tokens": .., "total_tokens": .., "num_calls": 7}}
    steps   {"record": "step", "query_id": "q1", "step": 1, "kind": "search", "searches": 2, "u": 0.31,
             ...the U function's fields when computed here (p_true_local: u_obs, p_step, p_documents, prompt_chars, reply, ..),
             "w_position": 0.14, "d_a": 3.2, "d_o": 1.4, "observed_searches": 2, "w_distance": 4.6}
    last    {"record": "final", "query_id": "q1", "confidence_p": 0.71, "confidence_d": 0.45,
             "confidence_rms": 0.66, "u_agent_p": 0.29, "u_agent_d": 1.22, "u_agent_rms": 0.34,
             "u": [0.31, ...], "w_position": [...], "w_distance": [...], "error": null}

``u`` of the final line has one value per agent step, None where a step has
none.  A query without a score has step lines with the U fields only (up
to the step that ended it) and no weights.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from utils.run_files import read_uq_file, uq_dir
from utils.run_files.run_config import read_run_config, uq_config_of

from ...base import DocsOf, Score, UQMethod, UQOutput, UQScorer
from ...shared.agent_steps import AgentStep, agent_steps
from ...shared.saved_query import SavedQuery
from ...shared.step_u import (STEP_U_FUNCTIONS, StepScorer, StepUncertainty, step_u_class, step_u_function,
                              step_uncertainties)
from ..rupa.method import RupaUQ
from . import distance
from .aggregate import bounded_confidence, position_weights, unbounded_confidence, weighted_rms
from .distance import QueryDistances, SquadModel
from .trajectory import step_actions, step_text

#: The paper.
PAPER = "arXiv 2412.01033 (ACL 2025); no code released"
#: Decimals of U before the propagation (RUPA's file's).
U_DECIMALS = 4


def _plain(value: Any) -> Any:
    """*value* as ``run_config.json`` holds it (tuples as lists)."""
    return json.loads(json.dumps(value))


def rupa_u(path: Path, steps: List[AgentStep]) -> Optional[Tuple[List[Optional[float]], Optional[str], Any]]:
    """``(u, error, tokens)`` of a RUPA file of the query, None when it has
    none of RUPA's schema with a final line for these agent steps."""
    meta, _, final = read_uq_file(path)
    if (meta is None or final is None or meta.get("schema_version") != RupaUQ.schema_version
            or meta.get("agent_steps") != len(steps) or len(final.get("u") or []) != len(steps)):
        return None
    return final["u"], final.get("error"), meta.get("tokens")


class SaupUQ(UQMethod):
    """U_i per step (RUPA's when saved), three weightings, the weighted RMS
    (module docstring)."""

    name = "saup"
    description = ("SAUP-P and SAUP-D: weighted RMS of the step uncertainty --step-u (" + ", ".join(STEP_U_FUNCTIONS)
                   + "; RUPA's saved U reused) with position or question/observation distance weights "
                   "(RoBERTa SQuAD v2, on a GPU), and the uniform RMS")
    tasks = ("qa",)
    uses_llm = True
    reads_documents = True
    schema_version = 1
    eval_min_schema = 1
    scores = (Score("SAUP-P", "saup_p", "confidence_p"),
              Score("SAUP-D", "saup_d", "confidence_d", headline=True),
              Score("RMS (uniform)", "saup_rms", "confidence_rms"))
    reuses = ("p_true", "rupa")      # p_true_prefix's answer-step call; rupa's U

    @classmethod
    def check_inputs(cls, dataset: str, split: str, data_path: Optional[str], uq_model: Optional[str],
                     options: Dict[str, Any]) -> None:
        try:
            function = step_u_class(step_u_function(options))
        except KeyError as exc:
            raise SystemExit(str(exc)) from None
        function.check_inputs(uq_model)
        # Not torch's view: CUDA started now would keep every GPU before the
        # stage's plan restricts them.
        from pipeline.resources import count_gpus
        if not count_gpus():
            raise SystemExit("saup scores its distances with RoBERTa (SQuAD v2) on a GPU: none is visible")

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.function: StepUncertainty = step_u_class(step_u_function(ctx.options))(
            ctx.uq_model, ctx.uq_model_name, self.max_passage_tokens(), ctx.run_dir)
        self.model: Optional[SquadModel] = None
        # RUPA's run whose U is reused: found by prepare.
        self.rupa_dir: Optional[Path] = None

    def settings(self) -> Dict[str, Any]:
        """The paper, the weights and confidences, the distance model, and
        the U function's settings (another U function, call or distance
        model: run again)."""
        return {**super().settings(), "paper": PAPER, "max_passage_tokens": self.max_passage_tokens(),
                "u_decimals": U_DECIMALS,
                "weights": {"position": "i / N", "distance": "D_a + D_o (D_o: mean over searches with documents; "
                                                             "0 when none, answer step 0)", "uniform": 1},
                "confidence": {"position": "1 - U_agent", "uniform": "1 - U_agent",
                               "distance": "1 / (1 + U_agent)"},
                "distance": distance.settings(), "step_u": self.function.settings()}

    def local_gpu_gb(self) -> float:
        """Its distance model's (``distance.GPU_GB``)."""
        return distance.GPU_GB

    def serve(self):
        import contextlib

        @contextlib.contextmanager
        def loaded():
            self.model = SquadModel().load(self.ctx.gpu_ids[0] if self.ctx.gpu_ids else None)
            try:
                yield
            finally:
                self.model.unload()
                self.model = None
        return loaded()

    def prepare(self) -> None:
        """RUPA's run of the same model when made with the same U settings
        (read now: a rupa run earlier in this stage has saved its entry),
        and the U function's own setup."""
        rupa_run = RupaUQ.run_name(self.ctx.uq_model_name)
        entry = uq_config_of(read_run_config(self.ctx.run_dir), rupa_run) or {}
        same = _plain(entry.get("step_u")) == _plain(self.function.settings())
        self.rupa_dir = uq_dir(self.ctx.run_dir, rupa_run) if same else None
        print("[UQ] saup: " + (f"U from {rupa_run} where a query has a file" if same else
                              f"no {rupa_run} run with this stage's U settings: U computed here"))
        self.function.prepare()
        note = self.function.note()
        if note:
            print(f"[UQ] saup: {note} (where U is not {RupaUQ.name}'s)")

    def new_scorer(self) -> "SaupScorer":
        if self.model is None:
            raise RuntimeError("saup: enter serve() first (it loads the distance model)")
        return SaupScorer(self.function.name, self.function.new_scorer(), self.model, self.rupa_dir,
                          self.max_passage_tokens())


class SaupScorer(UQScorer):
    """One query at a time: its U per step (RUPA's file or its U function),
    then the distances and the three weightings."""

    def __init__(self, function: str, step_scorer: StepScorer, model: SquadModel, rupa_dir: Optional[Path],
                 max_passage_tokens: Optional[int]) -> None:
        self.function = function
        self.step_scorer = step_scorer
        self.model = model
        self.tokenizer = model.new_tokenizer()
        self.rupa_dir = rupa_dir
        self.max_passage_tokens = max_passage_tokens

    def step_u(self, saved: SavedQuery, steps: List[AgentStep], docs_of: Optional[DocsOf],
               progress: Callable[[str], None]) -> Tuple[Optional[UQOutput], Dict[str, Any], List[Dict[str, Any]],
                                                        List[Optional[float]], Optional[str]]:
        """``(failed, meta, lines, u, error)``: *failed* set (and nothing else)
        when a U call failed."""
        reused = rupa_u(self.rupa_dir / f"{saved.qid}.jsonl", steps) if self.rupa_dir is not None else None
        meta: Dict[str, Any] = {"u_function": self.function, "u_source": "rupa" if reused else "computed",
                                "agent_steps": len(steps), "searches": sum(s.searches for s in steps)}
        if reused is not None:
            u, error, tokens = reused
            if tokens is not None:
                meta["tokens"] = tokens
            lines = [{"step": s.step, "kind": s.kind, "searches": s.searches, "u": v} for s, v in zip(steps, u)]
            if error and error.startswith("step "):    # the steps after the one that ended RUPA's U
                last = int(error.split(":", 1)[0].split()[1])
                lines = lines[:last]
            return None, meta, lines, list(u), error
        us = step_uncertainties(self.step_scorer, self.function, saved, steps, docs_of, progress)
        if us.failed:
            return UQOutput(failed=us.failed), {}, [], [], None
        if us.tokens is not None:
            meta["tokens"] = us.tokens
        u = [round(v, U_DECIMALS) if v is not None else None for v in us.u]
        for line in us.lines:
            if line["u"] is not None:
                line["u"] = round(line["u"], U_DECIMALS)
        return None, meta, us.lines, u, us.error

    def score(self, saved: SavedQuery, docs_of: Optional[DocsOf],
              progress: Callable[[str], None]) -> UQOutput:
        steps = agent_steps(saved)
        failed, meta, lines, u, error = self.step_u(saved, steps, docs_of, progress)
        if failed is not None:
            return failed
        if not steps:
            error = "no agent steps"
        final: Dict[str, Any] = {"confidence_p": None, "confidence_d": None, "confidence_rms": None,
                                 "u_agent_p": None, "u_agent_d": None, "u_agent_rms": None, "u": u,
                                 "w_position": None, "w_distance": None, "error": error}
        if error:
            return UQOutput(meta=meta, steps=lines, final=final)

        progress(f"SAUP distances ({len(steps)} steps)")
        dist = QueryDistances(self.model, self.tokenizer)
        texts = [step_text(saved, s, docs_of, self.max_passage_tokens) for s in steps]
        d_a = dist.distances([(saved.question, "\n\n".join(texts[:i + 1])) for i in range(len(steps))])
        actions = [step_actions(saved, s, docs_of, self.max_passage_tokens) for s in steps]
        d_o_all = dist.distances([pair for pairs in actions for pair in pairs])
        d_o: List[float] = []
        at = 0
        for pairs in actions:
            values = d_o_all[at:at + len(pairs)]
            at += len(pairs)
            d_o.append(sum(values) / len(values) if values else 0.0)
        meta["distance_windows"] = dist.windows_scored

        w_p = position_weights(len(steps))
        w_d = [a + o for a, o in zip(d_a, d_o)]
        for line, wp, a, o, pairs, wd in zip(lines, w_p, d_a, d_o, actions, w_d):
            line.update(w_position=wp, d_a=a, d_o=o, observed_searches=len(pairs), w_distance=wd)
        u_p, u_d, u_rms = weighted_rms(u, w_p), weighted_rms(u, w_d), weighted_rms(u, [1.0] * len(u))
        final.update(confidence_p=bounded_confidence(u_p), confidence_d=unbounded_confidence(u_d),
                     confidence_rms=bounded_confidence(u_rms), u_agent_p=u_p, u_agent_d=u_d, u_agent_rms=u_rms,
                     w_position=w_p, w_distance=w_d)
        return UQOutput(meta=meta, steps=lines, final=final)
