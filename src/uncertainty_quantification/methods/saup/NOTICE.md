# NOTICE

This package implements the training-free variants of **SAUP** (Situation Awareness Uncertainty
Propagation), SAUP-P and SAUP-D, and its uniform RMS propagation:

- Paper: Qiwei Zhao et al., "SAUP: Situation Awareness Uncertainty Propagation on LLM Agent",
  ACL 2025, arXiv 2412.01033.
- Code: none released by its authors (none linked from the paper; none found on GitHub,
  2026-12-03). The implementation follows the arXiv v1 source: Eq. 1 (weighted RMS), Algorithm 1
  (D_a, D_o, plain distance weights) and Sec. 3.3 (Dis from a RoBERTa model fine-tuned on SQuAD v2).

Another group's version exists and is not used here: `calculate_saup_score` of agent-tracer
(`src/tau2/metrics/uncertainty.py`, in sinatayebati/agent-tracer, TRACER's code, and in its fork
in icip-cas/RUPA at commit `3665f19`). It weighs each step's U_i (the token NLL) by
W_i = 1 + alpha * Da_i + beta * Do_agent_i + gamma * Do_user_i, with TRACER's embedding-based
repetition and coherence distances, and keeps Eq. 1's RMS. RUPA's GAIA evaluation of it
(`scripts/evaluation/evaluate_gaia_saup_metrics.py`) finds no Da/Do in its runs and so scores
W_i = 1, the uniform RMS (our "RMS (uniform)").

The question-answering score of `distance.py` ports the span scoring of the Hugging Face
transformers 4 `QuestionAnsweringPipeline` (Apache License 2.0), dropped in transformers 5. The
model is `deepset/roberta-base-squad2` (CC-BY-4.0).

What the paper leaves out and is chosen here (stated in `method.py`): SAUP-P's weights, the
"extra logical term", Dis's checkpoint and score, the argument order of D_a and the confidence
map. The step uncertainty U_i is the paper's Eq. 3 (the mean -logprob of the step's generated
tokens, from the agent's saved logprobs: `shared/agent_logprobs.py`, `shared/token_measures.py`).
