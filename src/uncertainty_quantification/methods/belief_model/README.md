# Belief model (uncertainty quantification method `belief_model`)

A prompted belief state over each query's beliefs, plus per-step signals,
for deep research agents. It is one method of `src/uncertainty_quantification`
(`method.py`, `BeliefModelUQ`) and runs in the uq stage of
`experiments/inference/dra_inference.py` (`--stage uq --uq-method belief_model`,
`src/pipeline/uq_stage.py`), over the saved trajectories of any
agent, and never changes what the agent does.

## Layout

```
uncertainty_quantification/methods/belief_model/
  __init__.py        public API: code outside the package imports from here
  method.py          BeliefModelUQ: the uq method (settings, beliefs, scorer, file schema)
  belief_model.py    BeliefModel, the per-sample entry point
  core/              the belief itself
    types.py         statuses, belief kinds, query shapes, dataclasses
    issues.py        the issue code table (effect, role) and the sets by role
    state.py         BeliefState (b_t) and its apply rules
    certainty.py     certainty s_t of a belief
  update/            the LLM calls on the belief
    updater.py       LLMBeliefUpdater: prompt, reply parsing
    signal.py        BeliefUpdateSignal, CallPlan: when to call, applying the reply
    final_score.py   LLMFinalScorer: s_T from b_T and the final answer
    repair.py        one JSON-replying call with its parse retries
  init/              the beliefs of a query, made once per sample
    sources.py       LLM, banked, gold and fallback belief sources
    parsing.py       extractor reply parsing, belief kinds, set layout
    factory.py       the source of a dataset and belief_source; prepare
  text/              plain string helpers, no belief logic
    matching.py      letter-and-digit matching (alnum, contains_words)
    passages.py      span checks, passage titles, passage labels, Passage, Turn
                     (the agent's turn and the saved run: uncertainty_quantification/shared/)
  views/             text renderings of the belief
    belief_text.py   the belief as the update and final scorer prompts read it
    log_view.py      readable console and markdown logs
  eval_signals/      evaluation only, never shown to the agent
    retrieval_gain.py
  prompts/           one folder per call (belief_init, belief_update, belief_score): system.txt, user.txt, <shape>.txt; shared/wep_definitions.txt
```

Imports between the folders go one way: `text` -> `core` -> `prompts` ->
`views` -> `update` -> `belief_model` (`core` reads `text.matching`, so
`text` is the lowest layer); `beliefs` reads `core.types` and `prompts`.

## The belief

The belief state b_t gives each belief (an item "B<k>" of a fixed
per-query list) its candidates
(possible answers), the passages on each (+ it states a part for the
candidate, - it states the candidate fails a part), its most probable
candidate and its word of estimative probability (WEP,
`prompts/shared/wep_definitions.txt`), both judged by the update from all
the belief's passages, and the names the agent proposed that no passage
supports yet. A belief has one WEP: its most probable candidate carries
it, its other candidates have no status. On a report's aspect the
candidates are facts, the WEP rates how well the kept facts cover the
aspect, and a - removes a fact. An aggregate has no WEP of its own and
takes no belief item: a multi-clue query's target has as candidate the
name that is the most probable candidate of every clue, at the lowest of
their WEPs; a multi-member query's computed answer takes no
observation and has no candidates (always "unknown").

The agent's reasoning only proposes: a claim ("keep" or "drop") is
saved on its candidate and never removes one; a dropped proposal leaves
the proposals. Only a `-` passage on an aspect's fact removes it.

A step with a passage (new or shown before) makes one call (b_t = f(query, b_{t-1}, o_t)). It
records the claims of the agent's turns since the last call (reasoning
observations: they only propose or drop names), the passage
observations (a passage, a belief, a candidate and a stance, with the
spans that state it; attached to the candidate after the claims, and kept
as the belief's references), then per belief with a new passage
observation its most probable candidate, WEP and reason. Code checks that
the most probable candidate is listed with a + passage and that "unknown"
goes with no supported candidate, and takes the WEP as written. Other
steps carry the belief forward.

Each belief's statement (built by code from its WEP and most probable
candidate), its passages (per candidate and stance the latest
`views.belief_text.MAX_SUPPORT_LINES`, the earlier ones counted) and its
proposals are shown to the next update and, after the final update, to
the final scorer; the claims are saved. The certainty s_t of each step is a fixed function of the
statuses. On a short-answer query the answer turn is read in two calls:
the final belief update reads its reasoning, the final answer left out
(b_{T-1} -> b_T); then the final scorer reads b_T and the final answer only
and judges how likely the answer is correct (s_T, a word of estimative
probability, with a reason). A report makes no final call (with no passage
the final update could only change proposals, never s_T): b_T is the last
step's belief and s_T its certainty. For evaluation
only, it also saves the retrieval gain against the qrels.

## Per sample

```
reset(query_id, query)   the belief list C is created once (fixed for the
                         sample); b_0 has no candidate ("unknown")
observe(...)             called once per search iteration of the saved
                         trajectory with the iteration's queries, seen
                         documents and the agent's turn; returns and stores
                         the step record
finish_answer(reasoning, answer)
                         once, after the last step (the reasoning and the
                         answer apart): on a short-answer query
                         the final update on the answer turn's reasoning
                         (stored as one more step record, final_update
                         true), then the final scorer on b_T and the final
                         answer; a report makes no call (s_T: the
                         certainty of b_T); stores the final record
```

Order inside `observe` (the step's documents and the agent's turn move the
belief from b_{t-1} to b_t): b_t, then the retrieval gain (for evaluation
only). When the step has a document
(new or shown before, with the same label), one belief update call reads the agent's turns
since the last call and those passages, records the claims of the turns and
the passage observations, and gives the most probable candidate and WEP of
every belief with a new passage observation. Otherwise b_t = b_{t-1} and the turn
waits for the next call.

## Saved records

The changes of each earlier `schema_version` are in
[SCHEMA_CHANGELOG.md](SCHEMA_CHANGELOG.md).

### Step record

One per iteration, saved by `utils.run_files.save_uq_query` as one `step`
line of the query's detail file `uq/belief_model/{model}_{source}/queries/{query_id}.jsonl`
(its `certainty` in the summary line's `step_scores`, `queries.jsonl`); flat
scalars first, nested detail last:

```
iteration, agent_iteration, final_update,
num_subqueries, num_docs, num_new_docs,
new_item_precision,
num_new_relevant, num_repeated_relevant, num_irrelevant,
recall_so_far, num_relevant_seen, num_relevant,
certainty, called,
docs[], beliefs[], updates[], changed[], observations[], issues[], notes[],
agent_turn, reply, errors[]
```

- `iteration` counts the observed search iterations from 1, the same for
  every agent; `agent_iteration` is the agent's own counter, whose base and
  meaning differ per agent.
- `final_update`: true on the final update's record, the last step record
  of a short-answer query (a report has none):
  the update on the answer turn's reasoning without the final answer
  (the uq stage passes the reasoning, `uncertainty_quantification.shared.agent_turn.answer_reasoning`,
  none for an agent without turns, and the answer apart:
  `finish_answer`; `finish` splits a joined answer turn with
  `split_answer_turn`), labelled "t<last step + 1>" with
  the turns still waiting; `agent_iteration` null, no documents, the
  retrieval gain null, `agent_turn` the reasoning. No call when there is no
  turn to read. A reply that did not parse leaves b_T = b_{T-1}.
- `num_subqueries`: the iteration's search queries, as the trajectory saves
  them (`cpm_report` saves one per search, its keywords joined).
- A value that could not be computed is null, never 0; the reason is in
  `errors` (or a component is not configured: no beliefs, no qrels).
- `docs`: per document of the step, `{doc_id, new, label}`. `new` when its
  id was not shown in an earlier step (`num_new_docs` counts them); `label`
  the belief's label of it ("d<n>", given when the document is first shown
  to the belief update; null for a document without text).
- `called`: whether the step made a belief update call.
- `beliefs`: per belief in `beliefs` order, its belief after the step,
  `{id, status, most_probable, selected, candidates, proposals}`.
  - `candidates`: as shown to the next update, most probable first, each
    `{name, status, basis, added_step, support, claim, claim_step}`
    (`status` null for a candidate that is not the most probable).
    `support` holds the passage observations on it,
    `{label, doc_id, title, step, spans, against}`; `claim` is the agent's
    latest claim on it, never shown to the update.
  - `proposals`: the names the agent proposed that no passage supports, each
    `{name, claim, step, added_step}` (`step` its latest claim's).
  - `status` is the belief's WEP on the scale `core.types.BELIEF_STATUSES`
    (an aggregate's: its highest candidate's), `most_probable` its most
    probable candidate (null for an aspect or aggregate), and `selected` its selected candidate(s) (`BeliefState.belief_lists`); an
    aspect's facts carry its WEP as their `status`.
- `updates`: the reply's belief items,
  `{id, reason, passages, written, previous, most_probable, status}`:
  `passages` the call's passage observations attached on the belief
  (`{candidate, stance, passage}`), `written` the item's
  `{most_probable, wep}` as the reply wrote them, `previous` the belief's
  status before; `status` null when the item was not taken.
- `changed`: the ids of the beliefs whose candidates, proposals, most
  probable candidate or WEP changed.
- `observations`: the observations that entered the belief in the call
  (claims `{id, label, step, candidate, claim, spans}`, passage observations
  `{id, label, step, doc_id, candidate, stance, spans}`, verified spans
  only), null when the
  call was not made or failed. Together over the steps they are every
  belief's references (the final record gathers them).
- `issues`: one `{id, code, detail, [label]}` per thing the reply got wrong
  (`core.issues.ISSUES`: each code's effect, an observation or update
  dropped, a status corrected or a flaw flagged, and its training role).
  `notes`: the same records for what is no error (codes of effect `note`:
  a name written again after it was dropped, an aspect fact's span off the
  fact).
- `agent_turn`: the agent's reasoning of the iteration
  (`uncertainty_quantification.shared.agent_turn.agent_turn_text`; the queries are in the trajectory),
  read by the step's call or by the next one. `reply`: the raw reply of the
  call.
- `certainty`: the certainty score s_t of the belief after the step
  (`core.certainty.certainty`: over the beliefs their status's probability,
  `core.types.STATUS_PROBABILITY`; their mean, aggregates left out); null
  without beliefs.

### Final record

One `final` record, after the final update's step record (a report: after
the last search step's); `beliefs`, `references`, `agent_turn` and `reply`
are saved in the detail file's `final` line, the rest in the summary line:

```
iteration, certainty, certainty_label, certainty_formula, called,
final_score, beliefs, references, agent_turn, reply, errors
```

- Short-answer query: the final scorer (`update.final_score`) reads b_T
  and the final answer only (`clean_response`: no citations, no confidence
  line, no reasoning). `certainty` is s_T, the probability of the WEP the
  scorer gives the final answer (`certainty_label`), null when the call
  failed; `final_score` holds its `{status, reason}`. `certainty_formula`
  is the certainty of b_T (`core.certainty.certainty`), a baseline.
- Report (no final scorer): no call, no final update; s_T is the
  certainty of b_T, the last search step's belief (`certainty` =
  `certainty_formula`; `certainty_label` and `final_score` null, `called`
  false).
- `beliefs`: b_T, as on the final update's record (a report: the last
  step's). `agent_turn`: the final
  answer. `reply`: the raw reply of the scorer.
- `references`: per belief every source assigned to it over the sample
  and the candidates and proposals it dropped (`BeliefState.reference_lists`:
  `{id, references: [{label, step, [doc_id, title | candidate, claim],
  spans}], removed: [{name, status, basis, added_step, removed_step,
  reason}]}`: an aspect's fact a passage spoke against, a proposal the
  agent dropped or one dropped for room; saved, never shown).
- The final record is null without an answer turn, and when the final
  update's call raised before any reply (the uq stage reruns the
  query).
- Training (`training_component.belief_model`) is not adapted to this split yet: its
  chain tags both final calls as the score call, and its SFT samples read
  the final update's step line as one more update sample.
