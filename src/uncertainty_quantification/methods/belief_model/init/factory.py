"""Belief init factory of the belief model: the belief source of each query.

The belief model makes its belief list once per sample
(``BeliefModel.reset`` calls ``BeliefSource.get``).  This module decides
which source that is, from the dataset and the run's ``belief_source``;
the caller (the uq stage of dra_inference) only passes these settings.

Per query:

1. The kind of its beliefs, gold or silver
   (``layout.effective_belief_source``): the requested kind on a dataset
   with a choice (trqa_test, musique and the training datasets), else
   gold; silver on a dataset without gold beliefs (bamboogle).  A query
   without gold beliefs gets silver ones.
2. Its beliefs of that kind: read from the bank when there, else made,
   added to the bank and used (``BankedBeliefSource``):

   - the extractor's beliefs (``LLMBeliefSource``): gold where they are
     the question's own (BrowseComp-Plus, NeuCLIR, RAGTIME), silver
     elsewhere (``layout.extraction_kind``); bank
     ``layout.belief_bank_path``;
   - the gold beliefs written by the belief model with the init prompt
     from a query's facts (``fact_gold.py``): those of trqa_test and the
     TRQA training datasets from their members (``trqa_gold.py``), those
     of infoseek_hard, frames, webshaper and musique from their annotated
     facts (``dataset_gold_beliefs``);
     bank ``layout.belief_bank_path(..., "gold")``; a query without them
     gets silver ones.

   A bank holds one belief model's beliefs (its folder,
   ``layout.belief_bank_model_dir``); each line names it (``model``).

Functions:

- ``check_max_beliefs``: the cap is for silver beliefs only.
- ``check_belief_inputs``: before any model is loaded (no LLM call).
- ``build_belief_source``: the source of a split, built once and shared
  by the uq stage's workers.
- ``dataset_gold_beliefs``: the gold belief producer of an annotation
  dataset.
- ``bank_beliefs``: makes the missing beliefs of a set of queries
  outside a uq run (belief training's stage samples_prepare); the uq stage makes
  each query's beliefs in its own turn (``BeliefModel.reset``).
- ``belief_llm``: the client of a belief model LLM.
"""

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

from data_component.layout import (
    ANNOTATION_GOLD, BUILT_DATASETS, DATASET_SPECS, GOLD_BELIEFS, SILVER_BELIEFS, WIKI18_DATASETS, belief_bank_path,
    effective_belief_source, extraction_kind,
)
from utils.progress import step_iter

from ..core.types import MULTI_MEMBER
from .sources import BankedBeliefSource, BeliefSource, FallbackBeliefSource, LLMBeliefSource

logger = logging.getLogger(__name__)

def belief_llm(model: str):
    """LLM client of a belief model call, native reasoning off, on the uq
    model *model*'s backend (``shared.uq_llm.uq_generator``): a ``vllm/``
    model on the uq stage's local server, any other through the API,
    routed to the hosts of its precision (``shared.uq_llm.precision_pin``)."""
    from uncertainty_quantification.shared.uq_llm import precision_pin, uq_generator
    return uq_generator(model, provider=precision_pin(model))


def bank_model_id(model: str) -> str:
    """The name of *model* (a full uq model id) in the bank key.  A base uq
    model is named by its ``--uq-model`` name (``utils.models.
    UQ_MODEL_ROUTES``, e.g. ``qwen3.8_27b``) on both routes, so its runs
    on ``vllm`` and ``api`` read the same banked beliefs.  A trained belief
    model is named with the checkpoint its server loads (``{model}@{path}``:
    the ``root`` of vLLM's ``/models`` for a server the uq stage starts,
    ``reasoner_component.vllm_server.process.served_weights``), so it is
    known without the server (stages filter and rl read the teacher's bank).
    Any other model keeps its id."""
    from utils.models import TRAINED_BELIEF_RUNS, UQ_MODEL_ROUTES
    for name, routes in UQ_MODEL_ROUTES.items():
        if name not in TRAINED_BELIEF_RUNS and model in routes.values():
            return name
    if not model.startswith("vllm/"):
        return model
    from reasoner_component.vllm_server.process import served_weights
    return f"{model}@{served_weights(model.removeprefix('vllm/'))}"


def check_max_beliefs(dataset: str, max_beliefs: Optional[int]) -> None:
    """*max_beliefs* (after the dataset's default) caps silver beliefs
    only: the members of the TRQA datasets, the hops of infoseek_hard,
    frames, musique and bamboogle.  Stops when it is set on a dataset whose extracted beliefs are
    gold (BrowseComp-Plus, NeuCLIR, RAGTIME: the question's own, never
    capped)."""
    if max_beliefs is not None and extraction_kind(dataset) != SILVER_BELIEFS:
        raise SystemExit(f"max_beliefs {max_beliefs}: the cap is for silver beliefs only; the beliefs of "
                         f"{dataset} are gold, never capped. Set max_beliefs to null")


def check_belief_inputs(dataset: str, belief_source: str, belief_model: Optional[str],
                        max_beliefs: Optional[int] = None, split: Optional[str] = None,
                        data_root: Optional[Path | str] = None) -> None:
    """Check the belief settings of a run of *split* of *dataset* before
    any model is loaded, and say where its beliefs come from.  Stops when
    there is no *belief_model* (it makes the beliefs), when *max_beliefs*
    is set on a dataset without silver beliefs (``check_max_beliefs``) or
    when the files the gold beliefs are made from are missing (under
    *data_root*, the run's ``--data-path``; None: ``layout.dataset_root``)."""
    if not belief_model:
        raise SystemExit("The belief model method needs an LLM: pass --uq-model")
    check_max_beliefs(dataset, max_beliefs)
    spec = DATASET_SPECS[dataset]
    source = effective_belief_source(belief_source, dataset)
    if spec.gold_beliefs is None and belief_source != source:
        print(f"[INFO] belief_source {belief_source} has no effect on {dataset}: it has no gold beliefs, "
              f"its queries use silver ones")
    elif not spec.belief_choice and belief_source != source:
        print(f"[INFO] belief_source {belief_source} has no effect on {dataset}: its queries use their gold "
              f"beliefs" + (", silver for a query without them" if spec.gold_beliefs == ANNOTATION_GOLD else ""))
    if source != GOLD_BELIEFS or spec.gold_beliefs != ANNOTATION_GOLD:
        print(f"[INFO] beliefs: {extraction_kind(dataset)}, extracted from each query by {belief_model}")
    else:
        from .fact_gold import gold_inputs

        path, annotations = gold_inputs(dataset, split, data_root)
        if dataset in BUILT_DATASETS:
            build = (f"build the dataset with experiments/training/create_training_data.py --stage data_prepare, "
                     f"then --stage data_relevance, --dataset {dataset}")
        elif dataset in WIKI18_DATASETS:
            build = (f"download it with src/data_component/download/download_datasets.py {dataset}, then build "
                     f"its queries, qrels and annotations with src/data_component/flashrag/build_musique.py")
        else:
            build = "build it with src/data_component/trqa_test/build_trqa_test.py"
        missing = [p for p in (path, annotations) if not p.exists()]
        if missing:
            raise SystemExit(f"belief_source gold: {missing[0]} not found; {build}"
                             + (", or run with --belief-source silver" if spec.belief_choice else ""))
        print(f"[INFO] beliefs: gold, made from the rows of {path} with {annotations} "
              f"(texts by {belief_model}), silver for a query without them")


def build_belief_source(
    dataset: str,
    split: str,
    *,
    belief_model: str,
    max_beliefs: Optional[int],
    belief_source: str = GOLD_BELIEFS,
    fallback: bool = True,
    data_root: Optional[Path | str] = None,
) -> BeliefSource:
    """The belief source of the queries of *split* of *dataset* (see the
    module docstring).

    *belief_model* extracts the beliefs from the question and writes
    the gold belief texts; *max_beliefs* caps the extraction (None:
    uncapped).  *fallback* false: a query without gold beliefs gets none
    (stage teacher, ``training_component.belief_model.teacher.run``).  *data_root*:
    the folder of the files the gold beliefs are made from (the run's
    ``--data-path``; None: ``layout.dataset_root``)."""
    if not belief_model:
        raise ValueError("the belief source needs a belief model")
    spec = DATASET_SPECS[dataset]
    kind = extraction_kind(dataset)
    llm = belief_llm(belief_model)
    model_id = bank_model_id(belief_model)
    bank = belief_bank_path(dataset, split, model_id, kind)
    source: BeliefSource = BankedBeliefSource(
        LLMBeliefSource(llm_client=llm, max_beliefs=max_beliefs, model_name=model_id,
                        query_shape=spec.query_shape, kind=kind),
        bank)
    cap = "uncapped" if max_beliefs is None else f"at most {max_beliefs}"
    print(f"Belief model: {kind} beliefs ({cap}) from the bank {bank}, missing ones from {model_id}")
    if effective_belief_source(belief_source, dataset) != GOLD_BELIEFS or spec.gold_beliefs != ANNOTATION_GOLD:
        return source

    gold_bank = belief_bank_path(dataset, split, model_id, GOLD_BELIEFS)
    producer = dataset_gold_beliefs(dataset, model_id, llm, split, data_root)
    gold: BeliefSource = BankedBeliefSource(producer, gold_bank)
    made_from = f"the rows of {producer.path} with {producer.annotations}"
    print(f"Belief model: gold beliefs from the bank {gold_bank}, missing ones made from {made_from} "
          f"(texts by {model_id})")
    if not fallback:
        return gold
    print(f"Belief model: a query without gold beliefs gets the {kind} ones above")
    return FallbackBeliefSource(gold, source)


def dataset_gold_beliefs(dataset: str, model: str, llm_client: Any = None, split: Optional[str] = None,
                         data_root: Optional[Path | str] = None):
    """The gold belief producer of *dataset*, an annotation dataset (texts
    by belief model *model*, its bank id; *split*: trqa_test's subset, musique's split;
    *data_root*: the folder of its queries and annotations, None:
    ``layout.dataset_root``): from its
    members (trqa_test and the TRQA training datasets, multi-member,
    ``trqa_gold.MemberGoldBeliefs``), else from its facts
    (``fact_gold.FactGoldBeliefs``)."""
    from .fact_gold import FactGoldBeliefs
    from .trqa_gold import MemberGoldBeliefs

    if DATASET_SPECS[dataset].query_shape == MULTI_MEMBER:
        return MemberGoldBeliefs(dataset, model=model, llm_client=llm_client, split=split, data_root=data_root)
    return FactGoldBeliefs(dataset, model=model, llm_client=llm_client, data_root=data_root, split=split)


def gold_producer(dataset: str, belief_source: str) -> Optional[str]:
    """What makes the gold beliefs of a run of *dataset* with
    *belief_source*, recorded in the run's belief settings (the belief
    stage): ``fact_gold/<GOLD_CHECK_VERSION>`` for an annotation dataset's
    gold, so beliefs made by another producer or version are made again;
    None when the run uses no gold beliefs written from facts."""
    if (effective_belief_source(belief_source, dataset) != GOLD_BELIEFS
            or DATASET_SPECS[dataset].gold_beliefs != ANNOTATION_GOLD):
        return None
    from .fact_gold import GOLD_CHECK_VERSION

    return f"fact_gold/{GOLD_CHECK_VERSION}"


def bank_beliefs(source: BeliefSource, queries: Dict[str, str], workers: int) -> Dict[str, Any]:
    """Get the beliefs of every query of *queries* (``{qid: text}``) from
    *source*: read from its bank, or made and added to it (a failed one is
    not added, so the next call asks again).  For beliefs needed outside a
    uq run (belief training's stage samples_prepare); the uq stage makes each
    query's beliefs in its own turn.  Prints and returns the counts: per
    kind, per origin (``bank_hit``, ``bank_added``) and the queries
    ``failed`` (no beliefs).  *workers*: queries made at once."""
    source.prepare()

    def one(item):
        qid, query = item
        try:
            return qid, source.get(qid, query)
        except Exception as e:  # noqa: BLE001 - not banked: the next call tries again
            logger.warning("Belief init of %s failed", qid, exc_info=True)
            return qid, ([], {"errors": [f"belief_source: {e}"]})   # sources.INIT_CALL_ERRORS

    counts: Counter = Counter()
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        made = step_iter(pool.map(one, queries.items()), total=len(queries), desc="[Beliefs]", unit="query",
                         report_every=0.1)
        for qid, (beliefs, info) in made:
            if not beliefs:
                failed.append(qid)
                logger.warning("No beliefs for %s: %s", qid, info.get("errors"))
                continue
            counts[info.get("belief_source") or "unknown"] += 1
            origin = info.get("bank")
            counts[f"bank_{origin}"] += 1
            counts["gold_missing"] += "gold_missing" in info
    result = {**counts, "failed": failed}
    print(f"[INFO] beliefs of {len(queries)} queries: {counts['gold']} gold, {counts['silver']} silver "
          f"({counts['gold_missing']} without gold), {len(failed)} without beliefs; "
          f"{counts['bank_hit']} from the bank, {counts['bank_added']} made and added")
    return result
