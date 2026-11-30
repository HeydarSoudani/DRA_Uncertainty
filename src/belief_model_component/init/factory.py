"""Belief init factory of the belief model: the belief source of each query.

The belief model makes its belief list once per sample
(``BeliefModel.reset`` calls ``BeliefSource.get``).  This module decides
which source that is, from the dataset and the run's ``belief_source``;
the caller (the belief stage of dra_inference) only passes these settings.

Per query:

1. The kind of its beliefs, gold or silver
   (``layout.effective_belief_source``): the requested kind on a dataset
   with a choice (trqa_test and the training datasets), else gold.  A query without
   gold beliefs gets silver ones.
2. Its beliefs of that kind: read from the bank when there, else made,
   added to the bank and used (``BankedBeliefSource``):

   - the extractor's beliefs (``LLMBeliefSource``): gold where they are
     the question's own (BrowseComp-Plus, NeuCLIR, RAGTIME), silver
     elsewhere (``layout.extraction_kind``); bank
     ``layout.belief_bank_path``;
   - the gold beliefs written by the belief model with the init prompt
     from a query's facts (``fact_gold.py``): those of trqa_test and the
     TRQA training datasets from their members (``trqa_gold.py``), those
     of infoseek_hard, frames and webshaper from their annotated facts
     (``dataset_gold_beliefs``);
     bank ``layout.belief_bank_path(..., "gold")``; a query without them
     gets silver ones.

Functions:

- ``check_max_beliefs``: the cap is for silver beliefs only.
- ``check_belief_inputs``: before any model is loaded (no LLM call).
- ``build_belief_source``: the source of a split, built once and shared
  by the belief stage's workers.
- ``dataset_gold_beliefs``: the gold belief producer of an annotation
  dataset.
- ``prepare_beliefs``: makes the missing beliefs of the run's queries
  before the workers start, so they read them from the bank.
- ``belief_llm``: the client of a belief model LLM.
"""

import json
import logging
import os
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

from indexing_corpus_dataset.shared.layout import (
    ANNOTATION_GOLD, BUILT_DATASETS, DATASET_SPECS, GOLD_BELIEFS, SILVER_BELIEFS, belief_bank_path,
    effective_belief_source, extraction_kind,
)
from reasoner_component import create_generator, disable_native_thinking
from utils.progress import step_iter

from ..core.types import MULTI_MEMBER
from .sources import BankedBeliefSource, BeliefSource, FallbackBeliefSource, LLMBeliefSource

logger = logging.getLogger(__name__)

# Queries whose beliefs ``prepare_beliefs`` makes at once (LLM calls).
PREPARE_WORKERS = 16


def belief_llm(model: str):
    """LLM client of a belief model call, native reasoning off.  A ``vllm/``
    model is served locally at ``$BELIEF_VLLM_API_BASE`` (set by the belief
    stage to the server it starts, ``reasoner_component.vllm_server.serve``);
    any other model goes through the API, routed to the hosts of its
    provider pin (:func:`belief_provider_pin`)."""
    if model.startswith("vllm/"):
        return disable_native_thinking(create_generator(model, api_base=belief_vllm_api_base(model)))
    generator = create_generator(model, backend="api")
    if pin := belief_provider_pin(model):
        generator.set_extra_body(provider=pin)
    return disable_native_thinking(generator)


def belief_provider_pin(model: str):
    """The OpenRouter ``provider`` routing of the belief model LLM *model*
    (``utils.models.BELIEF_OPENROUTER_PROVIDER``), None when it has none."""
    from utils.models import BELIEF_OPENROUTER_PROVIDER

    pin = BELIEF_OPENROUTER_PROVIDER.get(model)
    return dict(pin) if pin else None


def belief_vllm_api_base(model: str) -> str:
    """The endpoint of the ``vllm/`` belief model *model*:
    ``$BELIEF_VLLM_API_BASE``, else its registered server
    (``reasoner_component.vllm_server.SERVERS``)."""
    from reasoner_component.vllm_server import require_spec

    return (os.getenv("BELIEF_VLLM_API_BASE") or require_spec(model).api_base).rstrip("/")


def bank_model_id(model: str) -> str:
    """The name of *model* in the bank key.  A ``vllm/`` model is named
    with the checkpoint its server loaded (``{model}@{path}``, the ``root``
    of vLLM's ``/models``): every checkpoint of a trained belief model is
    served under the same name, and must not read another's beliefs."""
    if not model.startswith("vllm/"):
        return model
    base = belief_vllm_api_base(model)
    bare = model.removeprefix("vllm/")
    try:
        with urllib.request.urlopen(f"{base}/models", timeout=30) as reply:
            served = json.load(reply).get("data") or []
    except Exception as e:  # noqa: BLE001 - the key needs the checkpoint
        raise RuntimeError(f"belief bank: cannot read the checkpoint of {model} from {base}/models ({e}); "
                           "start its vLLM server ($BELIEF_VLLM_API_BASE) or use an API belief model") from e
    for entry in served:
        if entry.get("id") == bare:
            return f"{model}@{entry.get('root') or bare}"
    raise RuntimeError(f"belief bank: {bare} is not served at {base} "
                       f"(served: {[e.get('id') for e in served]})")


def check_max_beliefs(dataset: str, max_beliefs: Optional[int]) -> None:
    """*max_beliefs* (after the dataset's default) caps silver beliefs
    only: the members of the TRQA datasets, the hops of infoseek_hard and
    frames.  Stops when it is set on a dataset whose extracted beliefs are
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
        raise SystemExit("The belief stage needs a belief model: pass --belief-model")
    check_max_beliefs(dataset, max_beliefs)
    spec = DATASET_SPECS[dataset]
    source = effective_belief_source(belief_source, dataset)
    if not spec.belief_choice and belief_source != source:
        print(f"[INFO] belief_source {belief_source} has no effect on {dataset}: its queries use their gold "
              f"beliefs" + (", silver for a query without them" if spec.gold_beliefs == ANNOTATION_GOLD else ""))
    if source != GOLD_BELIEFS or spec.gold_beliefs != ANNOTATION_GOLD:
        print(f"[INFO] beliefs: {extraction_kind(dataset)}, extracted from each query by {belief_model}")
    else:
        from .fact_gold import gold_inputs

        path, annotations = gold_inputs(dataset, split, data_root)
        if dataset in BUILT_DATASETS:
            build = (f"build the dataset with experiments/training/train_belief_model.py --stage data_prepare, "
                     f"then --stage data_relevance, --dataset {dataset}")
        else:
            build = "build it with src/indexing_corpus_dataset/trqa_test/build_trqa_test.py"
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
    (stage teacher, ``belief_model_training.teacher.run``).  *data_root*:
    the folder of the files the gold beliefs are made from (the run's
    ``--data-path``; None: ``layout.dataset_root``)."""
    if not belief_model:
        raise ValueError("the belief source needs a belief model")
    spec = DATASET_SPECS[dataset]
    kind = extraction_kind(dataset)
    llm = belief_llm(belief_model)
    model_id = bank_model_id(belief_model)
    bank = belief_bank_path(dataset, split, kind)
    source: BeliefSource = BankedBeliefSource(
        LLMBeliefSource(llm_client=llm, max_beliefs=max_beliefs, model_name=model_id,
                        query_shape=spec.query_shape, kind=kind),
        bank)
    cap = "uncapped" if max_beliefs is None else f"at most {max_beliefs}"
    print(f"Belief model: {kind} beliefs ({cap}) from the bank {bank}, missing ones from {model_id}")
    if effective_belief_source(belief_source, dataset) != GOLD_BELIEFS or spec.gold_beliefs != ANNOTATION_GOLD:
        return source

    gold_bank = belief_bank_path(dataset, split, GOLD_BELIEFS)
    producer = dataset_gold_beliefs(dataset, model_id, llm, split, data_root)
    gold: BeliefSource = BankedBeliefSource(producer, gold_bank)
    made_from = f"the rows of {producer.path} with {producer.annotations}"
    print(f"Belief model: gold beliefs from the bank {gold_bank}, missing ones made from {made_from} "
          f"(texts by {model_id})")
    if not fallback:
        return gold
    print(f"Belief model: a query without gold beliefs gets the {kind} ones above")
    return FallbackBeliefSource(gold, source)


def dataset_gold_beliefs(dataset: str, writer: str, llm_client: Any = None, split: Optional[str] = None,
                         data_root: Optional[Path | str] = None):
    """The gold belief producer of *dataset*, an annotation dataset (texts
    by *writer*; *split*: trqa_test's subset; *data_root*: the folder of
    its queries and annotations, None: ``layout.dataset_root``): from its
    members (trqa_test and the TRQA training datasets, multi-member,
    ``trqa_gold.MemberGoldBeliefs``), else from its facts
    (``fact_gold.FactGoldBeliefs``)."""
    from .fact_gold import FactGoldBeliefs
    from .trqa_gold import MemberGoldBeliefs

    if DATASET_SPECS[dataset].query_shape == MULTI_MEMBER:
        return MemberGoldBeliefs(dataset, writer=writer, llm_client=llm_client, split=split, data_root=data_root)
    return FactGoldBeliefs(dataset, writer=writer, llm_client=llm_client, data_root=data_root)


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


def prepare_beliefs(source: BeliefSource, queries: Dict[str, str], workers: int = PREPARE_WORKERS) -> Dict[str, Any]:
    """Get the beliefs of every query of *queries* (``{qid: text}``) from
    *source*, so the missing ones are made and banked here, before the
    workers start (they then read them from the bank; a query still
    missing is made by its worker).  Prints and returns the counts: per
    kind, per origin (``bank_hit``, ``bank_added``) and the queries
    ``failed`` (no beliefs).
    *workers*: queries made at once (a locally served model takes more)."""
    source.prepare()

    def one(item):
        qid, query = item
        try:
            return qid, source.get(qid, query)
        except Exception as e:  # noqa: BLE001 - its worker tries again
            logger.warning("Belief init of %s failed", qid, exc_info=True)
            return qid, ([], {"errors": [f"belief_source: {e}"]})   # sources.INIT_CALL_ERRORS

    counts: Counter = Counter()
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for qid, (beliefs, info) in step_iter(pool.map(one, queries.items()), total=len(queries), desc="Beliefs", unit="query"):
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
