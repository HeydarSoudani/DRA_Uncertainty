"""Statistics of the generated runs (stage generate), which set the
settings a training pipeline leaves open (belief model training:
``samples_prepare.rl_max_chain_steps``, ``rl.group_size``, the data size):

* episodes (finished, judged) and the agent's accuracy;
* the search iterations with a document per episode (belief model training:
  an upper bound on a chain's update calls): mean, median, 90th percentile, max.

Printed and written to ``{TRAINING_OUTPUT_ROOT}/stats/{dataset}_{split}_{retriever}_{agent}_{backend}.json``
(the run's retriever and agent backend, as the run directories).
"""

import json
from typing import Any, Dict, List

import numpy as np

from .config import STATS_DIR, TrainingDataConfig
from .runs import find_run, load_run_episodes, query_rows


def _quantiles(values: List[int]) -> Dict[str, Any]:
    if not values:
        return {}
    a = np.array(values)
    return {"mean": round(float(a.mean()), 1), "p50": float(np.percentile(a, 50)),
            "p90": float(np.percentile(a, 90)), "max": int(a.max())}


def run_stats(cfg: TrainingDataConfig, datasets: List[str], split: str, agent_models: List[str]) -> None:
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    runs = cfg.runs
    output = runs.inference_output
    for dataset in datasets:
        rows = query_rows(dataset)
        for agent_model in agent_models:
            run_dir = find_run(output, dataset, split, runs.retriever, agent_model, runs.agent_backend)
            if run_dir is None:
                print(f"[stage generate] {dataset}/{split}/{agent_model}: no run")
                continue
            dropped: Dict[str, int] = {}
            episodes = load_run_episodes(run_dir, dataset, split, agent_model, rows, dropped)
            stats = {
                "run_dir": str(run_dir),
                "episodes": len(episodes),
                "left_out": dropped,
                "accuracy": round(sum(e.y for e in episodes) / len(episodes), 4) if episodes else None,
                "doc_steps": _quantiles([e.doc_steps for e in episodes]),
            }
            out = STATS_DIR / f"{dataset}_{split}_{runs.retriever}_{agent_model}_{runs.agent_backend}.json"
            out.write_text(json.dumps(stats, indent=2) + "\n")
            print(f"[stage generate] {dataset}/{split}/{agent_model}: {json.dumps({k: v for k, v in stats.items() if k != 'run_dir'})}")
