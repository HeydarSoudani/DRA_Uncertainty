"""The teacher's runs: where they are and what the training reads from them.

A teacher run is a dra_inference run of the teacher agent
(``shared.dra_teacher``) beside the belief model on one split of one training
dataset, named as dra_inference names it
(``pipeline.run_config.build_run_name_for_pipeline``:
``{agent}_{backend}_{model}_belief-{belief label}``, or ``..._nobelief``).
Per finished query the training reads its conversation as sent
(``chat/{qid}.json``: ``messages`` and how it ``ended``) and the correctness
of its answer (``eval/generation/accuracy.jsonl``).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from data_component.layout import DATASET_SPECS, build_dataset_dir_name, dataset_root
from data_component.training_runs.runs import read_accuracy

from .config import TrainingConfig

CHAT_DIR = "chat"


def teacher_run_dir(cfg: TrainingConfig, dataset: str, split: str) -> Path:
    """The run directory of the teacher on *split* of *dataset* (it may not exist yet)."""
    from pipeline.run_config import build_run_name_for_pipeline
    from utils.models import AGENT_MODEL_TO_LLM

    teacher = cfg.shared.dra_teacher
    run = build_run_name_for_pipeline(agent_model=teacher, llm_model=AGENT_MODEL_TO_LLM[teacher],
                                      agent_backend=cfg.shared.teacher_backend, agent_belief=cfg.agent_belief)
    dataset_dir = build_dataset_dir_name(dataset, split, DATASET_SPECS[dataset].query_key, cfg.runs.retriever)
    return cfg.inference_output / dataset_dir / run


@dataclass
class TeacherQuery:
    """One finished query of a teacher run."""
    dataset: str
    split: str
    qid: str
    #: The conversation as sent (system, question, then the turns); None: no chat file.
    messages: Optional[List[Dict[str, Any]]]
    #: ``answer`` or the reason of a forced answer; None: no chat file.
    ended: Optional[str]
    #: Correctness of the final answer; None: not judged (or the judge failed).
    y: Optional[bool]


def read_chat(run_dir: Path, qid: str) -> Optional[Dict[str, Any]]:
    path = Path(run_dir) / CHAT_DIR / f"{qid}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_teacher_queries(cfg: TrainingConfig, dataset: str, split: str) -> Optional[List[TeacherQuery]]:
    """The finished queries of the teacher's run on *split* of *dataset*,
    in query id order; None when there is no run."""
    from data_component.dataset_loaders import load_queries
    from utils.run_files import scan_queries

    run_dir = teacher_run_dir(cfg, dataset, split)
    if not (run_dir / "run_config.json").exists():
        return None
    questions = load_queries(dataset_root(dataset), split, DATASET_SPECS[dataset].query_key, dataset=dataset)
    accuracy = read_accuracy(run_dir)
    out = []
    for qid in sorted(set(scan_queries(run_dir)[0]) & set(questions)):
        chat = read_chat(run_dir, qid) or {}
        out.append(TeacherQuery(dataset=dataset, split=split, qid=qid, messages=chat.get("messages"),
                                ended=chat.get("ended"), y=accuracy.get(qid)))
    return out


def load_questions(dataset: str, split: str) -> List[Dict[str, Any]]:
    """Every query of *split* of *dataset* with a gold answer:
    ``{dataset, split, qid, question, answer, aliases}`` (the RL questions)."""
    from data_component.dataset_loaders import load_answer_aliases, load_split

    spec = DATASET_SPECS[dataset]
    queries, _qrels, answers = load_split(dataset_root(dataset), split, query_key=spec.query_key, dataset=dataset)
    try:
        aliases = load_answer_aliases(dataset_root(dataset), split, dataset=dataset) or {}
    except Exception:  # noqa: BLE001 (a dataset without aliases)
        aliases = {}
    return [{"dataset": dataset, "split": split, "qid": qid, "question": queries[qid], "answer": answers[qid],
             "aliases": list(aliases.get(qid) or [])}
            for qid in sorted(queries) if answers.get(qid)]
