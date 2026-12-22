"""What the command lines of the training scripts share
(``experiments/training/create_training_data.py``, ``train_belief_model.py``):
the argument types and the check of a stage's flags.
"""

import argparse
from typing import Any, Dict, List, Set, Tuple

from utils.models import AGENT_MODEL_TO_LLM


def non_negative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


def splits_arg(value: str) -> List[str]:
    """The splits of a ``--subset`` value (comma-separated, in order,
    without repeats), as dra_inference reads ``--uq-method``."""
    splits = list(dict.fromkeys(s.strip() for s in value.split(",") if s.strip()))
    if not splits:
        raise argparse.ArgumentTypeError(f"no split in {value!r}")
    return splits


def agents_arg(value: str) -> List[str]:
    """The agents of an ``--agent-model`` value (comma-separated, in
    order, without repeats); empty: every agent of runs.agent_models."""
    agents = list(dict.fromkeys(a.strip() for a in value.split(",") if a.strip()))
    unknown = [a for a in agents if a not in AGENT_MODEL_TO_LLM]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown agents {unknown} (known: {sorted(AGENT_MODEL_TO_LLM)})")
    return agents


def flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def percent_arg(value: str) -> float:
    """A percent between 0 and 100, both left out (``--val-percent``)."""
    p = float(value)
    if not 0 < p < 100:
        raise argparse.ArgumentTypeError(f"must be between 0 and 100, got {value}")
    return p


def given_flags(args: argparse.Namespace, parser: argparse.ArgumentParser, stage: str,
                stage_flags: Dict[str, Set[str]], required: Dict[str, Set[str]]) -> Set[str]:
    """The flags given on the command line; stops when *stage* does not
    take one of them (*stage_flags*) or misses one it needs (*required*).
    A flag that overwrites a YAML key defaults to None (the YAML's value); a
    flag with a default of its own counts as given when set to another
    value."""
    given = {k for k in set().union(*stage_flags.values())
             if getattr(args, k) is not None and getattr(args, k) != parser.get_default(k)}
    extra = given - stage_flags[stage]
    if extra:
        raise SystemExit(f"--stage {stage} takes no {', '.join(flag(k) for k in sorted(extra))}")
    missing = required.get(stage, set()) - given
    if missing:
        raise SystemExit(f"--stage {stage} needs {', '.join(flag(k) for k in sorted(missing))}")
    return given


def config_overrides(args: argparse.Namespace, given: Set[str], config_keys: Dict[str, Any]) -> Dict[str, Any]:
    """``{"section.key": value}`` of the *given* flags that overwrite a key
    of the YAML (*config_keys*: flag -> its key, or a tuple of keys)."""
    overrides: Dict[str, Any] = {}
    for k in given & set(config_keys):
        keys: Tuple[str, ...] = config_keys[k] if isinstance(config_keys[k], tuple) else (config_keys[k],)
        overrides.update({key: getattr(args, k) for key in keys})
    return overrides
