"""The run's ``run_config.json``, as the stages read it.

``run_config.json`` holds every setting that changes what the agent does
(written by the generate stage, ``pipeline.run_config.build_run_config``),
the uq stage's settings per uncertainty quantification run
(``uq_methods``) and the evaluation's judge model; the per-query files
carry no run settings.
"""

import json as _json
from pathlib import Path
from typing import Any, Dict, Optional, Union

RUN_CONFIG_FILE = "run_config.json"
#: The uq stage's section: ``{run: settings}``, one entry per uq run
#: (``{method}/{model}`` or ``{method}``, the folder ``uq/{run}/``); each
#: entry names its ``method`` and, for a method calling an LLM, its ``uq_model``.
UQ_CONFIG_SECTION = "uq_methods"


#: The agent's key in the ``agent`` section (and in a resampling uq run's
#: ``agent`` entry); runs before 2026-12-05 wrote it as ``policy_model``.
AGENT_MODEL_KEY, _OLD_AGENT_MODEL_KEY = "model", "policy_model"


def read_run_config(run_dir: Union[str, Path]) -> Dict[str, Any]:
    """The run's ``run_config.json`` (``{}`` when missing), an older run's
    ``policy_model`` read as ``model`` (the next write saves the new key)."""
    path = Path(run_dir) / RUN_CONFIG_FILE
    if not path.exists():
        return {}
    config = _json.loads(path.read_text())
    _rename_agent_key(config.get("agent"))
    for entry in (config.get(UQ_CONFIG_SECTION) or {}).values():
        _rename_agent_key((entry or {}).get("agent"))
    return config


def _rename_agent_key(section: Optional[Dict[str, Any]]) -> None:
    """Rename the old agent key of *section* in place, keeping its position."""
    if not isinstance(section, dict) or _OLD_AGENT_MODEL_KEY not in section or AGENT_MODEL_KEY in section:
        return
    items = [(AGENT_MODEL_KEY if k == _OLD_AGENT_MODEL_KEY else k, v) for k, v in section.items()]
    section.clear()
    section.update(items)


def uq_config_of(config: Dict[str, Any], run: str) -> Optional[Dict[str, Any]]:
    """The saved settings of the uq run *run* in a ``run_config.json``
    *config* (None when it has none)."""
    return (config.get(UQ_CONFIG_SECTION) or {}).get(run)
