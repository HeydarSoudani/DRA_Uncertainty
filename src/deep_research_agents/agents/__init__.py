"""Deep research agents package."""

from .base import BasicAgent, ChatToolAgent, TagReasoningAgent
from .cpm_report import CPMReport
from .cpm_explore import CPMExplore
from .research import ReSearch_Agent
from .searchr1 import SearchR1_Agent
from .stepsearch import StepSearch_Agent
from .react import ReActAgent
from .selfask import SelfAsk_Agent
from .searcho1 import SearchO1_Agent
from .webweaver import WebWeaver_Agent
from .drtulu import DrTulu_Agent
from .glm import GLM_Agent
from .oss import OSS_Agent
from .tongyi import TongyiDR_Agent
from .belief_dra import BeliefDRA_Agent
# Registry constants
REASONING_AGENTS = frozenset({
    "react",
    "selfask",
    "searcho1",
    "research",
    "searchr1",
    "stepsearch",
    "webweaver",
    "drtulu",
    "glm",
    "oss",
    "tongyi",
    "cpm_explore",
    "cpm_report",
    "belief_dra",
})
ALL_AGENTS         = sorted(REASONING_AGENTS)

AGENT_MAP = {
    "react": ReActAgent,
    "selfask": SelfAsk_Agent,
    "searcho1": SearchO1_Agent,
    "research": ReSearch_Agent,
    "searchr1": SearchR1_Agent,
    "stepsearch": StepSearch_Agent,
    "webweaver": WebWeaver_Agent,
    "drtulu": DrTulu_Agent,
    "glm": GLM_Agent,
    "oss": OSS_Agent,
    "tongyi": TongyiDR_Agent,
    "cpm_explore": CPMExplore,
    "cpm_report": CPMReport,
    "belief_dra": BeliefDRA_Agent,
}

__all__ = [
    "BasicAgent",
    "TagReasoningAgent",
    "ChatToolAgent",
    "CPMReport",
    "ReSearch_Agent",
    "SearchR1_Agent",
    "StepSearch_Agent",
    "ReActAgent",
    "SelfAsk_Agent",
    "SearchO1_Agent",
    "WebWeaver_Agent",
    "DrTulu_Agent",
    "GLM_Agent",
    "OSS_Agent",
    "TongyiDR_Agent",
    "BeliefDRA_Agent",
    "REASONING_AGENTS",
    "CPMExplore",
    "ALL_AGENTS",
    "AGENT_MAP",
]
