"""The agents' base classes; not agents themselves (none in ``AGENT_MAP``).

``BasicAgent``         every agent's base: retrieval, step recording, forced
                       answers, the endpoint's extras
``TagReasoningAgent``  the tag loop of Search-R1, ReSearch and StepSearch
``ChatToolAgent``      the tool-calling chat loop of GLM and OSS
"""

from .basic import BasicAgent, RetrievalFailed
from .chat_tool import ChatToolAgent
from .tag_reasoning import TagReasoningAgent, question_with_mark

__all__ = ["BasicAgent", "ChatToolAgent", "RetrievalFailed", "TagReasoningAgent", "question_with_mark"]
