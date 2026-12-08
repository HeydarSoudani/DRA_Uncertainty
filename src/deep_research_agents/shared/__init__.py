"""What every agent uses.

    config       InferenceConfig: the inference settings an agent passes to its LLM calls
    endpoint     AgentEndpoint: where a two-backend agent's chat requests go (vLLM or
                 OpenRouter) and what each host adds; AgentLLM: one agent's calls on it
                 (usage, the token logprobs of a vLLM call, the OpenRouter hosts)
    endpoint_generator  EndpointGenerator: the complete() interface on an agent's
                 endpoint, for the agents written against a generator
    formatting   text the agents show and print: verbose loop lines, documents for the
                 prompt, numbered citations, the evidence summary of a reasoning path
    parsing      the agents' LLM output: XML tags, function-call actions, tool calls
    prefix       PrefixTurn, PrefixCall: a run prefix an agent continues from
                 (``BasicAgent.run_from_prefix``; the uq stage's sampling methods only)

Nothing here knows an agent: the agents import from here, never the reverse.
"""
