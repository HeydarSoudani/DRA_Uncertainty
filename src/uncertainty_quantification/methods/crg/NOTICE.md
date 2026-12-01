# NOTICE

This package ports parts of **Confidence Reasoning Graphs (CRG)**, the original
software of **Megagon Labs, Inc.**, its source and copyright holder:

- Repository: https://github.com/megagonlabs/crg_ce (commit `7523d2b4dbf04e27f6ee9bf816076a8605a3875a`, 2026-10-13)
- Paper: King, Fatahi Bayat, Bussotti, Pezeshkpour and Hruschka, "Confidence Reasoning
  Graphs: Structured Confidence Estimation for LLM Agents", arXiv 2610.07948.

The original software is distributed under the BSD 3-Clause License (with Attribution /
NOTICE Requirement) of Megagon Labs, Inc. Copied verbatim from it:
`prompts/system_prompt.j2`, `prompts/goal_decomposition.j2`, `prompts/evidence_gathering.j2`,
`prompts/estimation/system_prompt.j2`, `prompts/estimation/assign_confidence_to_goal.j2`
(from `src/crg_ce/prompts/gsn/direct/agentic/`). Ported to Python from it: the graph
actions, tool schemas and graph rendering (`graph.py`, `tools.py`), the trajectory rendering
and condensing (`trajectory.py`), the graph construction (`construct.py`), the leaf
confidences and product aggregation (`populate.py`) and the reading of a leaf reply
(`parse.py`).

Also from the **OpenHands Software Agent SDK** (version 1.31.0, the one CRG pins;
https://github.com/OpenHands/software-agent-sdk; its license is stated there),
which CRG runs its graph construction on: copied verbatim, the `finish` and `think` tool
descriptions and models (`openhands/sdk/tool/builtins/{finish,think}.py`), the `summary` and
`security_risk` schema fields, the error texts and the no-content nudge of its agent; ported,
the tool-schema simplification (`tool/schema.py`, `tool/tool.py`) and the tool-call argument
handling (`agent/utils.py`, `agent/agent.py`, `agent/response_dispatch.py`), in `tools.py`
and `construct.py`.

Not from Megagon Labs: `prompts/domains/deep_research_qa.txt` (our success criteria for QA
agents, in the format of their `prompts/domains/*/agent_success_criteria.txt`).

THE ORIGINAL SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.
