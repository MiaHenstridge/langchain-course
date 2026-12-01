"""05 · The system prompt.

The last knob: `system_prompt=`. For a deep agent the system prompt is the
architecture of its reasoning, identity, and boundaries — it AUGMENTS the harness's
built-in base prompt (the one you got for free in example 01). This example writes
one that follows the five principles from the chapter:

  1. Clear identity and scope — what the agent is, and what it is NOT.
  2. Empower, don't constrain — give the end goal, not a fixed tool sequence.
  3. A reasoning framework, not a flowchart — a repeatable approach, not If/Then.
  4. Heuristic boundaries — compressed principles that cover many edge cases.
  5. Language efficiency — no repetition, no contradictory instructions.

Ask the same agent an in-scope and an out-of-scope question to see the prompt
shape its behavior. Needs only OPENAI_API_KEY.
"""