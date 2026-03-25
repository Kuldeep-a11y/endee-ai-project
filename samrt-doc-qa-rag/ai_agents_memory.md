# AI Agents and Long-Term Memory

## What Are AI Agents?

An AI agent is a software system that perceives its environment, reasons about it, and takes
actions to achieve a goal. Unlike a single-turn chatbot, an agent operates over multiple steps,
using tools (web search, code execution, database queries) and maintaining state across a session.

Popular agent frameworks include LangChain, LlamaIndex, AutoGen, and CrewAI.

## The Memory Problem

A fundamental limitation of LLMs is their fixed context window — typically 8 000–128 000 tokens.
In long-running tasks an agent may accumulate far more observations, tool outputs, and dialogue
turns than fit in one context window. Without a memory system, earlier information is simply lost.

## Vector Memory with Endee

By storing agent observations as embeddings in Endee, agents can:

1. **Write to memory** — after each tool call, embed the result and upsert into Endee.
2. **Read from memory** — before each reasoning step, query Endee for the K most relevant past
   observations given the current sub-goal.
3. **Forget gracefully** — old, irrelevant records can be expired or scored by recency.

This transforms Endee into a long-term, semantically searchable memory for agents.

## Example: Research Agent with Endee Memory

```
agent starts task: "Summarise the latest research on transformer efficiency."

Step 1: web_search("efficient transformers 2024")
        → results stored in Endee as memory chunks

Step 2: web_search("flash attention mechanism")
        → results stored in Endee

Step 3: Endee.query("transformer efficiency techniques", top_k=5)
        → retrieves relevant past observations
        → LLM synthesises a final summary grounded in gathered evidence
```

## Benefits Over In-Context Memory

| | In-Context | Endee Vector Memory |
|---|---|---|
| Capacity | Limited by context window | Millions of observations |
| Retrieval | Sequential / summarisation | Semantic nearest-neighbour |
| Persistence | Ephemeral (lost on restart) | Durable (disk-backed) |
| Cost | Grows with context length | Fixed retrieval cost |

## Endee Configuration for Agents

```python
from endee import Endee, Precision

client = Endee()
client.create_index(
    name="agent_memory",
    dimension=384,
    space_type="cosine",
    precision=Precision.INT8,
)
```

Upsert after each tool call, query before each reasoning step.
Keep `meta.timestamp` in the payload to enable recency weighting.