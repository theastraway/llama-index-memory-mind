# LlamaIndex Memory Integration: MIND

[MIND](https://m-i-n-d.ai) is persistent memory and a knowledge graph for AI agents. `llama-index-memory-mind` adds MIND as long-term memory to LlamaIndex agents and chat engines. The memory is shared with every other app and agent on the same MIND account: Claude, Cursor, ChatGPT, n8n, LangChain and other LlamaIndex apps.

`MindMemory` wraps the usual short-term LlamaIndex `Memory` and adds two things:

- **Recall.** Before each LLM call, it searches your MIND knowledge graph with the latest user message. Whatever it finds is added to the system message.
- **Store.** Each finished turn (the user message and the assistant's final answer) is saved to MIND as a private entry. Tool-call messages are skipped.

A MIND outage never breaks your agent. Failed calls are logged and listed in `memory.errors`, and the conversation continues without them.

## Installation

```bash
pip install llama-index-memory-mind
```

## Setup

Create an API key at [m-i-n-d.ai](https://m-i-n-d.ai) under Settings → Developer → API Keys:

```bash
export MIND_API_KEY=mind_...
```

## Usage

### With a FunctionAgent

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from llama_index.memory.mind import MindMemory

memory = MindMemory()  # reads MIND_API_KEY

agent = FunctionAgent(tools=[], llm=OpenAI(model="gpt-4o-mini"))

await agent.run(
    "Hi, I'm Sam. I build in Rust and I prefer short answers.", memory=memory
)

# A new process, a new day, or another agent on the same MIND account:
await agent.run("Which language do I build in?", memory=MindMemory())
```

### With a ReActAgent

```python
from llama_index.core.agent.workflow import ReActAgent

agent = ReActAgent(tools=[], llm=llm)
await agent.run("What do you know about my current projects?", memory=MindMemory())
```

### With a chat engine

```python
from llama_index.core.chat_engine import SimpleChatEngine

engine = SimpleChatEngine.from_defaults(llm=llm, memory=MindMemory())
print(engine.chat("What did we decide about the launch date?"))
```

## Options

```python
MindMemory(
    api_key=None,  # default: MIND_API_KEY
    base_url=None,  # default: MIND_BASE_URL or https://m-i-n-d.ai
    max_context_tokens=4000,  # budget for what MIND returns on each recall
    query_mode=None,  # "mix", "hybrid", "global", "local" or "naive"; None = server default
    include_context=False,  # also load who the user is, their rules and priorities (once)
    context_sections=["user", "rules", "priorities"],
    persist=True,  # False = read-only, nothing is saved
    tags=["llamaindex"],  # tags on every saved entry
    folder=None,  # MIND folder for saved entries (id, name or "Parent/Child")
    title_prefix="LlamaIndex chat",
    primary_memory=None,  # your own short-term llama_index Memory
)
```

- `memory.saved_entry_ids` lists the MIND entries this memory has saved.
- `memory.errors` lists any MIND errors it has seen.
- `memory.reset()` clears the short-term chat history only. It never deletes anything from MIND.
- `memory.client` is a small `MindClient` (sync and async) for `/developer/v1/entries`, `/query` and `/context`.

## Development

```bash
uv sync --group test --group lint
uv run pytest tests/unit_tests
uv run ruff check . && uv run ruff format --check .

# live smoke test with a throwaway MIND account (deletes what it creates)
MIND_TEST_API_KEY=mind_... uv run pytest tests/integration_tests -v
```

## Links

- MIND developer docs: https://m-i-n-d.ai/developer
- MIND MCP server: https://github.com/theastraway/MIND_mcp
- MIND for LangChain: https://github.com/theastraway/langchain-mind

MIT licensed.

## Release

Releases are published to PyPI from a maintainer's machine, not from GitHub Actions (Actions is turned off on theastraway repos).

1. Bump the version and merge to `main`.
2. Run `~/.claude/scripts/pypi-publish-all.sh llama-index-memory-mind` on the release Mac. It builds the sdist and wheel, runs `twine check --strict`, uploads with an account-scoped PyPI API token, and confirms the new version on PyPI. A version already on PyPI is skipped.
