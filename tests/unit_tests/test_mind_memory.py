"""Unit tests for MindMemory. The MIND API is mocked with httpx.MockTransport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.memory import BaseMemory

from llama_index.memory.mind import MindApiError, MindClient, MindMemory

RECALL = "Entity: the user prefers Neovim and lives in Montana."


class FakeMind:
    """Records requests and answers like the MIND developer API."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.fail = fail
        self.next_id = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.calls.append((request.method, request.url.path, body))
        assert request.headers["X-API-Key"] == "mind_test"
        if self.fail:
            return httpx.Response(503, text="down")
        path = request.url.path
        if path == "/developer/v1/query":
            return httpx.Response(200, json={"response": RECALL, "sources": []})
        if path == "/developer/v1/context":
            return httpx.Response(
                200,
                json={
                    "sections": [
                        {
                            "section": "user",
                            "items": [
                                {"text": "Name: Test User", "date": "2026-12-09"}
                            ],
                        }
                    ]
                },
            )
        if path == "/developer/v1/entries":
            self.next_id += 1
            return httpx.Response(200, json={"id": f"entry-{self.next_id}"})
        return httpx.Response(404, json={"detail": "Not Found"})

    def paths(self, path: str) -> list[dict[str, Any]]:
        return [body for _, p, body in self.calls if p == path]


def make_memory(fake: FakeMind, **kwargs: Any) -> MindMemory:
    client = MindClient(
        api_key="mind_test",
        transport=httpx.MockTransport(fake),
        async_transport=httpx.MockTransport(fake),
    )
    return MindMemory(client=client, **kwargs)


def user(text: str) -> ChatMessage:
    return ChatMessage(role=MessageRole.USER, content=text)


def assistant(text: str) -> ChatMessage:
    return ChatMessage(role=MessageRole.ASSISTANT, content=text)


def test_is_base_memory_and_needs_key(monkeypatch: pytest.MonkeyPatch) -> None:
    assert BaseMemory.__name__ in [c.__name__ for c in MindMemory.__mro__]
    monkeypatch.delenv("MIND_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MIND API key"):
        MindMemory()
    monkeypatch.setenv("MIND_API_KEY", "mind_env")
    memory = MindMemory.from_defaults()
    assert memory.client.base_url == "https://m-i-n-d.ai"
    assert "mind_env" not in repr(memory.client)


def test_get_adds_recall_to_system_message() -> None:
    fake = FakeMind()
    memory = make_memory(fake)
    memory.put(user("Which editor do I like?"))

    messages = memory.get()

    assert messages[0].role == MessageRole.SYSTEM
    assert RECALL in messages[0].content
    assert messages[1].content == "Which editor do I like?"
    query = fake.paths("/developer/v1/query")[0]
    assert query["query"] == "Which editor do I like?"
    assert query["retrieve_only"] is True
    assert query["max_context_tokens"] == 4000
    assert "mode" not in query


def test_get_merges_into_existing_system_message_and_caches() -> None:
    fake = FakeMind()
    memory = make_memory(fake, query_mode="local", max_context_tokens=1500)
    memory.put(ChatMessage(role=MessageRole.SYSTEM, content="Be brief."))
    memory.put(user("hello"))

    first = memory.get()
    second = memory.get()

    assert first[0].content.startswith("Be brief.")
    assert RECALL in first[0].content
    assert [m.role for m in first].count(MessageRole.SYSTEM) == 1
    assert first[0].content == second[0].content
    queries = fake.paths("/developer/v1/query")
    assert len(queries) == 1  # cached
    assert queries[0]["mode"] == "local"
    assert queries[0]["max_context_tokens"] == 1500
    # the stored history is not modified
    assert memory.get_all()[0].content == "Be brief."


def test_input_overrides_query_and_context_loads_once() -> None:
    fake = FakeMind()
    memory = make_memory(fake, include_context=True)
    out = memory.get(input="where do I live?")
    memory.get(input="where do I live?")
    assert "Name: Test User" in out[0].content
    assert fake.paths("/developer/v1/query")[0]["query"] == "where do I live?"
    context_calls = fake.paths("/developer/v1/context")
    assert len(context_calls) == 1
    assert context_calls[0]["sections"] == ["user", "rules", "priorities"]


def test_no_user_message_means_no_recall() -> None:
    fake = FakeMind()
    memory = make_memory(fake)
    assert memory.get() == []
    assert fake.calls == []


def test_turn_saved_once_assistant_answers() -> None:
    fake = FakeMind()
    memory = make_memory(fake, tags=["llamaindex", "demo"], folder="Agents")
    memory.put(user("My favourite colour is green (really)/teal"))
    assert fake.paths("/developer/v1/entries") == []

    tool_call = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="calling a tool",
        additional_kwargs={"tool_calls": [{"id": "1"}]},
    )
    memory.put(tool_call)
    memory.put(ChatMessage(role=MessageRole.TOOL, content="tool output"))
    assert fake.paths("/developer/v1/entries") == []

    memory.put(assistant("Noted: green."))
    entries = fake.paths("/developer/v1/entries")
    assert len(entries) == 1
    entry = entries[0]
    assert entry["content"] == (
        "User: My favourite colour is green (really)/teal\n\nAssistant: Noted: green."
    )
    assert entry["tags"] == ["llamaindex", "demo"]
    assert entry["folder"] == "Agents"
    assert "/" not in entry["title"] and "(" not in entry["title"]
    assert entry["title"].startswith("LlamaIndex chat: My favourite colour")
    assert memory.saved_entry_ids == ["entry-1"]
    assert len(memory.get_all()) == 4

    # a second assistant message without a new user message is not saved again
    memory.put(assistant("Anything else?"))
    assert len(fake.paths("/developer/v1/entries")) == 1


def test_persist_false_is_read_only() -> None:
    fake = FakeMind()
    memory = make_memory(fake, persist=False)
    memory.put(user("hi"))
    memory.put(assistant("hello"))
    assert fake.paths("/developer/v1/entries") == []


def test_set_only_saves_new_messages() -> None:
    fake = FakeMind()
    memory = make_memory(fake)
    memory.set([user("old question"), assistant("old answer")])
    assert len(fake.paths("/developer/v1/entries")) == 1
    memory.set(
        [
            user("old question"),
            assistant("old answer"),
            user("new question"),
            assistant("new answer"),
        ]
    )
    entries = fake.paths("/developer/v1/entries")
    assert len(entries) == 2
    assert entries[1]["content"].startswith("User: new question")


def test_mind_errors_never_break_the_agent() -> None:
    fake = FakeMind(fail=True)
    memory = make_memory(fake, include_context=True)
    memory.put(user("hi"))
    memory.put(assistant("hello"))
    messages = memory.get()
    assert [m.content for m in messages] == ["hi", "hello"]
    assert len(memory.errors) == 3
    assert all("503" in e for e in memory.errors)


def test_client_raises_api_error() -> None:
    client = MindClient(
        api_key="mind_test", transport=httpx.MockTransport(FakeMind(fail=True))
    )
    with pytest.raises(MindApiError) as err:
        client.query("x")
    assert err.value.status == 503


def test_reset_keeps_mind_data() -> None:
    fake = FakeMind()
    memory = make_memory(fake)
    memory.put(user("hi"))
    memory.reset()
    assert memory.get_all() == []
    assert not any(method == "DELETE" for method, _, _ in fake.calls)


async def test_async_roundtrip() -> None:
    fake = FakeMind()
    memory = make_memory(fake)
    await memory.aput(user("async question"))
    out = await memory.aget()
    assert RECALL in out[0].content
    await memory.aput_messages([assistant("async answer")])
    assert len(fake.paths("/developer/v1/entries")) == 1
    await memory.aset([*await memory.aget_all(), user("q2"), assistant("a2")])
    assert len(fake.paths("/developer/v1/entries")) == 2
    await memory.areset()
    assert await memory.aget_all() == []


def test_serializes() -> None:
    memory = make_memory(FakeMind(), tags=["x"])
    data = memory.model_dump()
    assert data["tags"] == ["x"]
    assert "primary_memory" in data
    assert "mind_test" not in json.dumps(data, default=str)


def test_simple_chat_engine() -> None:
    from llama_index.core.chat_engine import SimpleChatEngine
    from llama_index.core.llms import MockLLM

    fake = FakeMind()
    memory = make_memory(fake)
    engine = SimpleChatEngine.from_defaults(llm=MockLLM(), memory=memory)
    response = engine.chat("What do you remember about me?")
    assert str(response)
    assert fake.paths("/developer/v1/query")[0]["query"] == (
        "What do you remember about me?"
    )
    entries = fake.paths("/developer/v1/entries")
    assert len(entries) == 1
    assert entries[0]["content"].startswith("User: What do you remember about me?")


async def test_function_agent() -> None:
    mock = pytest.importorskip("llama_index.core.llms.mock")
    llm_cls = getattr(mock, "MockFunctionCallingLLMWithChatMemoryOfLastCall", None)
    if llm_cls is None:
        pytest.skip("mock function-calling LLM not in this llama-index-core")
    from llama_index.core.agent.workflow import FunctionAgent
    from llama_index.core.tools import FunctionTool

    def get_weather(city: str = "Bozeman") -> str:
        """Get the weather for a city."""
        return f"Snow in {city}"

    fake = FakeMind()
    memory = make_memory(fake)
    llm = llm_cls()
    agent = FunctionAgent(tools=[FunctionTool.from_defaults(get_weather)], llm=llm)

    await agent.run("What's the weather?", memory=memory)

    # the LLM saw the MIND recall in its system message
    assert any(RECALL in (m.content or "") for m in llm.last_chat_messages or [])
    entries = fake.paths("/developer/v1/entries")
    assert len(entries) == 1
    assert entries[0]["content"] == (
        "User: What's the weather?\n\nAssistant: Tool calls complete."
    )
