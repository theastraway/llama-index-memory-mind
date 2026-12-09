"""Live smoke test against the real MIND API.

Skipped unless MIND_TEST_API_KEY is set. Use a key for a throwaway test account,
never a personal or admin key. Every entry it saves is deleted at the end.

    MIND_TEST_API_KEY=mind_... pytest tests/integration_tests -v
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator

import pytest
from llama_index.core.base.llms.types import ChatMessage, MessageRole

from llama_index.memory.mind import MindClient, MindMemory

API_KEY = os.environ.get("MIND_TEST_API_KEY")
BASE_URL = os.environ.get("MIND_BASE_URL")
MARKER = f"llama-index-memory-mind smoke {int(time.time())}"

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not API_KEY, reason="MIND_TEST_API_KEY not set"),
]


@pytest.fixture(scope="module")
def memory() -> Iterator[MindMemory]:
    client = MindClient(api_key=API_KEY, base_url=BASE_URL)
    mem = MindMemory(client=client, tags=["llamaindex", "smoke-test"])
    yield mem
    errors = []
    for entry_id in mem.saved_entry_ids:
        try:
            client.delete_entry(entry_id)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{entry_id}: {e}")
    assert not errors, f"cleanup failed: {errors}"


def test_saves_a_turn(memory: MindMemory) -> None:
    memory.put(
        ChatMessage(role=MessageRole.USER, content=f"{MARKER}: I prefer Neovim.")
    )
    memory.put(ChatMessage(role=MessageRole.ASSISTANT, content="Noted, Neovim."))
    assert memory.errors == []
    assert len(memory.saved_entry_ids) == 1


async def test_recall_async(memory: MindMemory) -> None:
    messages = await memory.aget(input="Which editor does the test user prefer?")
    assert memory.errors == []
    assert messages[0].role == MessageRole.SYSTEM
    assert "RECALLED FROM MIND" in (messages[0].content or "")


def test_context_loads(memory: MindMemory) -> None:
    memory.include_context = True
    memory.get(input="hello")
    assert memory.errors == []
