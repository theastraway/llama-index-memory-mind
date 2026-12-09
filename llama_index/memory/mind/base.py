"""MIND long-term memory for LlamaIndex agents and chat engines."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.bridge.pydantic import (
    ConfigDict,
    Field,
    PrivateAttr,
    SerializeAsAny,
    model_serializer,
)
from llama_index.core.memory import BaseMemory
from llama_index.core.memory import Memory as LlamaIndexMemory

from llama_index.memory.mind.client import MindClient, render_context

logger = logging.getLogger(__name__)

MEMORY_HEADER = (
    "You have long-term memory from MIND (m-i-n-d.ai). Use it when it is "
    "relevant to the conversation. It can be incomplete or out of date; when it "
    "conflicts with what the user says now, trust the user."
)


def _text(message: ChatMessage) -> str:
    return (message.content or "").strip()


def _has_tool_calls(message: ChatMessage) -> bool:
    if (message.additional_kwargs or {}).get("tool_calls"):
        return True
    return any(
        getattr(block, "block_type", None) == "tool_call"
        for block in (message.blocks or [])
    )


def _title(prefix: str, user_text: str) -> str:
    first_line = user_text.splitlines()[0] if user_text else ""
    snippet = re.sub(r"[/()\[\]]", " ", first_line)
    snippet = re.sub(r"\s+", " ", snippet).strip()
    if len(snippet) > 60:
        snippet = snippet[:57].rstrip() + "..."
    return f"{prefix}: {snippet}" if snippet else prefix


class MindMemory(BaseMemory):
    """Long-term memory backed by MIND (https://m-i-n-d.ai).

    Short-term chat history lives in a regular LlamaIndex ``Memory``. On top of
    it, MindMemory:

    * **recalls**: before each LLM call it searches the MIND knowledge graph with
      the latest user message and adds what it finds to the system message;
    * **stores**: each finished turn (the user message and the assistant's final
      answer) is saved to MIND as a private entry. Tool-call messages are skipped.

    MIND keeps memory across sessions, apps and agents (Claude, Cursor, ChatGPT,
    other LlamaIndex apps) that use the same MIND account.

    Args:
        api_key: MIND API key. Defaults to the ``MIND_API_KEY`` environment variable.
        base_url: MIND API base URL. Defaults to ``MIND_BASE_URL`` or https://m-i-n-d.ai.
        client: A ready ``MindClient`` (overrides ``api_key`` and ``base_url``).
        primary_memory: Short-term chat memory. Defaults to ``Memory.from_defaults()``.

    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    primary_memory: SerializeAsAny[LlamaIndexMemory] = Field(
        description="Short-term chat history for the current conversation."
    )
    max_context_tokens: int = Field(
        default=4000,
        description="Token budget for what MIND returns on each recall.",
    )
    query_mode: Optional[str] = Field(
        default=None,
        description="MIND search mode: mix, hybrid, global, local or naive. "
        "None uses the server default.",
    )
    include_context: bool = Field(
        default=False,
        description="Also load the user's MIND context (who they are, rules, "
        "priorities) once per memory and add it to the system message.",
    )
    context_sections: List[str] = Field(
        default_factory=lambda: ["user", "rules", "priorities"],
        description="Sections to load when include_context is True.",
    )
    persist: bool = Field(
        default=True,
        description="Save each finished turn to MIND. False makes the memory read-only.",
    )
    tags: List[str] = Field(
        default_factory=lambda: ["llamaindex"],
        description="Tags added to every entry saved to MIND.",
    )
    folder: Optional[str] = Field(
        default=None,
        description="MIND folder (id, name or Parent/Child path) for saved entries.",
    )
    title_prefix: str = Field(
        default="LlamaIndex chat",
        description="Prefix of the title of each saved entry.",
    )

    _client: MindClient = PrivateAttr()
    _pending_user: Optional[str] = PrivateAttr(default=None)
    _recall_cache: Dict[Tuple[str, int, Optional[str]], str] = PrivateAttr(
        default_factory=dict
    )
    _context_cache: Optional[str] = PrivateAttr(default=None)
    _saved_entry_ids: List[str] = PrivateAttr(default_factory=list)
    _errors: List[str] = PrivateAttr(default_factory=list)

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[MindClient] = None,
        primary_memory: Optional[LlamaIndexMemory] = None,
        **kwargs: Any,
    ) -> None:
        mind_client = client or MindClient(api_key=api_key, base_url=base_url)
        super().__init__(
            primary_memory=primary_memory or LlamaIndexMemory.from_defaults(),
            **kwargs,
        )
        self._client = mind_client

    @classmethod
    def class_name(cls) -> str:
        return "MindMemory"

    @classmethod
    def from_defaults(cls, **kwargs: Any) -> MindMemory:
        """Create a MindMemory. Accepts the same arguments as the constructor."""
        return cls(**kwargs)

    @model_serializer
    def serialize_memory(self) -> Dict[str, Any]:
        # Same exclusions as the other memory integrations: these two keys do
        # not round-trip through serialization.
        return {
            "primary_memory": self.primary_memory.model_dump(
                exclude={"memory_blocks_template", "insert_method"}
            ),
            "max_context_tokens": self.max_context_tokens,
            "query_mode": self.query_mode,
            "include_context": self.include_context,
            "context_sections": self.context_sections,
            "persist": self.persist,
            "tags": self.tags,
            "folder": self.folder,
            "title_prefix": self.title_prefix,
        }

    # -- introspection --------------------------------------------------------
    @property
    def client(self) -> MindClient:
        return self._client

    @property
    def saved_entry_ids(self) -> List[str]:
        """Ids of the MIND entries this memory has saved."""
        return list(self._saved_entry_ids)

    @property
    def errors(self) -> List[str]:
        """MIND errors seen so far. Memory never raises them into the agent."""
        return list(self._errors)

    def _record_error(self, what: str, exc: Exception) -> None:
        msg = f"{what}: {exc}"
        self._errors.append(msg)
        logger.warning("MIND memory %s", msg)

    # -- recall ---------------------------------------------------------------
    def _recall_query(self, messages: List[ChatMessage], input: Optional[str]) -> str:
        if input and input.strip():
            return input.strip()
        for message in reversed(messages):
            if message.role == MessageRole.USER and _text(message):
                return _text(message)
        return self._pending_user or ""

    def _query_kwargs(self) -> Dict[str, Any]:
        return {
            "retrieve_only": True,
            "max_context_tokens": self.max_context_tokens,
            "mode": self.query_mode,
        }

    def _cache_key(self, query: str) -> Tuple[str, int, Optional[str]]:
        return (query, self.max_context_tokens, self.query_mode)

    @staticmethod
    def _recall_text(res: Any) -> str:
        if isinstance(res, dict):
            if res.get("empty"):
                return ""
            return str(res.get("response") or "").strip()
        return str(res or "").strip()

    def _cache_recall(self, key: Tuple[str, int, Optional[str]], text: str) -> None:
        if len(self._recall_cache) >= 32:
            self._recall_cache.clear()
        self._recall_cache[key] = text

    def _recall(self, query: str) -> str:
        if not query:
            return ""
        key = self._cache_key(query)
        if key not in self._recall_cache:
            try:
                res = self._client.query(query, **self._query_kwargs())
            except Exception as exc:
                self._record_error("recall failed", exc)
                return ""
            self._cache_recall(key, self._recall_text(res))
        return self._recall_cache[key]

    async def _arecall(self, query: str) -> str:
        if not query:
            return ""
        key = self._cache_key(query)
        if key not in self._recall_cache:
            try:
                res = await self._client.aquery(query, **self._query_kwargs())
            except Exception as exc:
                self._record_error("recall failed", exc)
                return ""
            self._cache_recall(key, self._recall_text(res))
        return self._recall_cache[key]

    def _load_context(self) -> str:
        if not self.include_context:
            return ""
        if self._context_cache is None:
            try:
                res = self._client.context(sections=self.context_sections)
            except Exception as exc:
                self._record_error("context load failed", exc)
                return ""
            self._context_cache = render_context(res)
        return self._context_cache

    async def _aload_context(self) -> str:
        if not self.include_context:
            return ""
        if self._context_cache is None:
            try:
                res = await self._client.acontext(sections=self.context_sections)
            except Exception as exc:
                self._record_error("context load failed", exc)
                return ""
            self._context_cache = render_context(res)
        return self._context_cache

    @staticmethod
    def _with_memory(
        messages: List[ChatMessage], context: str, recalled: str
    ) -> List[ChatMessage]:
        if not context and not recalled:
            return messages
        parts = [MEMORY_HEADER]
        if context:
            parts.append("## ABOUT THE USER (MIND context)\n" + context)
        if recalled:
            parts.append("## RECALLED FROM MIND\n" + recalled)
        memory_text = "\n\n".join(parts)
        messages = list(messages)
        if messages and messages[0].role == MessageRole.SYSTEM:
            existing = _text(messages[0])
            content = f"{existing}\n\n{memory_text}" if existing else memory_text
            messages[0] = ChatMessage(role=MessageRole.SYSTEM, content=content)
        else:
            messages.insert(
                0, ChatMessage(role=MessageRole.SYSTEM, content=memory_text)
            )
        return messages

    def get(self, input: Optional[str] = None, **kwargs: Any) -> List[ChatMessage]:
        """Chat history with what MIND recalls added to the system message."""
        messages = self.primary_memory.get(input=input, **kwargs)
        recalled = self._recall(self._recall_query(messages, input))
        return self._with_memory(messages, self._load_context(), recalled)

    async def aget(
        self, input: Optional[str] = None, **kwargs: Any
    ) -> List[ChatMessage]:
        messages = await self.primary_memory.aget(input=input, **kwargs)
        recalled = await self._arecall(self._recall_query(messages, input))
        context = await self._aload_context()
        return self._with_memory(messages, context, recalled)

    def get_all(self) -> List[ChatMessage]:
        """All short-term chat history (without MIND recall)."""
        return self.primary_memory.get_all()

    async def aget_all(self) -> List[ChatMessage]:
        return await self.primary_memory.aget_all()

    # -- store ----------------------------------------------------------------
    def _track(self, message: ChatMessage) -> Optional[Tuple[str, str]]:
        """Return (user, assistant) when this message completes a turn."""
        text = _text(message)
        if message.role == MessageRole.USER and text:
            self._pending_user = (
                f"{self._pending_user}\n\n{text}" if self._pending_user else text
            )
            return None
        if (
            message.role == MessageRole.ASSISTANT
            and text
            and not _has_tool_calls(message)
            and self._pending_user
        ):
            user, self._pending_user = self._pending_user, None
            return user, text
        return None

    def _entry(self, user: str, assistant: str) -> Tuple[str, Dict[str, Any]]:
        content = f"User: {user}\n\nAssistant: {assistant}"
        return content, {
            "title": _title(self.title_prefix, user),
            "tags": list(dict.fromkeys(self.tags)),
            "folder": self.folder,
        }

    def _remember_id(self, res: Any) -> None:
        if isinstance(res, dict):
            entry_id = res.get("id") or res.get("entry_id")
            if entry_id:
                self._saved_entry_ids.append(str(entry_id))

    def _save_turn(self, turn: Optional[Tuple[str, str]]) -> None:
        if not turn or not self.persist:
            return
        content, kwargs = self._entry(*turn)
        try:
            self._remember_id(self._client.create_entry(content, **kwargs))
        except Exception as exc:
            self._record_error("save failed", exc)

    async def _asave_turn(self, turn: Optional[Tuple[str, str]]) -> None:
        if not turn or not self.persist:
            return
        content, kwargs = self._entry(*turn)
        try:
            self._remember_id(await self._client.acreate_entry(content, **kwargs))
        except Exception as exc:
            self._record_error("save failed", exc)

    def put(self, message: ChatMessage) -> None:
        """Add a message to chat history; save the turn to MIND when it completes."""
        self.primary_memory.put(message)
        self._save_turn(self._track(message))

    async def aput(self, message: ChatMessage) -> None:
        await self.primary_memory.aput(message)
        await self._asave_turn(self._track(message))

    def put_messages(self, messages: List[ChatMessage]) -> None:
        for message in messages:
            self.put(message)

    async def aput_messages(self, messages: List[ChatMessage]) -> None:
        for message in messages:
            await self.aput(message)

    def set(self, messages: List[ChatMessage]) -> None:
        """Replace chat history. Only messages beyond the current history are saved."""
        known = len(self.primary_memory.get_all())
        for message in messages[known:]:
            self._save_turn(self._track(message))
        self.primary_memory.set(messages)

    async def aset(self, messages: List[ChatMessage]) -> None:
        known = len(await self.primary_memory.aget_all())
        for message in messages[known:]:
            await self._asave_turn(self._track(message))
        await self.primary_memory.aset(messages)

    def reset(self) -> None:
        """Clear the short-term chat history. Nothing is deleted from MIND."""
        self.primary_memory.reset()
        self._pending_user = None
        self._recall_cache.clear()
        self._context_cache = None

    async def areset(self) -> None:
        await self.primary_memory.areset()
        self._pending_user = None
        self._recall_cache.clear()
        self._context_cache = None
