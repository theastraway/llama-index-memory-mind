"""Small sync and async client for the MIND Developer REST API.

Covers the three endpoints the memory needs: entries (store), query (recall)
and context (identity, rules, priorities). Docs: https://m-i-n-d.ai/developer
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional

import httpx

from llama_index.memory.mind._version import __version__

DEFAULT_BASE_URL = "https://m-i-n-d.ai"
DEFAULT_TIMEOUT = 60.0


class MindApiError(Exception):
    """Raised when the MIND API returns a non-2xx response."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"MIND API error {status}: {body[:500]}")


def _clean(params: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    return {k: v for k, v in (params or {}).items() if v is not None and v != ""}


def _parse(res: httpx.Response) -> Any:
    text = res.text
    if res.status_code >= 400:
        raise MindApiError(res.status_code, text)
    if not text:
        return None
    try:
        return res.json()
    except ValueError:
        return text


class MindClient:
    """Client for the MIND Developer API.

    Args:
        api_key: MIND API key (starts with ``mind_``). Defaults to the
            ``MIND_API_KEY`` environment variable. Create one at
            https://m-i-n-d.ai -> Settings -> Developer -> API Keys.
        base_url: Base URL of the MIND API. Defaults to ``MIND_BASE_URL`` or
            https://m-i-n-d.ai.
        timeout: Request timeout in seconds.
        transport: Optional httpx transport (tests, proxies).
        async_transport: Optional httpx async transport.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        key = api_key or os.environ.get("MIND_API_KEY")
        if not key:
            raise ValueError(
                "A MIND API key is required. Pass api_key or set MIND_API_KEY. "
                "Create one at https://m-i-n-d.ai/developer"
            )
        self.base_url = (
            base_url or os.environ.get("MIND_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        self.timeout = timeout
        self._headers = {
            "X-API-Key": key,
            "Content-Type": "application/json",
            "User-Agent": f"llama-index-memory-mind/{__version__}",
        }
        self._transport = transport
        self._async_transport = async_transport

    def __repr__(self) -> str:  # never expose the key
        return f"MindClient(base_url={self.base_url!r})"

    def request(self, method: str, path: str, json: Any = None) -> Any:
        with httpx.Client(
            base_url=self.base_url,
            headers=self._headers,
            timeout=self.timeout,
            transport=self._transport,
            follow_redirects=True,
        ) as http:
            return _parse(http.request(method, path, json=json))

    async def arequest(self, method: str, path: str, json: Any = None) -> Any:
        async with httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._headers,
            timeout=self.timeout,
            transport=self._async_transport,
            follow_redirects=True,
        ) as http:
            return _parse(await http.request(method, path, json=json))

    # -- store ---------------------------------------------------------------
    def create_entry(self, content: str, **kwargs: Any) -> Any:
        """POST /developer/v1/entries: store a private entry."""
        return self.request(
            "POST", "/developer/v1/entries", {"content": content, **_clean(kwargs)}
        )

    async def acreate_entry(self, content: str, **kwargs: Any) -> Any:
        return await self.arequest(
            "POST", "/developer/v1/entries", {"content": content, **_clean(kwargs)}
        )

    def delete_entry(self, entry_id: str) -> Any:
        """DELETE /developer/v1/entries/{id}."""
        return self.request("DELETE", f"/developer/v1/entries/{entry_id}")

    # -- recall --------------------------------------------------------------
    def query(self, query: str, **kwargs: Any) -> Any:
        """POST /developer/v1/query: search the knowledge graph."""
        return self.request(
            "POST", "/developer/v1/query", {"query": query, **_clean(kwargs)}
        )

    async def aquery(self, query: str, **kwargs: Any) -> Any:
        return await self.arequest(
            "POST", "/developer/v1/query", {"query": query, **_clean(kwargs)}
        )

    def context(self, **kwargs: Any) -> Any:
        """POST /developer/v1/context: dated, sourced session context."""
        return self.request("POST", "/developer/v1/context", _clean(kwargs))

    async def acontext(self, **kwargs: Any) -> Any:
        return await self.arequest("POST", "/developer/v1/context", _clean(kwargs))


def render_context(res: Any) -> str:
    """Render a /developer/v1/context response as plain text for a prompt."""
    if not isinstance(res, Mapping):
        return ""
    parts: list[str] = []
    for section in res.get("sections") or []:
        items = [i for i in section.get("items") or [] if i and i.get("text")]
        if not items:
            continue
        lines = [
            f"- {i['text'].strip()}" + (f" [{i['date']}]" if i.get("date") else "")
            for i in items
        ]
        parts.append(
            f"## {str(section.get('section', '')).upper()}\n" + "\n".join(lines)
        )
    return "\n\n".join(parts)
