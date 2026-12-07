from __future__ import annotations

import contextlib
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from ibot.config import BrainConfig

log = logging.getLogger(__name__)

Message = dict[str, str]

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class BrainError(RuntimeError):
    pass


class ChatClient:
    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        *,
        reasoning_effort: str = "",
        reasoning_on_effort: str = "",
        reasoning_extra_tokens: int = 0,
        temperature: float = 0.3,
        top_p: float = 0.0,
        top_k: int = 0,
        presence_penalty: float = 0.0,
        reasoning_temperature: float = 0.0,
        reasoning_top_p: float = 0.0,
        probe_timeout_s: float = 1.0,
        probe_interval_s: float = 5.0,
        supports_schema: bool = True,
        writes_speech: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.supports_schema = supports_schema
        self.writes_speech = writes_speech
        self._reasoning_effort = reasoning_effort
        self._reasoning_on = reasoning_on_effort
        self._reasoning_extra = reasoning_extra_tokens
        self._temperature = temperature
        self._sampling = {"top_p": top_p, "top_k": top_k, "presence_penalty": presence_penalty}
        self._reasoning_sampling = {
            "temperature": reasoning_temperature or temperature,
            "top_p": reasoning_top_p or top_p,
        }
        self._probe_timeout = probe_timeout_s
        self._probe_interval = probe_interval_s
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/"), transport=transport)
        self._known: bool | None = None
        self._checked_at = 0.0
        self.talking: bool | None = None
        self.on_result: Callable[[bool], None] | None = None

    async def available(self) -> bool:
        if self._known is not None and time.monotonic() - self._checked_at < self._probe_interval:
            return self._known
        try:
            response = await self._http.get("/models", timeout=self._probe_timeout)
            ids = [m.get("id") for m in response.json().get("data", [])]
            ok = response.status_code == 200 and (not ids or self.model in ids)
            if response.status_code == 200 and ids and self.model not in ids:
                log.warning("%s is up but %s is not loaded (has %s)", self.name, self.model, ids)
        except (httpx.HTTPError, ValueError):
            ok = False
        self._remember(ok)
        return ok

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        timeout: float,
        schema: dict[str, Any] | None = None,
        reasoning: bool = False,
    ) -> str:
        think = reasoning and bool(self._reasoning_on)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": max_tokens + (self._reasoning_extra if think else 0),
            "temperature": self._temperature,
            "stream": False,
        }
        body.update({k: v for k, v in self._sampling.items() if v})
        if think:
            body.update({k: v for k, v in self._reasoning_sampling.items() if v})
        effort = self._reasoning_on if think else self._reasoning_effort
        if effort:
            body["reasoning_effort"] = effort
        if schema is not None and self.supports_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            }
        started = time.monotonic()
        try:
            response = await self._http.post("/chat/completions", json=body, timeout=timeout)
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            self._remember(False)
            self._talked(False)
            detail = ""
            if isinstance(e, httpx.HTTPStatusError):
                detail = f" {e.response.text[:300]}"
            raise BrainError(f"{self.name}: {e}{detail}") from e
        self._remember(True)
        text = _clean(message.get("content") or "")
        thought = message.get("reasoning_content") or message.get("reasoning") or ""
        if not text:
            text = _clean(thought)
        log.info(
            "%s answered in %.2fs (effort %s, %d words of thinking)",
            self.name,
            time.monotonic() - started,
            effort or "default",
            len(thought.split()),
        )
        self._talked(bool(text))
        if not text:
            raise BrainError(f"{self.name}: empty reply")
        return text

    async def verify(self) -> bool:
        with contextlib.suppress(BrainError):
            await self.complete(
                [{"role": "user", "content": "Reply with OK."}], max_tokens=8, timeout=15
            )
        return bool(self.talking)

    def _talked(self, ok: bool) -> None:
        self.talking = ok
        if self.on_result is not None:
            self.on_result(ok)

    async def complete_json(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        timeout: float,
        schema: dict[str, Any],
        reasoning: bool = False,
    ) -> dict[str, Any]:
        return parse_json(
            await self.complete(
                messages,
                max_tokens=max_tokens,
                timeout=timeout,
                schema=schema,
                reasoning=reasoning,
            )
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    def _remember(self, ok: bool) -> None:
        self._known = ok
        self._checked_at = time.monotonic()


def _clean(text: str) -> str:
    return _THINK.sub("", text).strip()


def parse_json(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise BrainError(f"no JSON object in reply: {text[:120]!r}")
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise BrainError(f"bad JSON in reply: {e}") from e
    if not isinstance(value, dict):
        raise BrainError("reply JSON is not an object")
    return value


def make_clients(cfg: BrainConfig) -> list[ChatClient]:
    common: dict[str, Any] = {
        "reasoning_effort": cfg.reasoning_effort,
        "reasoning_on_effort": cfg.reasoning_on_effort,
        "reasoning_extra_tokens": cfg.reasoning_extra_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "top_k": cfg.top_k,
        "presence_penalty": cfg.presence_penalty,
        "reasoning_temperature": cfg.reasoning_temperature,
        "reasoning_top_p": cfg.reasoning_top_p,
        "probe_timeout_s": cfg.probe_timeout_s,
        "probe_interval_s": cfg.probe_interval_s,
    }
    clients = []
    if cfg.mac_enabled:
        clients.append(ChatClient("mac", cfg.mac_url, cfg.mac_model, **common))
    if cfg.npu_enabled:
        clients.append(
            ChatClient(
                "npu",
                cfg.npu_url,
                cfg.npu_model,
                supports_schema=False,
                writes_speech=False,
                **{**common, "reasoning_effort": "", "reasoning_on_effort": ""},
            )
        )
    return clients


class Brain:
    def __init__(self, clients: Sequence[ChatClient]) -> None:
        self.clients = list(clients)

    async def pick(self) -> ChatClient | None:
        for client in self.clients:
            if await client.available():
                return client
        return None

    async def aclose(self) -> None:
        for client in self.clients:
            await client.aclose()
