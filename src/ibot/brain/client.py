from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from ibot.config import BrainConfig, env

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
        api_key: str = "",
        stream: bool = False,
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
        request_timeout_s: float = 0.0,
        connect_timeout_s: float = 3.0,
        keep_warm_s: float = 0.0,
        supports_schema: bool = True,
        writes_speech: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.supports_schema = supports_schema
        self.writes_speech = writes_speech
        self._stream = stream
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
        self._request_timeout = request_timeout_s
        self._connect_timeout = connect_timeout_s
        self._keep_warm = keep_warm_s
        self._last_used = time.monotonic()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self._http = httpx.AsyncClient(base_url=self.base_url, headers=headers, transport=transport)
        self._known: bool | None = None
        self._checked_at = 0.0
        self._problem = ""
        self.talking: bool | None = None
        self.on_result: Callable[[bool], None] | None = None

    async def available(self) -> bool:
        if self._known is not None and time.monotonic() - self._checked_at < self._probe_interval:
            return self._known
        problem = ""
        try:
            response = await self._http.get("/models", timeout=self._probe_timeout)
            if response.status_code == 401:
                problem = _REJECTED.format(name=self.name)
                ok = False
            else:
                ids = [m.get("id") for m in response.json().get("data", [])]
                ok = response.status_code == 200 and (not ids or self.model in ids)
                if response.status_code == 200 and ids and self.model not in ids:
                    problem = f"{self.name} is up but {self.model} is not offered (has {ids})"
        except httpx.ConnectError:
            ok = False
            problem = _UNREACHABLE.format(name=self.name, url=self.base_url)
            if self.name == "mac":
                problem += _LAUNCH_OMLX
        except (httpx.HTTPError, ValueError):
            ok = False
        self._report(problem)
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
            "stream": self._stream,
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
        limit = max(timeout, self._request_timeout)
        started = self._last_used = time.monotonic()
        try:
            async with asyncio.timeout(limit):
                text, thought = await self._send(body, limit)
        except (httpx.HTTPError, KeyError, IndexError, ValueError, TimeoutError) as e:
            self._remember(False)
            self._talked(False)
            detail = ""
            if isinstance(e, httpx.HTTPStatusError):
                detail = f" {e.response.text[:300]}"
            if isinstance(e, TimeoutError):
                e = TimeoutError(f"no complete reply within {limit:.0f}s")
            raise BrainError(f"{self.name}: {e}{detail}") from e
        except BrainError:
            self._remember(False)
            self._talked(False)
            raise
        self._remember(True)
        self._report("")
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

    async def _send(self, body: dict[str, Any], limit: float) -> tuple[str, str]:
        timeout = httpx.Timeout(limit, connect=min(self._connect_timeout, limit))
        request = self._http.build_request("POST", "/chat/completions", json=body, timeout=timeout)
        response = await self._http.send(request, stream=True)
        try:
            if response.status_code == 401:
                self._report(_REJECTED.format(name=self.name))
                raise BrainError(_REJECTED.format(name=self.name))
            if response.status_code >= 400:
                await response.aread()
                response.raise_for_status()
            if "text/event-stream" in response.headers.get("content-type", ""):
                return await _read_stream(response)
            await response.aread()
            message = response.json()["choices"][0]["message"]
            thought = message.get("reasoning_content") or message.get("reasoning") or ""
            return _clean(message.get("content") or ""), thought
        finally:
            await response.aclose()

    async def keep_warm(self) -> None:
        if not self._keep_warm or time.monotonic() - self._last_used < self._keep_warm:
            return
        self._last_used = time.monotonic()
        limit = self._request_timeout or 60.0
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1,
            "stream": self._stream,
        }
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        try:
            async with asyncio.timeout(limit):
                await self._send(body, limit)
        except (httpx.HTTPError, BrainError, TimeoutError, KeyError, IndexError, ValueError) as e:
            log.warning("%s: keep-warm request failed (%s)", self.name, e)
            return
        log.info("%s: kept the model loaded", self.name)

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

    def _report(self, problem: str) -> None:
        if problem == self._problem:
            return
        if problem:
            log.error("%s", problem)
        elif self._problem:
            log.info("%s is reachable again", self.name)
        self._problem = problem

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


_REJECTED = (
    "{name}: the LLM server rejected the API key (HTTP 401); set OMLX_API_KEY in .env to "
    "oMLX's API key"
)
_UNREACHABLE = "{name}: no LLM server at {url}"
_LAUNCH_OMLX = "; launch the oMLX menu-bar app on the Mac (and check it serves on 0.0.0.0:11435)"


async def _read_stream(response: httpx.Response) -> tuple[str, str]:
    content: list[str] = []
    thought: list[str] = []
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("error"):
            raise BrainError(f"server error: {chunk['error']}")
        for choice in chunk.get("choices") or ():
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            thought.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
    return _clean("".join(content)), "".join(thought)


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


def make_clients(cfg: BrainConfig, api_key: str | None = None) -> list[ChatClient]:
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
        "request_timeout_s": cfg.request_timeout_s,
        "connect_timeout_s": cfg.connect_timeout_s,
    }
    clients = []
    if cfg.mac_enabled:
        key = env("OMLX_API_KEY") if api_key is None else api_key
        if key:
            clients.append(
                ChatClient(
                    "mac",
                    cfg.mac_url,
                    cfg.mac_model,
                    api_key=key,
                    stream=True,
                    keep_warm_s=cfg.keep_warm_s,
                    **common,
                )
            )
        else:
            log.error(
                "OMLX_API_KEY is not set, so the Mac brain is off; put oMLX's API key in .env "
                "(see .env.example)"
            )
    if cfg.npu_enabled:
        clients.append(
            ChatClient(
                "npu",
                cfg.npu_url,
                cfg.npu_model,
                supports_schema=False,
                writes_speech=False,
                **{
                    **common,
                    "reasoning_effort": "",
                    "reasoning_on_effort": "",
                    "request_timeout_s": 0.0,
                },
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
