"""LLM access layer: provider factory, primary->fallback model chain, JSON helper, streaming.
Model rationale (also in README): a stronger model for planning/answering, a fast cheap model for routing, tool
selection and RLM sub-calls (high fan-out). If the primary model errors, the other model is tried before failing."""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator

import structlog

from app.config import Settings
from app.llm_mock import mock_complete

log = structlog.get_logger()


class LLMUnavailable(Exception):
    pass


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content or [])


def extract_json(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


class LLMClient:
    def __init__(self, s: Settings) -> None:
        self.s = s
        self.provider = s.llm_provider
        key = s.anthropic_api_key if self.provider == "anthropic" else s.openai_api_key
        if self.provider != "mock" and not key:
            log.warning("llm_key_missing_falling_back_to_mock", provider=self.provider)
            self.provider = "mock"
        self._main = self._fast = None
        if self.provider != "mock":
            self._main, self._fast = self._build(s.llm_model, key), self._build(s.llm_fast_model, key)

    def _build(self, model: str, key: str):
        if self.provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model, api_key=key, temperature=0, max_tokens=1500,
                                 timeout=self.s.llm_timeout_s, max_retries=2)
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, api_key=key, temperature=0, max_tokens=1500,
                          timeout=self.s.llm_timeout_s, max_retries=2)

    def _chain(self, fast: bool):
        return [self._fast, self._main] if fast else [self._main, self._fast]

    async def complete(self, task: str, system: str, user: str, *, fast: bool = False, max_tokens: int = 1200) -> str:
        if self.provider == "mock":
            return mock_complete(task, system, user)
        from langchain_core.messages import HumanMessage, SystemMessage
        msgs = [SystemMessage(content=system), HumanMessage(content=user)]
        last: Exception | None = None
        for model in self._chain(fast):
            try:
                msg = await model.ainvoke(msgs, config={"run_name": f"llm.{task}", "tags": [task]}, max_tokens=max_tokens)
                return _text(msg.content)
            except Exception as exc:
                last = exc
                log.warning("llm_call_failed", task=task, error=f"{type(exc).__name__}: {exc}")
        raise LLMUnavailable(str(last)) from last

    async def stream(self, task: str, system: str, user: str) -> AsyncIterator[str]:
        if self.provider == "mock":
            for tok in mock_complete(task, system, user).split(" "):
                yield tok + " "
                await asyncio.sleep(0.005)
            return
        from langchain_core.messages import HumanMessage, SystemMessage
        msgs = [SystemMessage(content=system), HumanMessage(content=user)]
        last: Exception | None = None
        for model in self._chain(False):
            started = False
            try:
                async for chunk in model.astream(msgs, config={"run_name": f"llm.{task}", "tags": [task]}):
                    t = _text(chunk.content)
                    if t:
                        started = True
                        yield t
                return
            except Exception as exc:
                if started:  # cannot switch model mid-answer
                    raise LLMUnavailable("stream interrupted") from exc
                last = exc
                log.warning("llm_stream_failed", task=task, error=f"{type(exc).__name__}: {exc}")
        raise LLMUnavailable(str(last)) from last
