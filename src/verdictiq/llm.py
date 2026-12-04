"""LLM access: SubAPI (OpenAI-compatible Chat Completions) or a deterministic mock.

SubAPI rules we follow (see DECISIONS.md):
- Chat Completions only; no temperature/top_p/max_tokens/stop/seed or any other unknown field.
- No native tool calling: we ask for a JSON object (response_format json_object) and validate it with Pydantic.
- timeout=150, max_retries=0 in the SDK; we retry only HTTP 429, honouring Retry-After, at most 2 times.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, TypeVar

import httpx
import openai
from pydantic import BaseModel, ValidationError

from .config import Settings
from .trace import Tracer

T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    """The endpoint cannot be reached (SubAPI not running)."""


class LLMError(RuntimeError):
    """The call failed or returned output we could not validate."""


def unreachable_message(base_url: str) -> str:
    return (f"LLM endpoint not reachable at {base_url} — start SubAPI (`npm start` in the subAPI folder) "
            f"and retry.")


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating ```json fences or chatter around it."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise json.JSONDecodeError("not a JSON object", text, 0)
    return obj


class BaseLLM:
    name = "base"

    def __init__(self, settings: Settings):
        self.settings = settings

    def _chat(self, messages: list[dict[str, str]], *, model: str, json_mode: bool,
              context: dict[str, Any]) -> tuple[str, int, int]:
        raise NotImplementedError

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        s = self.settings
        return tokens_in / 1e6 * s.cost_in_per_mtok + tokens_out / 1e6 * s.cost_out_per_mtok

    def complete_json(self, *, system: str, user: str, schema: type[T], purpose: str, node: str,
                      tracer: Tracer, context: dict[str, Any] | None = None, model: str | None = None) -> T:
        """One JSON call, validated with `schema`. One repair attempt if the JSON is invalid."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        model = model or self.settings.model
        last_err = ""
        for attempt in (1, 2):
            t0 = time.perf_counter()
            try:
                text, tin, tout = self._chat(messages, model=model, json_mode=True, context=context or {})
            except LLMUnavailable:
                tracer.emit("error", node, purpose, error="endpoint unreachable")
                raise
            except LLMError as exc:
                tracer.emit("llm_call", node, purpose, input=user, error=str(exc),
                            latency_ms=(time.perf_counter() - t0) * 1000, model=model, llm=self.name)
                raise
            ms = (time.perf_counter() - t0) * 1000
            try:
                parsed = schema.model_validate(extract_json(text))
                tracer.emit("llm_call", node, purpose, input=user, output=text, tokens_in=tin, tokens_out=tout,
                            latency_ms=ms, cost_usd=self.cost(tin, tout), model=model, llm=self.name, attempt=attempt)
                return parsed
            except (json.JSONDecodeError, ValidationError) as exc:
                last_err = f"invalid JSON for {schema.__name__}: {str(exc)[:200]}"
                tracer.emit("llm_call", node, purpose, input=user, output=text, tokens_in=tin, tokens_out=tout,
                            latency_ms=ms, cost_usd=self.cost(tin, tout), error=last_err, model=model,
                            llm=self.name, attempt=attempt)
                messages = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "That was not valid. Reply with ONLY one JSON object matching the "
                                                "requested keys. No prose, no code fences."},
                ]
        raise LLMError(last_err)


class SubAPILLM(BaseLLM):
    name = "subapi"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.client = openai.OpenAI(base_url=settings.base_url, api_key=settings.api_key,
                                    timeout=settings.timeout_s, max_retries=0)

    def _chat(self, messages, *, model, json_mode, context):
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(self.settings.max_429_retries + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                usage = resp.usage
                text = resp.choices[0].message.content or ""
                return text, (usage.prompt_tokens if usage else 0), (usage.completion_tokens if usage else 0)
            except openai.RateLimitError as exc:
                if attempt >= self.settings.max_429_retries:
                    raise LLMError(f"rate limited (429) after {attempt} retries: {exc.message[:160]}") from None
                time.sleep(_retry_after(exc.response, attempt))
            except (openai.APIConnectionError, httpx.ConnectError):
                raise LLMUnavailable(unreachable_message(self.settings.base_url)) from None
            except openai.APITimeoutError:
                raise LLMError(f"timed out after {self.settings.timeout_s:.0f}s") from None
            except openai.APIStatusError as exc:
                raise LLMError(f"HTTP {exc.status_code}: {str(exc.message)[:200]}") from None
        raise LLMError("unreachable")  # pragma: no cover

    def ping(self) -> None:
        """Cheap reachability check (GET /health, no model call)."""
        url = self.settings.base_url.rstrip("/").removesuffix("/v1") + "/health"
        try:
            httpx.get(url, timeout=5, headers={"Authorization": f"Bearer {self.settings.api_key}"})
        except httpx.HTTPError:
            raise LLMUnavailable(unreachable_message(self.settings.base_url)) from None


def _retry_after(response: httpx.Response | None, attempt: int) -> float:
    try:
        value = float(response.headers.get("retry-after", "")) if response is not None else None
    except ValueError:
        value = None
    backoff = 2.0 * (2 ** attempt)
    return min(value if value is not None else backoff, 60.0)


# --- Mock --------------------------------------------------------------------------
MockPolicy = Callable[[str, dict[str, Any]], dict[str, Any]]


def default_mock_policy(purpose: str, context: dict[str, Any]) -> dict[str, Any]:
    """Deterministic stand-in for the model. Proves the pipeline, not the model's judgement."""
    if purpose == "investigate":
        tried = [s["action"] for s in context.get("steps", [])]
        last = context.get("steps", [])[-1] if context.get("steps") else None
        if last and last.get("outcome") in ("explained", "conflict"):
            return {"action": "conclude", "reason": "evidence found", "args": {}}
        for action in ("find_amendment", "find_credit_note"):
            if action not in tried:
                return {"action": action, "reason": f"check {action.split('_', 1)[1].replace('_', ' ')}", "args": {}}
        return {"action": "conclude", "reason": "nothing explains the difference", "args": {}}
    if purpose == "report":
        return {"explanation": context.get("template_explanation", "")}
    if purpose == "raw_loop":
        tried = [s["tool"] for s in context.get("steps", [])]
        if "get_invoice_line" not in tried:
            return {"action": "get_invoice_line", "args": {"line_id": context.get("line_id")}, "reason": "read billed rate"}
        if "get_contract_rate" not in tried:
            return {"action": "get_contract_rate", "args": context.get("lane_args", {}), "reason": "read contract rate"}
        return {"action": "conclude", "args": {"verdict": context.get("mock_verdict", "MISMATCH")}, "reason": "compared"}
    return {}


class MockLLM(BaseLLM):
    name = "mock"

    def __init__(self, settings: Settings, policy: MockPolicy = default_mock_policy):
        super().__init__(settings)
        self.policy = policy

    def _chat(self, messages, *, model, json_mode, context):
        purpose = context.get("purpose", "")
        return json.dumps(self.policy(purpose, context)), 0, 0

    def complete_json(self, **kw):  # type: ignore[override]
        kw["context"] = {**(kw.get("context") or {}), "purpose": kw["purpose"]}
        kw["model"] = "mock"
        return super().complete_json(**kw)


def make_llm(settings: Settings) -> BaseLLM:
    if settings.llm_mode == "mock":
        return MockLLM(settings)
    if settings.llm_mode == "subapi":
        return SubAPILLM(settings)
    raise ValueError(f"unknown llm mode {settings.llm_mode!r} (use 'subapi' or 'mock')")
