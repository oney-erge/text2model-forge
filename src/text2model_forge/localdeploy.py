"""Schema-validating LocalDeploy client with bounded corrective retry."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from . import trace
from .reviewer_provider import cloud_completion, cloud_provider


def _usage(envelope: dict[str, Any]) -> dict[str, Any]:
    """What one reply cost: tokens, why it stopped, and how long the hidden reasoning ran."""
    try:
        choice = envelope["choices"][0]
        message = choice.get("message") or {}
        usage = envelope.get("usage") or {}
        return {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "reasoning_chars": len(str(message.get("reasoning") or "")),
        }
    except (KeyError, IndexError, TypeError, AttributeError):
        return {}


T = TypeVar("T", bound=BaseModel)
Sender = Callable[[dict[str, Any]], dict[str, Any]]


def _reasoning_exhausted(envelope: dict[str, Any]) -> bool:
    try:
        choice = envelope["choices"][0]
        message = choice["message"]
        return bool(choice.get("finish_reason") == "length" and not message.get("content")
                    and message.get("reasoning"))
    except (KeyError, IndexError, TypeError, AttributeError):
        return False


class StructuredResponseError(RuntimeError):
    def __init__(self, errors: list[str]):
        super().__init__("The reviewer did not return a schema-valid response: " + " | ".join(errors))
        self.errors = errors


class LocalDeployStructuredClient(Generic[T]):
    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "local",
        timeout_seconds: float = 300,
        sender: Sender | None = None,
        reasoning_effort: str | None = "none",
    ) -> None:
        # Hidden reasoning off unless asked for: on qwen3.5:9b every structured call spent its whole token budget
        # thinking and then retried without it, 8-20 s per call. Pass reasoning_effort=None for the model's default.
        self.reasoning_effort = reasoning_effort
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._sender = sender or self._send_http

    def _send_http(self, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_seconds) as client:
            if provider := cloud_provider(self.base_url):
                return cloud_completion(client, provider, payload)
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                detail = response.text.replace("\n", " ")[:1200]
                raise RuntimeError(
                    f"LocalDeploy HTTP {response.status_code}: {detail}"
                ) from exc
            return response.json()

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        """One unconstrained completion, returned as plain text.

        The schema-constrained `request()` is the normal path. This exists for
        callers that deliberately want the model to answer *without* a grammar
        first -- see src/text2model_forge/chunked_spec.py, where free prose is generated
        and then a second, constrained call extracts from it. It goes through
        the same `_sender`, so an injected test sender intercepts both.
        """
        payload = {
            "model": model,
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            **({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}),
        }
        described, images, image_bytes = trace.describe_messages(payload["messages"])
        with trace.span("llm", "free_text", model=model, images=images, image_bytes=image_bytes) as span:
            envelope = self._sender(payload)
            if _reasoning_exhausted(envelope):
                envelope = self._sender({**payload, "reasoning_effort": "none"})
            span.update(_usage(envelope))
            content = str(envelope["choices"][0]["message"]["content"])
            span["call"] = trace.save_llm_call(
                {"purpose": "free_text", "model": model, "messages": described, "answer": content, **_usage(envelope)}
            )
        return content

    def request(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response_model: type[T],
        max_attempts: int = 2,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        reasoning_effort: str | None = "default",
    ) -> T:
        if reasoning_effort == "default":
            reasoning_effort = self.reasoning_effort
        if max_attempts < 1 or max_attempts > 3:
            raise ValueError("max_attempts must be between 1 and 3")
        described, images, image_bytes = trace.describe_messages(messages)
        attempts: list[dict[str, Any]] = []
        with trace.span("llm", response_model.__name__, model=model, images=images, image_bytes=image_bytes) as span:
            try:
                return self._request(
                    model=model, messages=messages, response_model=response_model, max_attempts=max_attempts,
                    temperature=temperature, max_tokens=max_tokens, attempts=attempts, reasoning_effort=reasoning_effort,
                )
            finally:
                span["attempts"] = len(attempts)
                for key in ("prompt_tokens", "completion_tokens", "reasoning_chars"):
                    span[key] = sum(int(item.get(key) or 0) for item in attempts)
                span["call"] = trace.save_llm_call(
                    {"purpose": response_model.__name__, "model": model, "messages": described, "attempts": attempts}
                )

    def _request(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response_model: type[T],
        max_attempts: int,
        temperature: float,
        max_tokens: int,
        attempts: list[dict[str, Any]],
        reasoning_effort: str | None = None,
    ) -> T:
        working_messages = [dict(message) for message in messages]
        errors: list[str] = []
        schema = response_model.model_json_schema()
        disable_reasoning = False

        for attempt in range(1, max_attempts + 1):
            payload = {
                "model": model,
                "messages": working_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "strict": True,
                        "schema": schema,
                    },
                },
            }
            if disable_reasoning or reasoning_effort:
                payload["reasoning_effort"] = "none" if disable_reasoning else reasoning_effort
            try:
                envelope = self._sender(payload)
                attempts.append({
                    **_usage(envelope),
                    "answer": str(((envelope.get("choices") or [{}])[0].get("message") or {}).get("content") or "")[:20000],
                })
                if _reasoning_exhausted(envelope) and attempt < max_attempts:
                    errors.append(f"attempt {attempt}: reasoning exhausted the response token budget")
                    disable_reasoning = True
                    continue
                content = envelope["choices"][0]["message"]["content"]
                return response_model.model_validate_json(content)
            except (KeyError, IndexError, TypeError, ValidationError, ValueError) as exc:
                summary = str(exc).replace("\n", " ")[:1200]
                errors.append(f"attempt {attempt}: {summary}")
                if attempts:
                    attempts[-1]["error"] = summary
                if attempt >= max_attempts:
                    break
                prior = str(locals().get("content", ""))[:4000]
                working_messages.extend(
                    [
                        {"role": "assistant", "content": prior},
                        {
                            "role": "user",
                            "content": (
                                "The prior response failed schema validation. Return one corrected JSON object only. "
                                f"Validation error: {summary}"
                            ),
                        },
                    ]
                )
        raise StructuredResponseError(errors)
