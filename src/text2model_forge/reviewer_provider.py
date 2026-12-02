"""Transport and credential handling for Studio's optional cloud reviewers."""
from __future__ import annotations

import json
import os
from typing import Any

import httpx


CLOUD_REVIEWERS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
}


def cloud_provider(base_url: str) -> str | None:
    return next(
        (name for name, (url, _) in CLOUD_REVIEWERS.items() if base_url.rstrip("/") == url),
        None,
    )


def cloud_headers(provider: str, key: str | None = None) -> dict[str, str]:
    key_name = CLOUD_REVIEWERS[provider][1]
    key = os.environ.get(key_name, "").strip() if key is None else key.strip()
    if not key:
        raise RuntimeError(f"Enter a reviewer API key in Setup or set {key_name} before starting Studio.")
    if provider == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    return {"Authorization": f"Bearer {key}"}


def reviewer_models(base_url: str, *, key: str | None = None) -> list[str]:
    provider = cloud_provider(base_url)
    headers = cloud_headers(provider, key) if provider else {}
    with httpx.Client(timeout=4) as client:
        response = client.get(f"{base_url.rstrip('/')}/models", headers=headers)
    response.raise_for_status()
    return sorted(item["id"] for item in response.json()["data"] if isinstance(item.get("id"), str))


def connect_cloud(provider: str, key: str) -> None:
    if provider not in CLOUD_REVIEWERS or not 1 <= len(key) <= 512:
        raise ValueError("Choose OpenAI or Claude and enter an API key.")
    url, variable = CLOUD_REVIEWERS[provider]
    try:
        reviewer_models(url, key=key)
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        raise ValueError("Could not validate this API key. Check the key and provider access.") from exc
    os.environ[variable] = key


def _claude_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content:
        if part["type"] != "image_url":
            blocks.append(part)
            continue
        url = part["image_url"]["url"]
        if url.startswith("data:") and ";base64," in url:
            media, data = url.removeprefix("data:").split(";base64,", 1)
            source = {"type": "base64", "media_type": media, "data": data}
        else:
            source = {"type": "url", "url": url}
        blocks.append({"type": "image", "source": source})
    return blocks


def _claude_request(payload: dict[str, Any]) -> dict[str, Any]:
    system = []
    messages = []
    for message in payload["messages"]:
        blocks = _claude_blocks(message.get("content") or "")
        if not blocks:
            continue
        if message["role"] == "system":
            system.extend(blocks)
        else:
            messages.append({"role": message["role"], "content": blocks})
    request = {"model": payload["model"], "messages": messages, "max_tokens": payload["max_tokens"]}
    if system:
        request["system"] = system
    if schema := payload.get("response_format", {}).get("json_schema"):
        name = schema["name"]
        request["tools"] = [{"name": name, "input_schema": schema["schema"]}]
        request["tool_choice"] = {"type": "tool", "name": name}
    return request


def _openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    request = {
        "model": payload["model"],
        "messages": payload["messages"],
        "max_completion_tokens": payload["max_tokens"],
    }
    if schema := payload.get("response_format", {}).get("json_schema"):
        name = schema["name"]
        request["tools"] = [{
            "type": "function", "function": {"name": name, "parameters": schema["schema"], "strict": False}
        }]
        request["tool_choice"] = {"type": "function", "function": {"name": name}}
    return request


def cloud_completion(
    client: httpx.Client, provider: str, payload: dict[str, Any],
) -> dict[str, Any]:
    base_url, _ = CLOUD_REVIEWERS[provider]
    claude = provider == "anthropic"
    request = _claude_request(payload) if claude else _openai_request(payload)
    endpoint = "messages" if claude else "chat/completions"
    response = client.post(f"{base_url}/{endpoint}", headers=cloud_headers(provider), json=request)
    if response.is_error:
        if response.status_code == 401:
            detail = "Check the API key in Setup."
        elif response.status_code == 429:
            detail = "Check your quota or retry after the provider rate limit clears."
        else:
            detail = "Check model access and make sure it supports images and tool calls."
        raise RuntimeError(f"{provider} reviewer returned HTTP {response.status_code}. {detail}")
    envelope = response.json()
    if not claude:
        message = envelope["choices"][0]["message"]
        if tools := message.get("tool_calls"):
            message["content"] = tools[0]["function"]["arguments"]
        return envelope
    blocks = envelope["content"]
    result = next((block["input"] for block in blocks if block["type"] == "tool_use"), None)
    content = (json.dumps(result) if result is not None
               else "\n".join(block["text"] for block in blocks if block["type"] == "text"))
    usage = envelope.get("usage", {})
    return {
        "choices": [{"message": {"content": content}, "finish_reason": envelope.get("stop_reason")}],
        "usage": {"prompt_tokens": usage.get("input_tokens"), "completion_tokens": usage.get("output_tokens")},
    }
