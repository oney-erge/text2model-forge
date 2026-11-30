from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from text2model_forge.localdeploy import LocalDeployStructuredClient, StructuredResponseError


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passed: bool
    reason: str


@pytest.mark.parametrize("base_url,key_name,endpoint", [
    ("https://api.openai.com/v1", "OPENAI_API_KEY", "chat/completions"),
    ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY", "messages"),
])
def test_cloud_review_validates_the_same_multimodal_schema(monkeypatch, base_url, key_name, endpoint):
    monkeypatch.setenv(key_name, "session-test-key")
    image = "data:image/png;base64,dGVzdA=="

    def send(request):
        payload = json.loads(request.content)
        assert str(request.url) == f"{base_url}/{endpoint}"
        assert payload["model"] == "vision-model"
        if endpoint == "messages":
            assert request.headers["x-api-key"] == "session-test-key"
            assert payload["system"][0]["text"] == "Review a render."
            assert payload["messages"][0]["content"][0]["source"]["data"] == "dGVzdA=="
            assert payload["tools"][0]["input_schema"]["required"] == ["passed", "reason"]
            return httpx.Response(200, json={
                "content": [{"type": "tool_use", "input": {"passed": True, "reason": "fits"}}]
            })
        assert request.headers["authorization"] == "Bearer session-test-key"
        assert payload["messages"][1]["content"][0]["image_url"]["url"] == image
        assert payload["tools"][0]["function"]["parameters"]["required"] == ["passed", "reason"]
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [
            {"function": {"arguments": '{"passed":true,"reason":"fits"}'}}
        ]}}]})

    client_class = httpx.Client
    monkeypatch.setattr("text2model_forge.localdeploy.httpx.Client", lambda **kwargs: client_class(
        transport=httpx.MockTransport(send), **kwargs
    ))
    result = LocalDeployStructuredClient(base_url=base_url).request(
        model="vision-model",
        messages=[{"role": "system", "content": "Review a render."},
                  {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}]}],
        response_model=Assessment,
    )
    assert result == Assessment(passed=True, reason="fits")


def envelope(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def test_invalid_response_is_retried_and_schema_validated() -> None:
    payloads = []
    responses = iter([envelope('{"passed":"not-bool"}'), envelope('{"passed":true,"reason":"fixed"}')])

    def send(payload):
        payloads.append(payload)
        return next(responses)

    result = LocalDeployStructuredClient(sender=send).request(
        model="qwen3_6_27b",
        messages=[{"role": "user", "content": "Assess."}],
        response_model=Assessment,
    )
    assert result.passed is True
    assert len(payloads) == 2
    assert payloads[0]["response_format"]["type"] == "json_schema"
    assert "failed schema validation" in payloads[1]["messages"][-1]["content"]


def test_repeated_invalid_response_fails_closed() -> None:
    client = LocalDeployStructuredClient(sender=lambda payload: envelope("not json"))
    with pytest.raises(StructuredResponseError) as error:
        client.request(
            model="qwen3_6_27b",
            messages=[{"role": "user", "content": "Assess."}],
            response_model=Assessment,
            max_attempts=2,
        )
    assert len(error.value.errors) == 2


def test_retry_budget_is_bounded() -> None:
    client = LocalDeployStructuredClient(sender=lambda payload: envelope("{}"))
    with pytest.raises(ValueError, match="between 1 and 3"):
        client.request(
            model="qwen3_6_27b",
            messages=[],
            response_model=Assessment,
            max_attempts=4,
        )


def test_structured_response_retries_when_reasoning_exhausts_the_token_budget() -> None:
    payloads = []

    def send(payload):
        payloads.append(payload)
        if len(payloads) == 1:
            return {"choices": [{"message": {"content": "", "reasoning": "thinking"},
                                  "finish_reason": "length"}]}
        return envelope('{"passed":true,"reason":"usable"}')

    result = LocalDeployStructuredClient(sender=send, reasoning_effort=None).request(
        model="reviewer", messages=[{"role": "user", "content": "Assess."}],
        response_model=Assessment,
    )
    assert result.passed
    assert "reasoning_effort" not in payloads[0]
    assert payloads[1]["reasoning_effort"] == "none"


def test_plain_response_retries_when_reasoning_exhausts_the_token_budget() -> None:
    payloads = []

    def send(payload):
        payloads.append(payload)
        if len(payloads) == 1:
            return {"choices": [{"message": {"content": "", "reasoning": "thinking"},
                                  "finish_reason": "length"}]}
        return envelope("A crate.")

    assert LocalDeployStructuredClient(sender=send, reasoning_effort=None).complete(model="reviewer", messages=[]) == "A crate."
    assert payloads[1]["reasoning_effort"] == "none"
