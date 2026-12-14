"""Importing an OpenRouter model stores the capabilities OpenRouter publishes."""

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from app.gateway.routers import managed_models as router
from deerflow.config.app_config import AppConfig, reset_app_config, set_app_config
from deerflow.config.managed_models import ManagedModelStore
from deerflow.config.openrouter_capabilities import openrouter_capabilities

ADMIN = SimpleNamespace(state=SimpleNamespace(user=SimpleNamespace(system_role="admin")))
FULL = {
    "architecture": {"input_modalities": ["text", "image"]},
    "context_length": 200000,
    "reasoning": {"mandatory": True, "supported_efforts": ["max", "xhigh", "high", "medium", "low"], "default_effort": "high"},
}


def _reasoning(**fields):
    return openrouter_capabilities({"reasoning": fields})["reasoning"]


def test_capabilities_from_a_full_entry():
    caps = openrouter_capabilities(FULL)

    assert (caps["supports_vision"], caps["context_window"]) == (True, 200000)
    assert caps["reasoning"].thinking == "required"
    assert caps["reasoning"].history == "preserve"
    assert caps["reasoning"].effort.values == ["low", "medium", "high", "xhigh", "max"]
    assert caps["reasoning"].effort.default == "high"
    assert caps["reasoning"].effort.aliases == {"minimal": "low"}


@pytest.mark.parametrize("bad", [0, -1, "128000", True, None])
def test_bad_context_length_stays_empty(bad):
    assert openrouter_capabilities({"context_length": bad})["context_window"] is None


@pytest.mark.parametrize("architecture", [None, "text", {}, {"input_modalities": "image"}])
def test_unreadable_modalities_leave_vision_empty(architecture):
    assert openrouter_capabilities({"architecture": architecture})["supports_vision"] is None


def test_text_only_model_has_no_vision():
    assert openrouter_capabilities({"architecture": {"input_modalities": ["text"]}})["supports_vision"] is False


def test_no_reasoning_is_unsupported():
    assert openrouter_capabilities({})["reasoning"].thinking == "unsupported"


def test_unreadable_reasoning_stays_empty():
    assert openrouter_capabilities({"reasoning": True})["reasoning"] is None


def test_reasoning_without_levels_has_no_effort():
    reasoning = _reasoning(mandatory=False)

    assert (reasoning.thinking, reasoning.effort) == ("optional", None)


@pytest.mark.parametrize("efforts", [["none"], "high", [None, 5, "not a token"]])
def test_unusable_levels_leave_no_effort(efforts):
    assert _reasoning(supported_efforts=efforts).effort is None


@pytest.mark.parametrize("default", ["xhigh", "none", 3])
def test_default_outside_values_is_dropped(default):
    assert _reasoning(supported_efforts=["high", "low", "none"], default_effort=default).effort.default is None


def test_missing_levels_alias_to_the_nearest():
    assert _reasoning(supported_efforts=["high", "low"]).effort.aliases == {"minimal": "low", "medium": "low"}


def test_unknown_levels_are_kept_last_and_never_alias_targets():
    effort = _reasoning(supported_efforts=["turbo", "high"]).effort

    assert effort.values == ["high", "turbo"]
    assert effort.aliases == {"minimal": "high", "low": "high", "medium": "high"}


# --- Through the router ---

CATALOG = [
    {"id": "vendor/model", **FULL, "context_length": 100},
    {"id": "vendor/model:free", **FULL, "context_length": 200},
]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path))
    set_app_config(AppConfig.model_validate({"sandbox": {"use": "test"}}))
    yield ManagedModelStore()
    reset_app_config()


@pytest.fixture
def wire(monkeypatch):
    requests: list[httpx.Request] = []

    async def send(client, request, **kwargs):
        requests.append(request)
        if request.method == "GET":
            # A stream, so discovery's bounded reader sees the body in chunks.
            return httpx.Response(200, request=request, stream=httpx.ByteStream(json.dumps({"data": CATALOG}).encode()))
        body = json.loads(request.content)
        delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": "connection_check", "arguments": "{}"}}]}
        event = {"id": "gen-test", "object": "chat.completion.chunk", "created": 1, "model": body["model"], "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}]}
        content = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, content=content)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return requests


def _import(model: str, provider: str = "openrouter"):
    body = router.ImportModelRequest(connection=router.ModelConnection(provider=provider, api_key="test-key"), model=model)
    return router.import_model(ADMIN, body)


@pytest.mark.asyncio
async def test_import_saves_the_exact_models_capabilities(wire, store):
    result = await _import("vendor/model:free")

    assert result["status"] == "saved"
    (saved,) = store.list()
    assert (saved.context_window, saved.supports_vision, saved.reasoning.thinking) == (200, True, "required")
    assert saved.max_tokens is None


@pytest.mark.asyncio
async def test_import_without_metadata_saves_nothing(wire, store):
    with pytest.raises(HTTPException) as error:
        await _import("vendor/unlisted")

    assert error.value.status_code == 502
    assert error.value.detail["code"] == "discovery_failed"
    assert store.list() == []


@pytest.mark.asyncio
async def test_other_providers_do_not_fetch_the_catalog(wire, store):
    await _import("vendor/model", provider="stepfun")

    assert [request.method for request in wire] == ["POST"]
