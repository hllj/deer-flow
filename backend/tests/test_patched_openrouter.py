"""OpenRouter adapter tests drive the real SDK over an offline HTTP transport."""

import json

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deerflow.models.patched_openrouter import PatchedChatOpenRouter

MODEL = "anthropic/claude-sonnet-5.5"
CLAUDE = "anthropic-claude-v1"


def _detail(**kwargs):
    return {"type": "reasoning.text", "index": 0, **kwargs}


STREAM = [
    {"role": "assistant", "content": "", "reasoning": "Hel", "reasoning_details": [_detail(text="Hel", format=CLAUDE)]},
    {"content": "", "reasoning": "lo", "reasoning_details": [_detail(text="lo", format=CLAUDE)]},
    {"content": "", "reasoning_details": [_detail(signature="SIG", format=CLAUDE)]},
    {"content": "", "reasoning_details": [{"type": "reasoning.encrypted", "data": "xx", "index": 0}]},
    {"tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
]
ASSEMBLED = [
    {"type": "reasoning.text", "text": "Hello", "signature": "SIG", "format": CLAUDE, "index": 0},
    {"type": "reasoning.encrypted", "data": "xx", "index": 0},
]


class Wire:
    def __init__(self):
        self.bodies: list[dict] = []
        self.events: list[dict] | None = None

    @property
    def body(self) -> dict:
        return self.bodies[-1]

    def respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        base = {"id": "gen-test", "created": 1, "model": "anthropic/claude-5.5-sonnet-20260101"}
        if not body.get("stream"):
            message = {"role": "assistant", "content": "Done.", "reasoning": "Hello", "reasoning_details": ASSEMBLED}
            return httpx.Response(200, request=request, json={**base, "object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
        events = self.events
        if events is None:
            events = [{**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in STREAM]
            events.append({**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        content = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, content=content)


@pytest.fixture
def wire(monkeypatch):
    recorder = Wire()

    def send(client, request, **kwargs):
        return recorder.respond(request)

    async def asend(client, request, **kwargs):
        return recorder.respond(request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    return recorder


def build(**kwargs) -> PatchedChatOpenRouter:
    return PatchedChatOpenRouter(model=MODEL, api_key="test-key", base_url="https://openrouter.ai/api/v1", max_retries=0, **kwargs)


def test_effort_is_sent_in_reasoning_object(wire):
    extra_body = {"reasoning": {"enabled": True, "exclude": True}}
    model = build(reasoning_effort="max", extra_body=extra_body)

    model.invoke("hi")

    assert wire.body["reasoning"] == {"effort": "max", "exclude": True}
    assert "reasoning_effort" not in wire.body
    assert model.extra_body == {"reasoning": {"enabled": True, "exclude": True}}


@pytest.mark.parametrize("off", [{"effort": "none"}, {"enabled": False}])
def test_off_switch_wins_over_effort(wire, off):
    build(reasoning_effort="high", extra_body={"reasoning": off}).invoke("hi")

    assert wire.body["reasoning"] == off
    assert "reasoning_effort" not in wire.body


def test_output_limit_uses_max_tokens(wire):
    build(max_tokens=100).invoke("hi")

    assert wire.body["max_tokens"] == 100
    assert "max_completion_tokens" not in wire.body


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_stream_reassembles_reasoning(wire, use_async):
    model = build()
    message = None
    if use_async:
        async for chunk in model.astream("hi"):
            message = chunk if message is None else message + chunk
    else:
        for chunk in model.stream("hi"):
            message = chunk if message is None else message + chunk

    assert message.additional_kwargs == {"reasoning_content": "Hello", "reasoning_details": ASSEMBLED, "openrouter_reasoning_model": MODEL}
    assert [call["id"] for call in message.tool_calls] == ["call-1"]


def test_entries_without_an_index_keep_their_block_boundaries(wire):
    def entry(**kwargs):
        return {"type": "reasoning.text", **kwargs}

    deltas = [[entry(text="Fir")], [entry(text="st")], [entry(signature="S1")], [entry(text="Second")], [entry(signature="S2")]]
    base = {"id": "gen-test", "object": "chat.completion.chunk", "created": 1, "model": MODEL}
    wire.events = [{**base, "choices": [{"index": 0, "delta": {"reasoning_details": details}, "finish_reason": None}]} for details in deltas]
    message = None

    for chunk in build().stream("hi"):
        message = chunk if message is None else message + chunk

    assert message.additional_kwargs["reasoning_details"] == [entry(text="First", signature="S1"), entry(text="Second", signature="S2")]


def test_non_streaming_reply_captures_reasoning(wire):
    message = build().invoke("hi")

    assert message.additional_kwargs["reasoning_content"] == "Hello"
    assert message.additional_kwargs["reasoning_details"] == ASSEMBLED
    assert message.additional_kwargs["openrouter_reasoning_model"] == MODEL


def _turn(call_id: str, **extra):
    ai = AIMessage(content="", tool_calls=[{"id": call_id, "name": "t", "args": {}}], additional_kwargs={"openrouter_reasoning_model": MODEL, **extra})
    return [ai, ToolMessage(content="ok", tool_call_id=call_id)]


def _assistants(body):
    return [message for message in body["messages"] if message["role"] == "assistant"]


def test_two_tool_turns_replay_their_own_reasoning(wire):
    first, second = [_detail(text="A")], [_detail(text="B")]

    build().invoke([HumanMessage(content="go"), *_turn("call-1", reasoning_details=first), *_turn("call-2", reasoning_details=second)])

    assert [message.get("reasoning_details") for message in _assistants(wire.body)] == [first, second]


def test_other_models_reasoning_is_not_replayed(wire):
    history = _turn("call-1", reasoning_details=[_detail(text="A")], reasoning_content="A")
    history[0].additional_kwargs["openrouter_reasoning_model"] = "openai/gpt-6-sol"

    build().invoke([HumanMessage(content="go"), *history])

    (assistant,) = _assistants(wire.body)
    assert "reasoning_details" not in assistant and "reasoning" not in assistant


def test_text_reasoning_replays_when_there_are_no_details(wire):
    build().invoke([HumanMessage(content="go"), *_turn("call-1", reasoning_content="because")])

    assert _assistants(wire.body)[0]["reasoning"] == "because"


def test_mid_stream_error_raises(wire):
    wire.events = [
        {"id": "gen-test", "object": "chat.completion.chunk", "created": 1, "model": MODEL, "choices": [{"index": 0, "delta": {"content": "par"}, "finish_reason": None}]},
        {"error": {"code": 502, "message": "upstream"}},
    ]

    with pytest.raises(openai.APIError):
        list(build().stream("hi"))
