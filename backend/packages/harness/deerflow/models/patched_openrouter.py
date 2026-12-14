"""OpenRouter adapter: the unified ``reasoning`` request object plus reasoning replay.

OpenRouter returns ``reasoning`` text and structured ``reasoning_details``, and
asks callers to send them back with tool results. ``ChatOpenAI`` drops both.
See https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from deerflow.models.assistant_payload_replay import restore_assistant_payloads
from deerflow.models.openai_response import GuardedChatOpenAI
from deerflow.models.reasoning_capture import typed_choice_message, with_reasoning_content

_DETAILS = "reasoning_details"
_SOURCE_MODEL = "openrouter_reasoning_model"
# Holds one chunk's raw entries until the stream wrapper collects them. They must
# not travel as ``reasoning_details``: LangChain's chunk merge concatenates
# strings such as ``format`` and folds different entries sharing an ``index``.
_DELTA = "_openrouter_reasoning_delta"


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    found = getattr(value, name, None)
    if found is None:
        found = (getattr(value, "model_extra", None) or {}).get(name)
    return found


def _block_key(merged: dict, entry: Mapping) -> tuple:
    index, kind = entry.get("index"), entry.get("type")
    if index is not None:
        return (index, kind)
    # ``index`` is optional. Without it only adjacent text fragments belong
    # together, and a signature closes their block.
    last = next(reversed(merged), None)
    if last is not None and last[:2] == (None, kind) and kind in ("reasoning.text", "reasoning.summary") and not merged[last].get("signature"):
        return last
    return (None, kind, len(merged))


def _accumulate(merged: dict[tuple[Any, Any], dict], entries: list) -> None:
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        target = merged.setdefault(_block_key(merged, entry), {})
        for key, value in entry.items():
            if value is None:
                target.setdefault(key, None)
            elif key in ("text", "summary") and isinstance(value, str):
                target[key] = (target.get(key) or "") + value
            else:
                target[key] = value


class PatchedChatOpenRouter(GuardedChatOpenAI):
    """ChatOpenAI that speaks OpenRouter's reasoning fields."""

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    @property
    def lc_secrets(self) -> dict[str, str]:
        return {"api_key": "OPENROUTER_API_KEY", "openai_api_key": "OPENROUTER_API_KEY"}

    # --- Request ---

    def _get_request_payload(self, input_: LanguageModelInput, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        original_messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if "max_completion_tokens" in payload:
            payload["max_tokens"] = payload.pop("max_completion_tokens")
        self._apply_reasoning(payload)
        restore_assistant_payloads(payload.get("messages", []), original_messages, self._replay_reasoning)
        return payload

    @staticmethod
    def _apply_reasoning(payload: dict) -> None:
        """Send effort inside ``reasoning``, which also accepts ``max``."""
        effort = payload.pop("reasoning_effort", None)
        if effort is None:
            return
        extra_body = dict(payload.get("extra_body") or {})
        reasoning = dict(extra_body.get("reasoning") or {})
        if reasoning.get("effort") != "none" and reasoning.get("enabled") is not False:
            reasoning.pop("enabled", None)
            reasoning.pop("max_tokens", None)
            reasoning["effort"] = effort
        extra_body["reasoning"] = reasoning
        payload["extra_body"] = extra_body

    def _replay_reasoning(self, payload_msg: dict, message: AIMessage) -> None:
        # Signatures and encrypted blocks are only valid for the model that made them.
        if message.additional_kwargs.get(_SOURCE_MODEL) != self.model_name:
            return
        if details := message.additional_kwargs.get(_DETAILS):
            payload_msg[_DETAILS] = details
        elif text := message.additional_kwargs.get("reasoning_content"):
            payload_msg["reasoning"] = text

    # --- Streaming capture ---

    def _convert_chunk_to_generation_chunk(self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None) -> ChatGenerationChunk | None:
        generation_chunk = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices") or []
        if generation_chunk is None or not choices or not isinstance(generation_chunk.message, AIMessageChunk):
            return generation_chunk
        delta = choices[0].get("delta") or {}
        message = generation_chunk.message
        if isinstance(text := delta.get("reasoning"), str) and text:
            message = with_reasoning_content(message, text)
        if details := delta.get(_DETAILS):
            message = message.model_copy(update={"additional_kwargs": {**message.additional_kwargs, _DELTA: details}})
        return ChatGenerationChunk(message=message, generation_info=generation_chunk.generation_info)

    def _final_chunk(self, merged: dict) -> ChatGenerationChunk | None:
        if not merged:
            return None
        return ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs={_DETAILS: list(merged.values()), _SOURCE_MODEL: self.model_name}))

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        merged: dict = {}
        saw_text = False
        for chunk in super()._stream(*args, **kwargs):
            saw_text = saw_text or "reasoning_content" in chunk.message.additional_kwargs
            _accumulate(merged, chunk.message.additional_kwargs.pop(_DELTA, []))
            yield chunk
        if (final := self._final_chunk(merged)) is not None:
            yield final
        elif saw_text:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs={_SOURCE_MODEL: self.model_name}))

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        merged: dict = {}
        saw_text = False
        async for chunk in super()._astream(*args, **kwargs):
            saw_text = saw_text or "reasoning_content" in chunk.message.additional_kwargs
            _accumulate(merged, chunk.message.additional_kwargs.pop(_DELTA, []))
            yield chunk
        if (final := self._final_chunk(merged)) is not None:
            yield final
        elif saw_text:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs={_SOURCE_MODEL: self.model_name}))

    # --- Non-streaming capture ---

    def _create_chat_result(self, response: dict | Any, generation_info: dict | None = None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        response_dict = response if isinstance(response, dict) else response.model_dump()
        choices = response_dict.get("choices") or []
        generations = list(result.generations)
        for index, generation in enumerate(generations):
            message = generation.message
            if index >= len(choices) or not isinstance(message, AIMessage):
                continue
            sources = [choices[index].get("message") or {}, typed_choice_message(response, index)]
            text = next((value for source in sources if (value := _field(source, "reasoning"))), None)
            details = next((value for source in sources if (value := _field(source, _DETAILS))), None)
            if not text and not details:
                continue
            if text:
                message = with_reasoning_content(message, text)
            extra = {_SOURCE_MODEL: self.model_name, **({_DETAILS: details} if details else {})}
            message = message.model_copy(update={"additional_kwargs": {**message.additional_kwargs, **extra}})
            generations[index] = ChatGeneration(message=message, generation_info=generation.generation_info)
        return ChatResult(generations=generations, llm_output=result.llm_output)
