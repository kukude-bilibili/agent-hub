"""Collect numeric context measurements for one chat response."""

import json
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing
from time import perf_counter
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import LLMResult

logger = logging.getLogger("uvicorn.error")


class ChatContextMetrics(BaseCallbackHandler):
    run_inline = True

    def __init__(self, question_chars: int) -> None:
        self.question_chars = question_chars
        self.retrieval_context_chars = 0
        self._started_at = perf_counter()
        self._calls: dict[UUID, dict[str, int | None]] = {}

    def on_chat_model_start(
        self, serialized: dict, messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs
    ) -> None:
        # LangChain dispatches one message list per model run.
        (prompt,) = messages
        current = next(
            (i for i in range(len(prompt) - 1, -1, -1) if isinstance(prompt[i], HumanMessage)),
            len(prompt),
        )
        sizes = {
            "system_text_chars": 0,
            "history_text_chars": 0,
            "turn_text_chars": 0,
            "tool_result_text_chars": 0,
            "image_count": 0,
        }
        for index, message in enumerate(prompt):
            if isinstance(message, SystemMessage):
                bucket = "system_text_chars"
            elif isinstance(message, ToolMessage):
                bucket = "tool_result_text_chars"
            else:
                bucket = "history_text_chars" if index < current else "turn_text_chars"
            if isinstance(message.content, str):
                sizes[bucket] += len(message.content)
            else:
                for block in message.content:
                    if isinstance(block, str):
                        sizes[bucket] += len(block)
                    elif isinstance(block, dict):
                        if block.get("type") == "text" and isinstance(block.get("text"), str):
                            sizes[bucket] += len(block["text"])
                        elif block.get("type") in ("image", "image_url"):
                            sizes["image_count"] += 1
        self._calls[run_id] = {
            **sizes,
            "input_tokens": None,
            "output_tokens": None,
        }

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs) -> None:
        call = self._calls.get(run_id)
        if call is None:
            return
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if usage:
                    call["input_tokens"] = usage.get("input_tokens")
                    call["output_tokens"] = usage.get("output_tokens")
                    return

    async def observe(
        self, stream: AsyncGenerator[str, None], mode: str
    ) -> AsyncGenerator[str, None]:
        first_text_ms = None
        status = "interrupted"
        try:
            async with aclosing(stream):
                async for frame in stream:
                    if frame.startswith("event: token\n") and first_text_ms is None:
                        first_text_ms = self._elapsed_ms()
                    elif frame.startswith("event: error\n"):
                        status = "error"
                    elif frame.startswith("event: done\n"):
                        status = "done"
                    yield frame
        except Exception:
            status = "error"
            raise
        finally:
            calls = list(self._calls.values())
            reported = [call["input_tokens"] for call in calls if call["input_tokens"] is not None]
            result = {
                "mode": mode,
                "status": status,
                "question_chars": self.question_chars,
                "retrieval_context_chars": self.retrieval_context_chars,
                "first_text_ms": first_text_ms,
                "elapsed_ms": self._elapsed_ms(),
                "model_calls": calls,
                "calls_with_input_tokens": len(reported),
                "total_input_tokens": (
                    sum(reported) if calls and len(reported) == len(calls) else None
                ),
            }
            logger.info("chat_context_metrics %s", json.dumps(result, separators=(",", ":")))

    def _elapsed_ms(self) -> int:
        return round((perf_counter() - self._started_at) * 1000)
