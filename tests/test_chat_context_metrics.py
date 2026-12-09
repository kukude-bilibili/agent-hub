"""Verify context measurements through the chat route with a simulated model API."""

import json
import logging

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

QUESTION = "本题题干"
REFERENCE = "只保留这一段检索资料"
ANSWER = "答题结果"
TOOL_RESULT = "工具提供的资料"


def _model_response(request: httpx.Request) -> httpx.Response:
    messages = json.loads(request.content)["messages"]
    tool_returned = any(m["role"] == "tool" for m in messages)
    wants_tool = any(m["role"] == "system" and m["content"] == "call lookup" for m in messages)
    if wants_tool and not tool_returned:
        delta = {"role": "assistant", "tool_calls": [
            {"index": 0, "id": "call_test", "type": "function",
             "function": {"name": "lookup", "arguments": "{}"}},
        ]}
        reason = "tool_calls"
    else:
        delta = {"role": "assistant", "content": ANSWER}
        reason = "stop"
    chunk = {"id": "test", "object": "chat.completion.chunk", "created": 1, "model": "test"}
    events = [
        {**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]},
    ]
    if not tool_returned:
        events.append({
            **chunk, "choices": [],
            "usage": {"prompt_tokens": 123, "completion_tokens": 3, "total_tokens": 126},
        })
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, text=body + "data: [DONE]\n\n",
    )


@pytest.fixture
def chat_client(monkeypatch):
    from api import chat

    model = ChatOpenAI(
        api_key="fake", base_url="https://model.test/v1", model="test",
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(_model_response)),
    )
    app = FastAPI()
    app.include_router(chat.router, prefix="/api/chat")
    app.dependency_overrides[chat.get_current_user] = lambda: "owner"
    monkeypatch.setattr(chat.config, "CHAT_CONTEXT_METRICS", True)
    monkeypatch.setattr(chat.store, "get_conversation", lambda *_: {"kb_id": "kb"})
    monkeypatch.setattr(chat.store, "get_messages", lambda *_, **__: [
        {"role": "user", "content": "上一题"},
        {"role": "assistant", "content": "已经讲解"},
        {"role": "user", "content": QUESTION},
    ])
    monkeypatch.setattr(chat.store, "count_messages", lambda *_: 3)
    monkeypatch.setattr(chat.store, "add_message", lambda *_, **__: 42)
    monkeypatch.setattr(chat.quota, "consume", lambda *_: None)
    monkeypatch.setattr(chat.pipelines, "owner_of", lambda *_: "owner")
    monkeypatch.setattr(chat.pipelines, "exists", lambda *_: True)
    monkeypatch.setattr(chat, "get_llm", lambda **_: model)
    monkeypatch.setattr(chat, "get_vision_llm", lambda **_: model)
    with TestClient(app) as client:
        yield client, model, chat


def _read_metrics(caplog) -> dict:
    (line,) = [m for m in caplog.messages if m.startswith("chat_context_metrics ")]
    assert all(value not in line for value in (QUESTION, REFERENCE, ANSWER, TOOL_RESULT))
    return json.loads(line.split(" ", 1)[1])


def test_rag_metrics_preserve_response(chat_client, monkeypatch, caplog):
    from langchain_core.documents import Document

    class Pipeline:
        def retrieve_with_score(self, question, top_k):
            return [(Document(page_content=REFERENCE, metadata={"source": "course"}), 0.1)]

        def _format_refs(self, docs_scores):
            return ""

        def build_sources(self, docs_scores):
            return []

    client, _, chat = chat_client
    monkeypatch.setattr(chat.pipelines, "get_or_create", lambda *_: Pipeline())
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    body = {"sid": "session", "question": QUESTION, "mode": "rag"}
    response = client.post("/api/chat/stream", json=body)
    assert response.status_code == 200
    assert "event: done\n" in response.text
    result = _read_metrics(caplog)
    assert result["status"] == "done"
    assert result["retrieval_context_chars"] > len(REFERENCE)
    assert result["model_calls"][0]["history_text_chars"] == len("上一题已经讲解")
    assert result["total_input_tokens"] == 123
    assert result["elapsed_ms"] >= result["first_text_ms"]

    caplog.clear()
    monkeypatch.setattr(chat.config, "CHAT_CONTEXT_METRICS", False)
    assert client.post("/api/chat/stream", json=body).text == response.text
    assert all("chat_context_metrics" not in m for m in caplog.messages)


def test_agent_logs_each_call_and_leaves_partial_usage_unknown(chat_client, monkeypatch, caplog):
    from agent import builder

    client, model, _ = chat_client

    @tool
    def lookup() -> str:
        """Return a local reference."""
        return TOOL_RESULT

    graph = create_agent(model=model, tools=[lookup], system_prompt="call lookup")
    monkeypatch.setattr(builder, "build_agent", lambda *_: graph)
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    response = client.post(
        "/api/chat/stream", json={"sid": "session", "question": QUESTION, "mode": "agent"},
    )
    assert "event: done\n" in response.text
    result = _read_metrics(caplog)
    first, second = result["model_calls"]
    assert first["tool_result_text_chars"] == 0
    assert second["tool_result_text_chars"] == len(TOOL_RESULT)
    assert result["calls_with_input_tokens"] == 1
    assert result["total_input_tokens"] is None


def test_vision_counts_image_without_its_content(chat_client, monkeypatch, caplog, tmp_path):
    client, _, chat = chat_client
    image = tmp_path / "test.png"
    image.touch()
    monkeypatch.setattr(chat, "_resolve_upload_path", lambda _: str(image))
    monkeypatch.setattr(chat, "_image_to_data_url", lambda _: "data:image/png;base64,c2VjcmV0")
    monkeypatch.setattr(chat.pipelines, "owner_of", lambda _: None)
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    response = client.post("/api/chat/stream", json={
        "sid": "session", "question": QUESTION, "mode": "llm",
        "attachments": [{"type": "image/png", "path": "test.png"}],
    })
    assert "event: done\n" in response.text
    result = _read_metrics(caplog)
    assert result["mode"] == "vision"
    assert result["model_calls"][0]["image_count"] == 1
    assert result["model_calls"][0]["turn_text_chars"] == len(QUESTION)
    assert not any("c2VjcmV0" in m for m in caplog.messages)
