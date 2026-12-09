"""Swap builders while replaying the same campus model and tool messages."""

import argparse
import asyncio
import json
from importlib.metadata import version
from statistics import median
from time import perf_counter

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import Field


class CampusModel(GenericFakeChatModel):
    model_name: str = "agenthub-experiment:campus"
    visible_tools: set[str] = Field(default_factory=set)

    def bind_tools(self, tools, **kwargs):
        self.visible_tools.update(item.name for item in tools)
        return self


def tool_request(call_id: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": "campus_lookup", "args": args, "id": call_id},
    ])


def replay(scenario: str) -> tuple[list[AIMessage], list[str], bool]:
    if scenario == "direct":
        return [AIMessage(content="直接回答")], [], False
    if scenario == "single":
        requests = [tool_request("one", {"query": "json"}), AIMessage(content="单次工具")]
        return requests, ["json"], False
    if scenario == "two":
        return [
            tool_request("one", {"query": "ACF"}),
            tool_request("two", {"query": "PACF"}),
            AIMessage(content="两次工具"),
        ], ["ACF", "PACF"], False
    return [tool_request("one", {}), AIMessage(content="参数缺失")], [], True


async def exercise(builder, scenario: str) -> dict:
    replay_messages, expected_queries, expects_error = replay(scenario)
    contexts = []

    @tool
    def campus_lookup(query: str, config: RunnableConfig) -> str:
        """Read one test course fact."""
        scope = config["configurable"]
        contexts.append((scope["owner_id"], scope["kb_id"], query))
        return f"课程资料 {query}"

    model = CampusModel(messages=iter(replay_messages), disable_streaming=True)
    start = perf_counter()
    graph = builder(model=model, tools=[campus_lookup], system_prompt="校园问答测试")
    build_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    finals = []
    answers = []
    observations = []
    async for event_type, payload in graph.astream(
        {"messages": [HumanMessage(content="请处理当前课程问题")]},
        config={"recursion_limit": 10, "configurable": {
            "thread_id": "test-session", "owner_id": "test-owner", "kb_id": "test-kb",
        }},
        stream_mode=["updates", "messages"],
    ):
        if event_type == "messages":
            chunk, _ = payload
            if isinstance(chunk, AIMessage) and chunk.content:
                finals.append(chunk.content)
        if event_type == "updates":
            for update in payload.values():
                if isinstance(update, dict):
                    for msg in update.get("messages", []):
                        if isinstance(msg, ToolMessage):
                            observations.append(msg)
                        if isinstance(msg, AIMessage) and not msg.tool_calls:
                            answers.append(msg.content)
    stream_ms = (perf_counter() - start) * 1000
    expected_observations = len(expected_queries) + int(expects_error)
    assert contexts == [("test-owner", "test-kb", q) for q in expected_queries], contexts
    assert len(observations) == expected_observations, observations
    assert any(msg.status == "error" for msg in observations) == expects_error, observations
    assert answers[-1:] == [replay_messages[-1].content], answers
    assert finals[-1:] == [replay_messages[-1].content], finals
    return {
        "build_ms": build_ms,
        "stream_ms": stream_ms,
        "visible_tools": sorted(model.visible_tools),
        "tool_executions": len(contexts),
    }


async def run(builder, trials: int) -> dict:
    result = {}
    for scenario in ("direct", "single", "two", "invalid"):
        runs = [await exercise(builder, scenario) for _ in range(trials)]
        result[scenario] = {
            "passed": len(runs),
            "build_median_ms": round(median(row["build_ms"] for row in runs), 2),
            "stream_median_ms": round(median(row["stream_ms"] for row in runs), 2),
            "visible_tools": runs[-1]["visible_tools"],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--builder", choices=("langchain", "deepagents", "deepagents-restricted"),
        default="langchain",
    )
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    builder = create_agent
    packages = {name: version(name) for name in ("langchain", "langgraph")}
    if args.builder.startswith("deepagents"):
        from deepagents import create_deep_agent

        builder = create_deep_agent
        packages["deepagents"] = version("deepagents")
    if args.builder == "deepagents-restricted":
        from deepagents import HarnessProfile, register_harness_profile
        from deepagents.profiles import GeneralPurposeSubagentProfile

        register_harness_profile(
            "agenthub-experiment:campus",
            HarnessProfile(
                excluded_tools=frozenset({
                    "ls", "read_file", "write_file", "edit_file", "glob", "grep",
                    "delete", "execute",
                }),
                general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
            ),
        )
    results = asyncio.run(run(builder, args.trials))
    if args.builder == "deepagents-restricted":
        assert all(row["visible_tools"] == ["campus_lookup"] for row in results.values()), results
    print(json.dumps({
        "builder": args.builder,
        "packages": packages,
        "trials_per_case": args.trials,
        "results": results,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
