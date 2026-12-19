"""A successful CLI exit does not guarantee the agent finished its turn."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest


def _reply(text: str, **meta: Any) -> tuple[int, str, str]:
    body = {"meta": meta, "payloads": [{"text": text}]}
    return 0, json.dumps(body), ""


@pytest.mark.parametrize(
    ("failed", "reason"),
    [
        (_reply("Request timed out", aborted=True, livenessState="blocked"), "aborted"),
        (_reply("Provider rejected the request", stopReason="error"), "error"),
        (_reply("Stopped", stopReason="aborted"), "aborted"),
        (_reply("TASK_COMPLETE", stopReason="length"), "length limit"),
        (_reply("```bash\nprintf partial\n```\nunfinished", stopReason="length"), "length limit"),
        (_reply("Context overflow", error={"kind": "context_overflow"}), "error"),
        (_reply("TASK_COMPLETE", aborted=True), "aborted"),
        (_reply("```bash\nprintf partial\n```", aborted=True), "aborted"),
        (_reply("Try again", error={"kind": "retry_limit", "message": "limit reached"}), "error"),
    ],
)
def test_failed_turn_stops_before_routing(
    runner: Any, failed: tuple[int, str, str], reason: str
) -> None:
    agent = runner.OpenClawExternalAgent()
    agent._profile_name = "failed-turn"
    first = _reply("```bash\nprintf ready\n```", agentMeta={"sessionId": "trial"})
    invoke = Mock(side_effect=[first, failed, _reply("TASK_COMPLETE")])
    agent._sync_run_openclaw = invoke
    execute = AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="ready"))
    context = SimpleNamespace()

    with pytest.raises(RuntimeError, match=reason):
        asyncio.run(agent.run("Read the report", SimpleNamespace(exec=execute), context))

    assert invoke.call_count == 2
    execute.assert_awaited_once_with("printf ready")
    assert context.metadata["iterations"] == 2
    assert context.metadata["exit_code"] != 0
    assert context.metadata["stdout"] == failed[1]
    assert reason in context.metadata["stderr"]
    assert len(context.metadata["harbor_executions"]) == 1


@pytest.mark.parametrize(
    "meta",
    [
        {"aborted": False, "error": None, "stopReason": "stop"},
        {"aborted": "false", "error": {}, "stopReason": []},
    ],
)
def test_warning_does_not_cancel_a_valid_turn(runner: Any, meta: dict[str, Any]) -> None:
    agent = runner.OpenClawExternalAgent()
    agent._profile_name = "with-warning"
    body = {
        "meta": meta,
        "payloads": [
            {"text": "Tool reported a warning", "isError": True},
            {"text": "```bash\nprintf ready\n```"},
        ],
    }
    agent._sync_run_openclaw = Mock(
        side_effect=[(0, json.dumps(body), ""), _reply("TASK_COMPLETE")]
    )
    execute = AsyncMock(return_value=SimpleNamespace(return_code=0))
    context = SimpleNamespace()
    asyncio.run(agent.run("Read the report", SimpleNamespace(exec=execute), context))
    execute.assert_awaited_once_with("printf ready")
    assert context.metadata["exit_code"] == 0


def test_failed_retry_keeps_session_and_diagnostics(runner: Any) -> None:
    agent = runner.OpenClawExternalAgent()
    agent._profile_name = "failed-retry"
    agent._collect_session_tokens = Mock(return_value=None)
    reply = _reply("Failed", stopReason="error", agentMeta={"sessionId": "trial"})
    agent._sync_run_openclaw = Mock(
        side_effect=[
            (-9, "", "no stdout for 1s (likely API hang)"),
            (0, "", reply[1]),
            (2, "", "unexpected extra call"),
        ]
    )
    execute = AsyncMock()
    context = SimpleNamespace()
    with pytest.raises(RuntimeError, match="turn error"):
        asyncio.run(agent.run("Read the report", SimpleNamespace(exec=execute), context))

    assert agent._sync_run_openclaw.call_count == 2
    assert agent._collect_session_tokens.call_args.args[-1] == "trial"
    assert context.metadata["stderr"].startswith(reply[1])
    assert context.metadata["openclaw"]["session_id"] == "trial"
    execute.assert_not_awaited()
