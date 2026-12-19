"""The Harbor job aggregator reads AgentContext fields separately from metadata."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest


def _reply(text: str, usage: object) -> tuple[int, str, str]:
    reply = {
        "meta": {"agentMeta": {"sessionId": "demo", "usage": usage}},
        "payloads": [{"text": text}],
    }
    return 0, json.dumps(reply), ""


def _run(
    runner: Any, first: object, last: object, retry: bool = False,
    *, last_call: object = None,
) -> Any:
    agent = runner.OpenClawExternalAgent()
    agent._profile_name = "usage"
    replies = [
        _reply("```bash\nprintf ready\n```", first),
        _reply("TASK_COMPLETE", last),
    ]
    if last_call is not None:
        data = json.loads(replies[0][1])
        data["meta"]["agentMeta"]["lastCallUsage"] = last_call
        replies[0] = (0, json.dumps(data), "")
    if retry:
        replies.insert(1, (-9, "", "no stdout for 1s (likely API hang)"))
    agent._sync_run_openclaw = Mock(side_effect=replies)
    execute = AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="ready"))
    context = SimpleNamespace(n_input_tokens=None, n_cache_tokens=None, n_output_tokens=None)
    asyncio.run(agent.run("Print ready", SimpleNamespace(exec=execute), context))
    assert context.metadata["iterations"] == 2
    execute.assert_awaited_once_with("printf ready")
    return context


@pytest.mark.parametrize("retry", [False, True])
def test_usage_without_session_file(runner: Any, retry: bool) -> None:
    ctx = _run(
        runner,
        {"input": 48, "cacheRead": 12, "output": 7, "total": 67},
        {"input": 100, "cacheRead": 20, "output": 3, "total": 123},
        retry,
    )
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (180, 32, 10)
    assert "session_tokens" not in ctx.metadata


def test_fully_cached_turn_can_omit_zero_input(runner: Any) -> None:
    ctx = _run(
        runner,
        {"cacheRead": 60, "output": 7, "total": 67},
        {"input": 100, "cacheRead": 20, "output": 3, "total": 123},
    )
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (180, 80, 10)


def test_cached_tool_calls_with_last_call_total(runner: Any) -> None:
    # Three calls in one OpenClaw 2026.4.14 turn read 60, 80 and 100 tokens
    # from cache and produced 7, 9 and 11 tokens. Only total is per-call.
    ctx = _run(
        runner,
        {"cacheRead": 240, "output": 27, "total": 111},
        {"input": 100, "cacheRead": 20, "output": 3, "total": 123},
        last_call={"input": 0, "cacheRead": 100, "cacheWrite": 0, "output": 11, "total": 111},
    )
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (360, 260, 30)


@pytest.mark.parametrize(
    "change",
    [
        {"input": 1, "cacheRead": 99},
        {"input": False},
        {"cacheRead": 101},
        {"output": 30, "cacheRead": 81},
        {"total": 110, "cacheRead": 99},
    ],
)
def test_inconsistent_last_call_cannot_explain_a_missing_input(
    runner: Any, change: dict[str, object],
) -> None:
    last = {"input": 0, "cacheRead": 100, "cacheWrite": 0, "output": 11, "total": 111}
    ctx = _run(
        runner,
        {"cacheRead": 240, "output": 27, "total": 111},
        {"input": 100, "cacheRead": 20, "output": 3},
        last_call={**last, **change},
    )
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (None, None, None)


@pytest.mark.parametrize(
    "last",
    [
        None,
        {"usageReport": {"state": "unavailable"}, "input": 0, "output": 0},
        {"input": True, "output": 3},
        {"input": -1, "output": 3},
        {"input": 8, "output": 0.5},
        {"input": 8, "cacheRead": "2", "output": 3},
        {"cacheRead": 20, "output": 3, "total": 123},
        {"output": 3},
    ],
)
def test_incomplete_trial_keeps_unknown_totals(runner: Any, last: object) -> None:
    ctx = _run(runner, {"input": 6, "output": 2}, last)
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (None, None, None)


def test_transcript_fallback_preserves_raw_counters(runner: Any, tmp_path: Path) -> None:
    agent = runner.OpenClawExternalAgent()
    file = tmp_path / "agents/main/sessions/demo.jsonl"
    file.parent.mkdir(parents=True)
    rows = [
        {"input": 48, "cacheRead": 12, "cacheWrite": 6, "output": 7, "totalTokens": 73},
        {"input": 99, "cacheRead": 99, "output": False, "totalTokens": 198},
        {"input": 100, "cacheRead": 20, "output": 3, "totalTokens": 123},
    ]
    file.write_text(
        "".join(json.dumps({"type": "message", "message": {"usage": r}}) + "\n" for r in rows)
    )
    report = agent._collect_session_tokens(str(tmp_path), "main", "demo")
    ctx = SimpleNamespace()
    agent._populate_context(ctx, {"session_tokens": report})
    assert ctx.metadata["session_tokens"]["total_tokens"] == 158
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (180, 32, 10)


def test_transcript_and_cli_are_not_added_together(runner: Any, monkeypatch: Any) -> None:
    report = {"total_input": 6, "total_output": 3, "total_cache_read": 2, "num_rounds": 2}
    monkeypatch.setattr(
        runner.OpenClawExternalAgent, "_collect_session_tokens", Mock(return_value=report)
    )
    ctx = _run(runner, {"input": 4, "output": 1}, {"input": 2, "output": 2})
    assert ctx.metadata["session_tokens"] == report
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (6, 0, 3)


def test_two_model_calls_cannot_fill_a_missing_turn(runner: Any, monkeypatch: Any) -> None:
    report = {"total_input": 9, "total_output": 2, "total_cache_read": 1, "num_rounds": 2}
    monkeypatch.setattr(
        runner.OpenClawExternalAgent, "_collect_session_tokens", Mock(return_value=report)
    )
    ctx = _run(runner, {"input": 9, "output": 2}, None)
    assert ctx.metadata["session_tokens"] == report
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (None, None, None)


@pytest.mark.parametrize("with_cli", [False, True])
@pytest.mark.parametrize(
    ("role", "reason", "complete"),
    [("assistant", "toolUse", False), ("assistant", "stop", False), ("toolResult", "stop", True)],
)
def test_unmetered_call_does_not_turn_subtotals_into_job_totals(
    runner: Any, tmp_path: Path, with_cli: bool, role: str, reason: str, complete: bool,
) -> None:
    agent = runner.OpenClawExternalAgent()
    file = tmp_path / "agents/main/sessions/demo.jsonl"
    file.parent.mkdir(parents=True)
    replies = [
        {"role": "assistant", "usage": {"input": 48, "cacheRead": 12, "output": 7, "totalTokens": 67}},
        {"role": role, "stopReason": reason, "usage": {"input": 0, "output": 0, "totalTokens": 0}},
        {"role": "assistant", "usage": {"input": 83, "cacheRead": 17, "output": 11, "totalTokens": 111}},
    ]
    file.write_text("".join(json.dumps({"type": "message", "message": m}) + "\n" for m in replies))
    report = agent._collect_session_tokens(str(tmp_path), "main", "demo")
    assert (report["num_rounds"], report["total_tokens"], report["total_cache_read"]) == (2, 149, 29)
    result = {"session_tokens": report}
    if with_cli:
        result["turn_tokens"] = (131, 29, 18)
    ctx = SimpleNamespace(n_input_tokens=None, n_cache_tokens=None, n_output_tokens=None)
    agent._populate_context(ctx, result)
    assert ctx.metadata["session_tokens"] == report
    expected = (160, 29, 18) if complete else (None, None, None)
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == expected


def test_bad_cache_count_keeps_session_details(runner: Any, tmp_path: Path) -> None:
    agent = runner.OpenClawExternalAgent()
    file = tmp_path / "agents/main/sessions/demo.jsonl"
    file.parent.mkdir(parents=True)
    usage = {"input": 12, "output": 2, "cacheRead": True, "totalTokens": 14}
    file.write_text(json.dumps({"type": "message", "message": {"usage": usage}}))
    report = agent._collect_session_tokens(str(tmp_path), "main", "demo")
    ctx = SimpleNamespace(n_input_tokens=None, n_cache_tokens=None, n_output_tokens=None)
    agent._populate_context(ctx, {"session_tokens": report})
    assert ctx.metadata["session_tokens"]["total_tokens"] == 14
    assert report["total_cache_read"] is None
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (None, None, None)
