"""Exercise trial model selection when OpenClaw rejects the CLI flag."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest


MODEL = "local/selected"
UNSUPPORTED = (1, "", "error: unknown option '--model'\n")


def reply(text: str) -> tuple[int, str, str]:
    return 0, json.dumps({
        "meta": {"agentMeta": {"sessionId": "trial-id"}},
        "payloads": [{"text": text}],
    }), ""


@pytest.mark.parametrize(
    ("configured_id", "selector", "configured", "expected"),
    [
        ("worker", "worker", "local/old", MODEL),
        ("qa-bot", "QA.Bot", "local/old", MODEL),
        ("QA...Bot", "qa-bot", "local/old", MODEL),
        ("qa-bot", "qa-bot", None, None),
        (
            "QA.Bot", "qa-bot",
            {"primary": "local/old", "fallbacks": ["local/backup"]},
            {"primary": MODEL, "fallbacks": ["local/backup"]},
        ),
    ],
)
def test_unsupported_flag_uses_profile_for_the_whole_trial(
    runner: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    configured_id: str, selector: str, configured: Any, expected: Any,
) -> None:
    monkeypatch.setenv("OPENCLAW_AGENT_ID", selector)
    monkeypatch.setenv("OPENCLAW_MAX_ITERATIONS", "2")
    host = tmp_path / ".openclaw" / "openclaw.json"
    host.parent.mkdir()
    entries = [
        {"id": "qa-bot-", "model": "local/other"},
        {"id": "qa_bot", "model": "local/other"},
        {"id": configured_id},
    ]
    if configured is None:
        # The first match inherits the default. Leave later matches alone.
        entries.append({"id": "QA-BOT", "model": "local/other"})
    else:
        entries[-1]["model"] = configured
    original = json.dumps({"agents": {"list": entries}})
    host.write_text(original, encoding="utf-8")
    agent = runner.OpenClawExternalAgent(logs_dir=tmp_path / "logs", model_name=MODEL)
    agent._profile_name = "check"
    agent._harbor_container_id = "task-container"
    invoke = Mock(side_effect=[
        UNSUPPORTED, reply("```bash\nprintf done\n```"), reply("TASK_COMPLETE"),
    ])
    monkeypatch.setattr(agent, "_sync_run_openclaw", invoke)
    execute = AsyncMock(
        return_value=SimpleNamespace(return_code=0, stdout="done", stderr="")
    )
    context = SimpleNamespace()
    asyncio.run(agent.run("Print done", SimpleNamespace(exec=execute), context))

    first, retry, followup = [call.args[0] for call in invoke.call_args_list]
    pos = first.index("--model")
    assert first[pos + 1] == MODEL
    assert retry == first[:pos] + first[pos + 2:]
    assert "--model" not in followup
    assert followup[followup.index("--session-id") + 1] == "trial-id"
    assert context.metadata["iterations"] == 2
    execute.assert_awaited_once_with("printf done")
    profile = tmp_path / ".openclaw-check" / "openclaw.json"
    agents = json.loads(profile.read_text(encoding="utf-8"))["agents"]
    if expected is not None:
        entries[-1]["model"] = expected
    assert agents["list"] == entries
    assert agents["defaults"]["model"]["primary"] == MODEL
    assert host.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    ("requested", "results"),
    [
        (None, [UNSUPPORTED]),
        (MODEL, [(2, "", UNSUPPORTED[2])]),
        (MODEL, [(1, "{}", UNSUPPORTED[2])]),
        (MODEL, [(1, "", "error: unknown option '--thinking'")]),
        (MODEL, [(1, "", "provider error\n" + UNSUPPORTED[2])]),
        (MODEL, [reply("still working"), UNSUPPORTED]),
        (MODEL, [UNSUPPORTED, (1, "", "profile failed")]),
        (MODEL, [UNSUPPORTED, UNSUPPORTED]),
    ],
)
def test_no_replay_after_a_real_turn_or_another_error(
    runner: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    requested: str | None, results: list[tuple[int, str, str]],
) -> None:
    agent = runner.OpenClawExternalAgent(logs_dir=tmp_path / "logs", model_name=requested)
    agent._profile_name = "check"
    agent._harbor_container_id = "task-container"
    invoke = Mock(side_effect=results)
    monkeypatch.setattr(agent, "_sync_run_openclaw", invoke)
    execute = AsyncMock()
    context = SimpleNamespace()
    with pytest.raises(RuntimeError, match="OpenClaw execution failed"):
        asyncio.run(agent.run("Print done", SimpleNamespace(exec=execute), context))

    assert invoke.call_count == len(results)
    assert context.metadata["stderr"] == results[-1][2]
    execute.assert_not_awaited()
