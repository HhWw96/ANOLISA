"""Exercise the complete feedback argument sent to the next OpenClaw turn."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest


@pytest.mark.parametrize(
    ("count", "char", "oversize", "long_command"),
    [
        (55, "a", False, False),
        (64, "a", True, False),
        (22, "页", True, False),
        (17, "🟢", True, False),
        (55, "a", True, True),
    ],
)
def test_batch_feedback_fits_one_argument(
    runner: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    char: str,
    oversize: bool,
    long_command: bool,
) -> None:
    agent = runner.OpenClawExternalAgent(logs_dir=tmp_path / "logs")
    agent._profile_name = "batch"
    agent._harbor_container_id = "trial"
    commands = [f"cat /app/report-{i:02d}.txt" for i in range(count)]
    if long_command:
        commands[0] = "printf start" + "x" * 50000 + "finish"
    replies = iter(
        ["\n".join(f"```bash\n{cmd}\n```" for cmd in commands), "TASK_COMPLETE"]
    )
    prompts = []

    def invoke(argv: list[str], extra_env: dict[str, str]) -> tuple[int, str, str]:
        prompts.append(argv[argv.index("--message") + 1])
        return 0, json.dumps({"payloads": [{"text": next(replies)}]}), ""

    monkeypatch.setattr(agent, "_sync_run_openclaw", invoke)
    output = char * 2000
    execute = AsyncMock(
        side_effect=[
            SimpleNamespace(return_code=i, stdout=output, stderr=f"error-{i}")
            for i in range(count)
        ]
    )
    context = SimpleNamespace()
    asyncio.run(agent.run("Collect reports", SimpleNamespace(exec=execute), context))

    feedback = prompts[1]
    assert len(feedback.encode()) < 128 * 1024
    assert feedback.endswith("or say TASK_COMPLETE if done.")
    assert ("[truncated]" in feedback) == oversize
    assert "\ufffd" not in feedback
    for i, command in enumerate(commands):
        if long_command and i == 0:
            assert "Command: printf start" in feedback
            assert "finish\nExit code: 0\n" in feedback
        else:
            assert f"Command: {command}\nExit code: {i}\n" in feedback
        assert f"Errors:\nerror-{i}" in feedback
    if not oversize or long_command:
        assert feedback.count(output) == count
    assert execute.await_count == count
    records = context.metadata["harbor_executions"]
    assert [r["command"] for r in records] == commands
    assert [r["stdout"] for r in records] == [output] * count


def test_followup_reserves_the_terminator(runner: Any, tmp_path: Path) -> None:
    agent = runner.OpenClawExternalAgent(logs_dir=tmp_path / "logs")
    result = {"command": "", "returncode": 0, "stdout": "", "stderr": ""}
    overhead = len(agent._build_followup_instruction([result]).encode())
    result["command"] = "a" * (131071 - overhead)
    exact = agent._build_followup_instruction([result])
    assert len(exact.encode()) == 131071
    assert "[truncated]" not in exact
    result["command"] += "b"
    over = agent._build_followup_instruction([result])
    assert len(over.encode()) <= 131071
    assert "[truncated]" in over


def test_command_labels_alone_exceed_budget(runner: Any, tmp_path: Path) -> None:
    agent = runner.OpenClawExternalAgent(logs_dir=tmp_path / "logs")
    results = [
        {"command": f"echo {i}", "returncode": 0, "stdout": "页", "stderr": ""}
        for i in range(3000)
    ]
    feedback = agent._build_followup_instruction(results)
    assert len(feedback.encode()) <= 131071
    assert "Command: echo 0\n" in feedback
    assert "[truncated]" in feedback
    assert "Command: echo 2999\n" in feedback
    assert feedback.endswith("or say TASK_COMPLETE if done.")
