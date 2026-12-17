"""Exercise the CLI and the host's own diagnostic stream in a C locale."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("operation", ["rollback", "checkpoint", "description"])
def test_utf8_cli_with_ascii_host(tmp_path: Path, operation: str) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    cli = tmp_path / "ws-ckpt"
    cli.write_text(
        "#!/bin/sh\n"
        'echo "$1" >> calls\n'
        'printf "%s\\n" "$@" >> argv\n'
        'if [ "$FAIL" = yes ]; then echo "操作失败" >&2; exit 1; fi\n'
        'echo "✓ $1"\n',
        encoding="utf-8",
    )
    cli.chmod(0o755)

    # Start a fresh interpreter so the C locale applies to both subprocess
    # pipes and hook output, independent of the test runner's UTF-8 mode.
    program = """
import json
import os
import sys

import hermes
from hermes.tools import handle_ws_ckpt_checkpoint, handle_ws_ckpt_rollback

manager = hermes.get_manager()
manager.set_workspace(os.path.abspath("work"))
manager.set_auto_checkpoint(True)
if sys.argv[1] == "rollback":
    reply = json.loads(handle_ws_ckpt_rollback({"target": "prev"}, session_id="A"))
    assert reply == {"success": True, "output": "✓ rollback"}, reply
    hermes._on_session_end(session_id="A")
    os.environ["FAIL"] = "yes"
    failed = json.loads(handle_ws_ckpt_rollback({"target": "prev"}, session_id="B"))
    assert not failed["success"] and "操作失败" in failed["error"], failed
    hermes._on_session_end(session_id="B")
elif sys.argv[1] == "description":
    reply = handle_ws_ckpt_checkpoint({"id": "manual", "message": "- 保存"})
    assert json.loads(reply)["success"], reply
    hermes._on_pre_llm_call(session_id="B", user_message="记录修改")
    hermes._on_session_end(session_id="B")
else:
    assert manager.create_checkpoint("manual").success
    hermes._on_session_start(session_id="A")
    hermes._on_session_end(session_id="A")
"""
    # Keep the -c argument ASCII even with an ASCII filesystem encoding.
    program = program.encode("ascii", "backslashreplace").decode("ascii")
    result = subprocess.run(
        [sys.executable, "-c", program, operation],
        cwd=tmp_path,
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "PATH": str(tmp_path),
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "PYTHONCOERCECLOCALE": "0",
            "PYTHONUTF8": "0",
            "PYTHONIOENCODING": "ascii:strict",
            "LC_ALL": "C",
            "FAIL": "no",
        },
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text(encoding="ascii").splitlines()
    if operation == "rollback":
        assert calls == ["rollback", "rollback", "checkpoint"]
        assert b"snapshot failed" in result.stdout
    elif operation == "description":
        assert calls == ["checkpoint", "checkpoint"]
        args = (tmp_path / "argv").read_text(encoding="utf-8").splitlines()
        assert "--message=- 保存" in args
        assert args[args.index("--message") + 1] == "记录修改"
    else:
        assert calls == ["checkpoint", "init", "checkpoint", "checkpoint"]
        assert result.stdout.count(b"snapshot saved") == 2
