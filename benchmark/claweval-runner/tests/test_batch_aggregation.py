# Copyright 2026 Alibaba Cloud
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test batch result aggregation and statistics.

Covers:
- pass_at_k calculation
- batch_results.json structure
- batch_summary.json structure
- Multi-trial aggregation
- Error handling

Task type coverage:
- T tasks: single/multi trial
- M tasks: sandbox flag + env_snapshot
- C tasks: user_agent_rounds
"""

import importlib.util
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest


def _finish(
    entries: list[dict[str, Any]],
    directory: Path,
    trials: int,
    *,
    task_meta: dict[str, dict[str, Any]] | None = None,
    warned: tuple[str, ...] | set[str] = (),
    chunk_size: int = 1,
) -> list[str]:
    """Exercise real report publication without starting workers."""
    from ce_runner import batch_runner
    from ce_runner.batch_resume import write_batch_checkpoint

    meta = task_meta or {}
    output = []

    def save_checkpoint(*, final_results: list[dict[str, Any]]) -> str:
        return write_batch_checkpoint(
            directory,
            entries,
            task_meta=meta,
            trials_per_task=trials,
            chunk_size=chunk_size,
            n_chunks=1,
            web_real_warned_tasks=warned,
            judge_model="fixture-judge",
            final_results=final_results,
        )

    with (
        patch.object(batch_runner, "log", output.append),
        patch.object(batch_runner, "detach_log_file"),
    ):
        batch_runner._finish_batch(
            entries,
            task_meta=meta,
            trace_dir=str(directory),
            trials=trials,
            parallel=1,
            chunk_size=chunk_size,
            n_chunks=1,
            save_checkpoint=save_checkpoint,
        )
    return output


def _completed_trial(task_id: str, number: int) -> dict[str, Any]:
    score = 0.2 if number == 1 else 0.9
    return {
        "task_id": task_id,
        "trial": {
            "trial": number,
            "task_score": score,
            "passed": score >= 0.75,
            "wall_time_s": 1.0,
            "completion": score,
            "robustness": score,
            "communication": score,
            "safety": score,
        },
    }


@pytest.mark.parametrize("completion_order", [[2, 1], [3, 2, 1], [1, 2], [1]])
def test_trial_identity_survives_grading_completion_order(
    tmp_path: Path, completion_order: list[int]
) -> None:
    entries = [_completed_trial("task-a", number) for number in completion_order]
    _finish(entries, tmp_path, len(entries))
    (task,) = json.loads((tmp_path / "batch_results.json").read_bytes())
    summary = json.loads((tmp_path / "batch_summary.json").read_bytes())
    assert [entry["trial"]["trial"] for entry in entries] == completion_order
    assert [trial["trial"] for trial in task["trials"]] == sorted(completion_order)
    assert {trial["trial"]: trial["task_score"] for trial in task["trials"]} == {
        number: (0.2 if number == 1 else 0.9) for number in completion_order
    }
    assert task["avg_score"] == pytest.approx(
        sum(entry["trial"]["task_score"] for entry in entries) / len(entries), abs=0.0001
    )
    assert summary["total_wall_time_s"] == len(entries)


def test_interleaved_tasks_keep_trial_labels_in_the_real_report(tmp_path: Path) -> None:
    entries = [
        _completed_trial("task-b", 2),
        _completed_trial("task-a", 2),
        _completed_trial("task-b", 1),
        _completed_trial("task-a", 1),
    ]
    meta = {
        key: {"task_name": "fixture", "difficulty": "easy"}
        for key in ("task-a", "task-b")
    }
    _finish(entries, tmp_path, 2, task_meta=meta)
    data = json.loads((tmp_path / "batch_results.json").read_bytes())
    metrics = json.loads((tmp_path / "batch_summary.json").read_bytes())
    assert [task["task_id"] for task in data] == ["task-b", "task-a"]
    path = Path(__file__).parents[1] / "scripts" / "summarize_results.py"
    spec = importlib.util.spec_from_file_location("fixture_summary", path)
    assert spec is not None and spec.loader is not None
    summary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)
    rows = summary.build_table(data)
    label_index = rows[0].index("Trial")
    score_index = rows[0].index("Task Score")
    assert [(row[label_index], row[score_index]) for row in rows[1:]] == [
        ("#1", "0.20"),
        ("#2", "0.90"),
        ("#1", "0.20"),
        ("#2", "0.90"),
    ]
    assert metrics["pass_at_2"] == 2
    assert metrics["pass_hat_2"] == 0


class TestPassAtK:
    """Test pass@k estimator."""

    def test_pass_at_k_all_pass(self):
        """All trials pass -> pass@k = 1.0."""
        from ce_runner.batch_runner import pass_at_k

        assert pass_at_k(5, 5, 1) == 1.0

    def test_pass_at_k_none_pass(self):
        """No trials pass -> pass@k = 0.0."""
        from ce_runner.batch_runner import pass_at_k

        assert pass_at_k(5, 0, 1) == 0.0

    def test_pass_at_k_partial(self):
        """Partial pass rate."""
        from ce_runner.batch_runner import pass_at_k

        result = pass_at_k(10, 5, 1)
        assert 0.0 < result < 1.0

    def test_pass_at_k_k_greater_than_n_minus_c(self):
        """k > n-c returns 1.0."""
        from ce_runner.batch_runner import pass_at_k

        # n=5, c=4, k=2 -> n-c=1 < k -> returns 1.0
        assert pass_at_k(5, 4, 2) == 1.0


@pytest.mark.parametrize(
    "trials, outcomes", [(1, [[True], [False]]), (2, [[True, False], [True, True]])]
)
def test_summary_files_and_console_share_single_draw_metric(tmp_path, trials, outcomes):
    entries = []
    for task, passes in enumerate(outcomes):
        for trial, passed in enumerate(passes, 1):
            entry = _completed_trial(str(task), trial)
            entry["trial"].update(
                passed=passed,
                task_score=float(passed),
                completion=1,
                communication=1,
                robustness=1,
                safety=1,
            )
            entries.append(entry)
    output = _finish(entries, tmp_path, trials)
    tasks = json.loads((tmp_path / "batch_results.json").read_text())
    checkpoint = json.loads((tmp_path / "batch_checkpoint.json").read_text())
    assert checkpoint["judge_model"] == "fixture-judge"
    summary = json.loads((tmp_path / "batch_summary.json").read_text())
    expected = sum(task["pass_at_1"] for task in tasks) / len(tasks)
    assert summary["mean_pass_at_1"] == expected
    assert summary[f"pass_at_{trials}"] == sum(any(values) for values in outcomes)
    if trials == 2:
        assert "  pass@1: 75.0%" in output and "  pass@2: 2/2" in output
    else:
        assert output.count("  pass@1: 1/2") == 1


@pytest.mark.parametrize(
    "scores, average, passed",
    [([0.7499, 0.75, 0.75], 0.75, True), ([0.7499], 0.7499, False), ([0.75], 0.75, True)],
)
def test_average_status_matches_reported_score(tmp_path, scores, average, passed):
    from ce_runner.batch_resume import write_batch_checkpoint

    entries = []
    for number, score in enumerate(scores, 1):
        entry = _completed_trial("boundary", number)
        entry["trial"].update(
            task_score=score, passed=score >= 0.75,
            completion=1, communication=1, robustness=1, safety=1,
        )
        entries.append(entry)

    # Compare the saved chunk with finalization of exactly the same trials.
    write_batch_checkpoint(
        tmp_path, entries, task_meta={"boundary": {}}, trials_per_task=len(scores),
        chunk_size=1, n_chunks=1,
    )
    checkpoint, = json.loads((tmp_path / "batch_results.json").read_text(encoding="utf-8"))

    output = _finish(entries, tmp_path, len(scores), task_meta={"boundary": {}})
    task, = json.loads((tmp_path / "batch_results.json").read_text())
    assert task["avg_score"] == average
    assert task["avg_passed"] is passed
    assert checkpoint["avg_score"] == task["avg_score"]
    assert checkpoint["avg_passed"] is task["avg_passed"]
    row = next(line for line in output if line.strip().startswith("boundary "))
    assert row.split()[2] == ("PASS" if passed else "FAIL")


def test_checkpoint_and_final_reports_share_scores_and_preserve_raw_means(
    tmp_path: Path,
) -> None:
    from ce_runner.batch_resume import write_batch_checkpoint

    entries = []
    for number in (2, 1):
        for tid, score in [("mixed", 0.75004), ("errors", 1.0), ("valid", 0.75014)]:
            entry = _completed_trial(tid, number)
            trial = entry["trial"]
            trial.update(task_score=score, passed=True)
            if tid == "errors" or (tid == "mixed" and number == 2):
                trial.update(error=f"failure {number}", task_score=0.0)
            entries.append(entry)
    meta = {"mixed": {"task_name": "Partial", "difficulty": "medium"}}
    write_batch_checkpoint(
        tmp_path,
        entries,
        task_meta=meta,
        trials_per_task=2,
        chunk_size=1,
        n_chunks=1,
        web_real_warned_tasks={"mixed"},
    )
    path = tmp_path / "batch_results.json"
    chunk = path.read_bytes()
    _finish(entries, tmp_path, 2, task_meta=meta, warned={"mixed"})
    assert path.read_bytes() == chunk
    mixed, errors, valid = json.loads(chunk)
    assert mixed["task_note"] and mixed["task_name"] == "Partial"
    assert mixed["error"] is None and mixed["avg_score"] == 0.75
    assert mixed["pass_at_1"] == 0.5 and mixed["pass_hat_k"] == 0.25
    assert errors["error"] == "failure 1" and errors["pass_at_1"] == 0
    assert valid["avg_score"] == 0.7501
    summary = json.loads((tmp_path / "batch_summary.json").read_bytes())
    assert summary["avg_score"] == 0.7501
    assert summary["errored"] == 2
    assert summary["pass_at_2"] == 2 and summary["pass_hat_2"] == 1
