"""Tests for parallel_io module - lock-free parallel file I/O utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from final.evaluation.parallel_io import (
    HasToDict,
    append_to_task_file,
    cleanup_all_task_files,
    cleanup_task_files,
    get_task_temp_path,
    merge_task_files,
)


@dataclass
class MockResult:
    """Mock result object for testing."""

    value: int
    name: str

    def to_dict(self) -> dict:
        return {"value": self.value, "name": self.name}


class TestGetTaskTempPath:
    """Tests for get_task_temp_path function."""

    def test_simple_path(self, tmp_path: Path) -> None:
        """Test temp path generation for simple file."""
        output = tmp_path / "results.jsonl"
        assert get_task_temp_path(output, 0) == tmp_path / "results.jsonl.task0.tmp"
        assert get_task_temp_path(output, 42) == tmp_path / "results.jsonl.task42.tmp"

    def test_nested_path(self, tmp_path: Path) -> None:
        """Test temp path generation preserves directory structure."""
        output = tmp_path / "subdir" / "output.jsonl"
        result = get_task_temp_path(output, 5)
        assert result == tmp_path / "subdir" / "output.jsonl.task5.tmp"

    def test_different_extension(self, tmp_path: Path) -> None:
        """Test temp path works with different extensions."""
        output = tmp_path / "results.json"
        assert get_task_temp_path(output, 0) == tmp_path / "results.json.task0.tmp"

    def test_with_run_id(self, tmp_path: Path) -> None:
        """Test temp path generation includes run_id namespace."""
        output = tmp_path / "results.jsonl"
        assert (
            get_task_temp_path(output, 0, run_id="abc")
            == tmp_path / "results.jsonl.runabc.task0.tmp"
        )


class TestAppendToTaskFile:
    """Tests for append_to_task_file function."""

    def test_creates_file(self, tmp_path: Path) -> None:
        """Test that append creates the temp file."""
        output = tmp_path / "results.jsonl"
        result = MockResult(value=1, name="test")

        append_to_task_file(result, output, task_id=0)

        tmp_file = get_task_temp_path(output, 0)
        assert tmp_file.exists()
        content = tmp_file.read_text()
        assert json.loads(content.strip()) == {"value": 1, "name": "test"}

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        """Test that append creates parent directories."""
        output = tmp_path / "deep" / "nested" / "dir" / "results.jsonl"
        result = MockResult(value=1, name="test")

        append_to_task_file(result, output, task_id=0)

        tmp_file = get_task_temp_path(output, 0)
        assert tmp_file.exists()

    def test_appends_multiple(self, tmp_path: Path) -> None:
        """Test that multiple appends work correctly."""
        output = tmp_path / "results.jsonl"

        append_to_task_file(MockResult(value=1, name="first"), output, task_id=0)
        append_to_task_file(MockResult(value=2, name="second"), output, task_id=0)

        tmp_file = get_task_temp_path(output, 0)
        lines = tmp_file.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0]) == {"value": 1, "name": "first"}
        assert json.loads(lines[1]) == {"value": 2, "name": "second"}

    def test_different_tasks_different_files(self, tmp_path: Path) -> None:
        """Test that different task_ids write to different files."""
        output = tmp_path / "results.jsonl"

        append_to_task_file(MockResult(value=1, name="task0"), output, task_id=0)
        append_to_task_file(MockResult(value=2, name="task1"), output, task_id=1)

        tmp0 = get_task_temp_path(output, 0)
        tmp1 = get_task_temp_path(output, 1)

        assert tmp0.exists()
        assert tmp1.exists()
        assert json.loads(tmp0.read_text().strip())["name"] == "task0"
        assert json.loads(tmp1.read_text().strip())["name"] == "task1"

    def test_run_id_namespaces_files(self, tmp_path: Path) -> None:
        """Test that run_id writes to a separate temp file namespace."""
        output = tmp_path / "results.jsonl"

        append_to_task_file(MockResult(value=1, name="legacy"), output, task_id=0)
        append_to_task_file(
            MockResult(value=2, name="namespaced"), output, task_id=0, run_id="abc"
        )

        legacy_path = get_task_temp_path(output, 0)
        namespaced_path = get_task_temp_path(output, 0, run_id="abc")
        assert legacy_path.exists()
        assert namespaced_path.exists()
        assert json.loads(legacy_path.read_text().strip())["name"] == "legacy"
        assert json.loads(namespaced_path.read_text().strip())["name"] == "namespaced"


class TestMergeTaskFiles:
    """Tests for merge_task_files function."""

    def test_merge_single_task(self, tmp_path: Path) -> None:
        """Test merging a single task file."""
        output = tmp_path / "results.jsonl"
        append_to_task_file(MockResult(value=1, name="test"), output, task_id=0)

        lines = merge_task_files(output, n_tasks=1)

        assert lines == 1
        assert output.exists()
        content = json.loads(output.read_text().strip())
        assert content == {"value": 1, "name": "test"}

    def test_merge_multiple_tasks(self, tmp_path: Path) -> None:
        """Test merging multiple task files in order."""
        output = tmp_path / "results.jsonl"

        # Create temp files for 3 tasks
        for i in range(3):
            append_to_task_file(MockResult(value=i, name=f"task{i}"), output, task_id=i)

        lines = merge_task_files(output, n_tasks=3)

        assert lines == 3
        results = [json.loads(line) for line in output.read_text().strip().split("\n")]
        assert [r["value"] for r in results] == [0, 1, 2]

    def test_merge_with_run_id(self, tmp_path: Path) -> None:
        """Test merging run-namespaced temp files."""
        output = tmp_path / "results.jsonl"

        append_to_task_file(MockResult(value=0, name="a"), output, task_id=0, run_id="abc")
        append_to_task_file(MockResult(value=1, name="b"), output, task_id=1, run_id="abc")

        lines = merge_task_files(output, n_tasks=2, run_id="abc")

        assert lines == 2
        results = [json.loads(line) for line in output.read_text().strip().split("\n")]
        assert [r["name"] for r in results] == ["a", "b"]

    def test_merge_preserves_order(self, tmp_path: Path) -> None:
        """Test that merge preserves task order even if created out of order."""
        output = tmp_path / "results.jsonl"

        # Create files in reverse order
        append_to_task_file(MockResult(value=2, name="last"), output, task_id=2)
        append_to_task_file(MockResult(value=0, name="first"), output, task_id=0)
        append_to_task_file(MockResult(value=1, name="middle"), output, task_id=1)

        merge_task_files(output, n_tasks=3)

        results = [json.loads(line) for line in output.read_text().strip().split("\n")]
        # Should be in task_id order: 0, 1, 2
        assert [r["value"] for r in results] == [0, 1, 2]

    def test_merge_cleanup_removes_temp_files(self, tmp_path: Path) -> None:
        """Test that cleanup=True removes temp files."""
        output = tmp_path / "results.jsonl"
        append_to_task_file(MockResult(value=1, name="test"), output, task_id=0)

        tmp_file = get_task_temp_path(output, 0)
        assert tmp_file.exists()

        merge_task_files(output, n_tasks=1, cleanup=True)

        assert not tmp_file.exists()

    def test_merge_no_cleanup_keeps_temp_files(self, tmp_path: Path) -> None:
        """Test that cleanup=False keeps temp files."""
        output = tmp_path / "results.jsonl"
        append_to_task_file(MockResult(value=1, name="test"), output, task_id=0)

        merge_task_files(output, n_tasks=1, cleanup=False)

        tmp_file = get_task_temp_path(output, 0)
        assert tmp_file.exists()

    def test_merge_handles_missing_tasks(self, tmp_path: Path) -> None:
        """Test that merge handles gaps in task_ids gracefully."""
        output = tmp_path / "results.jsonl"

        # Only create tasks 0 and 2, skip 1
        append_to_task_file(MockResult(value=0, name="task0"), output, task_id=0)
        append_to_task_file(MockResult(value=2, name="task2"), output, task_id=2)

        lines = merge_task_files(output, n_tasks=3)

        assert lines == 2
        results = [json.loads(line) for line in output.read_text().strip().split("\n")]
        assert [r["value"] for r in results] == [0, 2]

    def test_merge_zero_tasks(self, tmp_path: Path) -> None:
        """Test merge with zero tasks."""
        output = tmp_path / "results.jsonl"

        lines = merge_task_files(output, n_tasks=0)

        assert lines == 0
        # Output file should be created but empty
        assert output.exists()
        assert output.read_text() == ""

    def test_merge_appends_to_existing(self, tmp_path: Path) -> None:
        """Test that merge appends to existing output file."""
        output = tmp_path / "results.jsonl"
        # Pre-populate output file
        output.write_text('{"existing": true}\n')

        append_to_task_file(MockResult(value=1, name="new"), output, task_id=0)
        merge_task_files(output, n_tasks=1)

        lines = output.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0]) == {"existing": True}
        assert json.loads(lines[1]) == {"value": 1, "name": "new"}


class TestCleanupTaskFiles:
    """Tests for cleanup_task_files function."""

    def test_cleanup_removes_all_temp_files(self, tmp_path: Path) -> None:
        """Test that cleanup removes all temp files."""
        output = tmp_path / "results.jsonl"

        # Create temp files for 5 tasks
        for i in range(5):
            append_to_task_file(MockResult(value=i, name=f"task{i}"), output, task_id=i)

        # Verify they exist
        for i in range(5):
            assert get_task_temp_path(output, i).exists()

        removed = cleanup_task_files(output, n_tasks=5)

        # Verify all removed
        assert removed == 5
        for i in range(5):
            assert not get_task_temp_path(output, i).exists()

    def test_cleanup_handles_missing_files(self, tmp_path: Path) -> None:
        """Test that cleanup handles missing files gracefully."""
        output = tmp_path / "results.jsonl"

        # Only create task 0, but cleanup for 3 tasks
        append_to_task_file(MockResult(value=0, name="task0"), output, task_id=0)

        # Should not raise even though tasks 1, 2 don't exist
        removed = cleanup_task_files(output, n_tasks=3)

        assert removed == 1
        assert not get_task_temp_path(output, 0).exists()

    def test_cleanup_zero_tasks(self, tmp_path: Path) -> None:
        """Test cleanup with zero tasks doesn't raise."""
        output = tmp_path / "results.jsonl"
        removed = cleanup_task_files(output, n_tasks=0)
        assert removed == 0


class TestCleanupAllTaskFiles:
    """Tests for cleanup_all_task_files function (glob-based cleanup)."""

    def test_cleanup_all_removes_matching_files(self, tmp_path: Path) -> None:
        """Test that cleanup_all removes all matching temp files."""
        output = tmp_path / "results.jsonl"

        # Create temp files for 5 tasks
        for i in range(5):
            append_to_task_file(MockResult(value=i, name=f"task{i}"), output, task_id=i)

        # Verify they exist
        for i in range(5):
            assert get_task_temp_path(output, i).exists()

        removed = cleanup_all_task_files(output)

        # Verify all removed
        assert removed == 5
        for i in range(5):
            assert not get_task_temp_path(output, i).exists()

    def test_cleanup_all_returns_zero_when_no_files(self, tmp_path: Path) -> None:
        """Test that cleanup_all returns 0 when no temp files exist."""
        output = tmp_path / "results.jsonl"
        removed = cleanup_all_task_files(output)
        assert removed == 0

    def test_cleanup_all_does_not_remove_unrelated_files(self, tmp_path: Path) -> None:
        """Test that cleanup_all only removes files matching the pattern."""
        output = tmp_path / "results.jsonl"

        # Create a task file
        append_to_task_file(MockResult(value=1, name="task1"), output, task_id=1)

        # Create unrelated files in the same directory
        unrelated1 = tmp_path / "other.jsonl.task0.tmp"
        unrelated1.write_text("unrelated")
        unrelated2 = tmp_path / "results.jsonl.backup"
        unrelated2.write_text("backup")

        removed = cleanup_all_task_files(output)

        # Only the matching task file should be removed
        assert removed == 1
        assert not get_task_temp_path(output, 1).exists()
        # Unrelated files should still exist
        assert unrelated1.exists()
        assert unrelated2.exists()

    def test_cleanup_all_handles_gaps_in_task_ids(self, tmp_path: Path) -> None:
        """Test that cleanup_all works with non-consecutive task IDs."""
        output = tmp_path / "results.jsonl"

        # Create temp files for tasks 0, 5, 10 (sparse)
        for i in [0, 5, 10]:
            append_to_task_file(MockResult(value=i, name=f"task{i}"), output, task_id=i)

        removed = cleanup_all_task_files(output)

        assert removed == 3
        for i in [0, 5, 10]:
            assert not get_task_temp_path(output, i).exists()

    def test_cleanup_all_more_robust_than_cleanup_task_files(self, tmp_path: Path) -> None:
        """Test that cleanup_all works when n_tasks is unknown."""
        output = tmp_path / "results.jsonl"

        # Create files for more tasks than we might expect
        for i in [0, 1, 2, 100, 500]:
            append_to_task_file(MockResult(value=i, name=f"task{i}"), output, task_id=i)

        # cleanup_task_files with n_tasks=3 would miss tasks 100 and 500
        # but cleanup_all_task_files finds them via glob
        removed = cleanup_all_task_files(output)

        assert removed == 5
        for i in [0, 1, 2, 100, 500]:
            assert not get_task_temp_path(output, i).exists()

    def test_cleanup_all_with_run_id_targets_only_that_run(self, tmp_path: Path) -> None:
        """Test that cleanup_all(run_id=...) only removes matching run namespace."""
        output = tmp_path / "results.jsonl"

        append_to_task_file(MockResult(value=0, name="legacy"), output, task_id=0)
        append_to_task_file(MockResult(value=1, name="run_a"), output, task_id=0, run_id="a")
        append_to_task_file(MockResult(value=2, name="run_b"), output, task_id=0, run_id="b")

        removed = cleanup_all_task_files(output, run_id="a")
        assert removed == 1
        assert get_task_temp_path(output, 0).exists()
        assert not get_task_temp_path(output, 0, run_id="a").exists()
        assert get_task_temp_path(output, 0, run_id="b").exists()


class TestHasToDictProtocol:
    """Tests for HasToDict protocol."""

    def test_mock_result_implements_protocol(self) -> None:
        """Test that MockResult implements HasToDict."""
        result = MockResult(value=1, name="test")
        assert isinstance(result, HasToDict)

    def test_dict_does_not_implement_protocol(self) -> None:
        """Test that dict does not implement HasToDict."""
        d = {"value": 1}
        assert not isinstance(d, HasToDict)
