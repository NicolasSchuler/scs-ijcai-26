"""Utilities for lock-free parallel file I/O using per-task temp files.

This module eliminates file lock contention when running with many workers
by having each task write to its own temp file, then merging at the end.

Usage:
    # In worker function:
    append_to_task_file(result, output_path, task.task_id, run_id=run_id)

    # After all tasks complete:
    merge_task_files(output_path, n_tasks=len(tasks), run_id=run_id)

    # On error cleanup:
    cleanup_task_files(output_path, n_tasks=len(tasks), run_id=run_id)
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class HasToDict(Protocol):
    """Protocol for objects that can be serialized to JSON via to_dict().

    The returned dictionary must be directly JSON-serializable:
    - Keys must be strings
    - Values must be JSON primitives (str, int, float, bool, None)
      or nested dicts/lists containing only such primitives.
    """

    def to_dict(self) -> dict[str, Any]: ...


def make_run_id() -> str:
    """Return a filesystem-safe identifier for a single batch run."""
    return f"{int(time.time())}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def get_task_temp_path(output_path: Path, task_id: int, run_id: str | None = None) -> Path:
    """Return temp file path for a specific task.

    Args:
        output_path: The final output file path (e.g., results.jsonl)
        task_id: Unique identifier for the task (0-indexed)
        run_id: Optional identifier to namespace temp files for a run/batch

    Returns:
        Path like results.jsonl.task0.tmp or results.jsonl.run{run_id}.task0.tmp, etc.
    """
    suffix = f".task{task_id}.tmp" if run_id is None else f".run{run_id}.task{task_id}.tmp"
    return output_path.parent / f"{output_path.name}{suffix}"


def append_to_task_file(
    result: HasToDict,
    output_path: Path,
    task_id: int,
    run_id: str | None = None,
) -> None:
    """Append result to task-specific temp file (no locking needed).

    Each task writes to its own file, so no synchronization is required.
    Multiple results can be appended to the same task file if needed.

    Args:
        result: Object with to_dict() method for JSON serialization
        output_path: The final output file path (used to derive temp path)
        task_id: Unique identifier for the task
        run_id: Optional identifier to namespace temp files for a run/batch
    """
    tmp_path = get_task_temp_path(output_path, task_id, run_id=run_id)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


def merge_task_files(
    output_path: Path,
    n_tasks: int,
    cleanup: bool = True,
    run_id: str | None = None,
) -> int:
    """Merge all task temp files into final output.

    Reads each task's temp file in order and appends to the output file.
    This preserves deterministic ordering: task 0's results come first,
    then task 1's, etc.

    Args:
        output_path: The final output file path
        n_tasks: Total number of tasks (to iterate task_id 0..n_tasks-1)
        cleanup: If True, delete temp files after merging
        run_id: Optional identifier to namespace temp files for a run/batch

    Returns:
        Number of lines merged into the output file
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines_merged = 0

    with open(output_path, "a", encoding="utf-8") as out:
        for task_id in range(n_tasks):
            tmp_path = get_task_temp_path(output_path, task_id, run_id=run_id)
            if not tmp_path.exists():
                continue

            with open(tmp_path, encoding="utf-8") as tmp:
                for line in tmp:
                    out.write(line)
                    lines_merged += 1
            out.flush()
            if cleanup:
                tmp_path.unlink()

    return lines_merged


def cleanup_task_files(output_path: Path, n_tasks: int, run_id: str | None = None) -> int:
    """Remove any leftover temp files (for error cleanup).

    Call this in a finally block or exception handler to ensure
    temp files don't accumulate on errors.

    Args:
        output_path: The final output file path
        n_tasks: Total number of tasks (to iterate task_id 0..n_tasks-1)
        run_id: Optional identifier to namespace temp files for a run/batch

    Returns:
        Number of temp files successfully removed
    """
    removed = 0
    for task_id in range(n_tasks):
        tmp_path = get_task_temp_path(output_path, task_id, run_id=run_id)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
                removed += 1
            except OSError as e:
                # Log but don't fail - cleanup is best-effort
                logger.warning("Failed to cleanup temp file %s: %s", tmp_path, e)
    return removed


def cleanup_all_task_files(output_path: Path, run_id: str | None = None) -> int:
    """Remove all temp files matching the pattern (glob-based cleanup).

    More robust than cleanup_task_files when n_tasks is unknown (e.g., on error).
    Uses glob to find all files matching:
      - {output_path}.task*.tmp (legacy)
      - {output_path}.run*.task*.tmp (run-namespaced)

    Args:
        output_path: The final output file path
        run_id: Optional identifier to target a specific run/batch

    Returns:
        Number of temp files successfully removed
    """
    import glob as glob_module

    if run_id is None:
        patterns = [
            str(output_path) + ".task*.tmp",
            str(output_path) + ".run*.task*.tmp",
        ]
    else:
        patterns = [str(output_path) + f".run{run_id}.task*.tmp"]
    removed = 0
    for pattern in patterns:
        for tmp_path_str in glob_module.glob(pattern):
            try:
                Path(tmp_path_str).unlink()
                removed += 1
            except OSError as e:
                # Log but don't fail - cleanup is best-effort
                logger.warning("Failed to cleanup temp file %s: %s", tmp_path_str, e)
    return removed
