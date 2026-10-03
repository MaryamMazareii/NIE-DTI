"""Crash resume.

The grid is ~360 runs over several days. A dropped SSH session, a power cut,
or one bad run should not cost the whole thing. Recovery works at two levels:

Level 1 - run level (skip completed work).
    Every finished run writes `<dataset>/results/run_<tag>.json`. On restart,
    `is_complete()` sees that file and the runner skips the run entirely.
    Re-running the grid script after a crash therefore resumes from wherever
    it stopped rather than retraining everything.

Level 2 - epoch level (resume mid-run).
    Lightning writes `<dataset>/checkpoints/last_<tag>.ckpt` every epoch. If a
    run died at epoch 140 of 200, `find_resume_checkpoint()` returns that file
    and Lightning restores model weights, optimizer and scheduler state, and
    the epoch counter, continuing from 141.

Determinism note: resuming mid-run does not reproduce an uninterrupted run
bit-for-bit, because the dataloader's RNG stream restarts at the epoch
boundary. The result is a valid training run with the same seed and settings,
not a byte-identical replay. If a specific cell must be exactly reproducible,
delete its partial state and rerun it clean with `--no-resume`.

A run that crashed mid-write would leave a truncated JSON, so `is_complete()`
parses the file and treats an unreadable one as incomplete.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def run_tag(split: str, balance: str, variant: str, unit: str) -> str:
    return f"{split}_{balance}_{variant}_{unit}"


def result_path(dataset_dir: Path, tag: str) -> Path:
    return Path(dataset_dir) / "results" / f"run_{tag}.json"


def is_complete(dataset_dir: Path, tag: str) -> bool:
    """True only if a fully written, parseable result exists."""
    p = result_path(dataset_dir, tag)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        with open(p) as f:
            rec = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False          # truncated by a crash mid-write
    return "metrics" in rec and "full" in rec.get("metrics", {})


def find_resume_checkpoint(dataset_dir: Path, tag: str):
    """Path to a mid-run checkpoint for this cell, or None."""
    p = Path(dataset_dir) / "checkpoints" / f"last_{tag}.ckpt"
    return str(p) if p.exists() else None


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write via a temp file + rename so a crash cannot truncate the result.

    os.replace is atomic on both POSIX and Windows, so the result file is
    either absent or complete - never half-written. Without this, a crash
    during the final write would leave a file that `is_complete` has to reject
    and the run would be redone.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def cleanup_partial(dataset_dir: Path, tag: str) -> None:
    """Drop mid-run state for one cell so it restarts clean."""
    ck = Path(dataset_dir) / "checkpoints" / f"last_{tag}.ckpt"
    if ck.exists():
        ck.unlink()


def grid_status(root: Path, datasets) -> dict:
    """Count completed runs per dataset - what the runner prints on restart."""
    out = {}
    for ds in datasets:
        res = Path(root) / ds / "results"
        done = sum(1 for p in res.glob("run_*.json")
                   if is_complete(Path(root) / ds, p.stem[len("run_"):]))
        out[ds] = done
    return out
