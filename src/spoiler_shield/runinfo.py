"""Run bookkeeping shared by the pipeline scripts: configs, file hashes, git commit, manifests.

Every run writes a manifest next to its outputs (config, input hashes, git commit), as CLAUDE.md
asks. Paths in a manifest are stored relative to the repo, so no user path ends up in git.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config; it must be a mapping."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: a config must be a YAML mapping")
    return cfg


def resolve_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    """Config paths are relative to the repo root unless absolute."""
    p = Path(path)
    return p if p.is_absolute() else root / p


def display_path(path: str | Path, root: Path = REPO_ROOT) -> str:
    """Repo-relative path for logs and manifests; outside the repo, only the file name."""
    p = Path(path).resolve()
    try:
        return p.relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.name


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks (score files can be large)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def git_commit(root: Path = REPO_ROOT) -> str | None:
    """HEAD commit, with '-dirty' when code or configs have uncommitted changes.

    Results do not count: a run writes them itself, so every run would look dirty.
    """
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=root,
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if status else "")


def write_manifest(path: str | Path, *, config: Mapping[str, Any],
                   inputs: Mapping[str, str | Path | Iterable[str | Path]],
                   extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write a JSON manifest: time, git commit, config, and the SHA-256 of every input file."""
    def describe(p: str | Path) -> dict[str, str]:
        return {"path": display_path(p), "sha256": sha256_file(p)}

    described: dict[str, Any] = {}
    for name, value in inputs.items():
        if isinstance(value, (str, Path)):
            described[name] = describe(value)
        else:
            described[name] = [describe(p) for p in value]

    manifest: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config": dict(config),
        "inputs": described,
    }
    if extra:
        manifest.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    return manifest
