"""P0: download the raw files listed in configs/p0_download.yaml and check their SHA-256.

Usage:
    python download.py

Files that are already there are checked, not downloaded again.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import requests
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.runinfo import display_path, load_config, resolve_path, sha256_file  # noqa: E402


def download(url: str, path: Path) -> None:
    # shortcut: an interrupted download starts again from zero; add HTTP ranges if that hurts.
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with open(path, "wb") as f, tqdm(total=total, desc=path.name, unit="B", unit_scale=True,
                                         unit_divisor=1024) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                bar.update(len(chunk))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/p0_download.yaml")
    args = parser.parse_args(argv)

    for name, source in load_config(resolve_path(args.config))["files"].items():
        path = resolve_path(name)
        new = not path.exists()
        target = path.with_name(path.name + ".part") if new else path
        if new:
            path.parent.mkdir(parents=True, exist_ok=True)
            download(source["url"], target)
        if sha256_file(target) != source["sha256"]:
            raise SystemExit(f"{display_path(target)} is not the expected file (wrong SHA-256); "
                             "delete it and run this again")
        if new:
            os.replace(target, path)  # the real name only ever holds a checked file
        print(f"ok: {display_path(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
