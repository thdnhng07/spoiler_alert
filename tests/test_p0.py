"""P0 tests: the download script, and the commit saved with every run."""
import hashlib
import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

from spoiler_shield.runinfo import git_commit

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run download.py for one file whose expected content is b"good"; `served` is what arrives."""
    spec = importlib.util.spec_from_file_location("download", ROOT / "download.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    path, config, calls = tmp_path / "raw/x.gz", tmp_path / "cfg.yaml", []
    config.write_text(yaml.safe_dump({"files": {str(path): {
        "url": "https://example.invalid/x.gz", "sha256": hashlib.sha256(b"good").hexdigest()}}}))

    def main(served):
        def download(url, target):
            calls.append(url)
            target.write_bytes(served)
        monkeypatch.setattr(script, "download", download)
        return script.main(["--config", str(config)])
    return path, main, calls


def test_a_good_file_is_downloaded_once(run):
    path, main, calls = run
    assert main(b"good") == 0 and main(b"good") == 0
    assert path.read_bytes() == b"good" and len(calls) == 1
    assert [p.name for p in path.parent.iterdir()] == ["x.gz"]


def test_a_bad_download_never_gets_the_real_name(run):
    path, main, _ = run
    with pytest.raises(SystemExit, match="wrong SHA-256"):
        main(b"cut off")
    assert not path.exists()
    assert main(b"good") == 0  # the leftover part file does not block the next run


def test_a_bad_file_already_there_is_reported_and_kept(run):
    path, main, calls = run
    path.parent.mkdir()
    path.write_bytes(b"old")
    with pytest.raises(SystemExit, match="wrong SHA-256"):
        main(b"good")
    assert path.read_bytes() == b"old" and not calls


def test_only_code_changes_make_a_commit_dirty(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True)
    for name in ("src", "results"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a").write_text("1")
    git("init")
    git("add", ".")
    git("commit", "-m", "x")
    clean = git_commit(tmp_path)
    assert len(clean) == 40
    (tmp_path / "results/a").write_text("2")
    (tmp_path / "results/new").write_text("1")
    assert git_commit(tmp_path) == clean  # a run's own output does not count
    (tmp_path / "src/new").write_text("1")
    assert git_commit(tmp_path) == clean + "-dirty"
