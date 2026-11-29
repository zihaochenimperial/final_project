"""Simulated checks of the enforcement layer (EXPERIMENT_PLAN §19): hook blocks / allows paths."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude/hooks/protect-paths.sh"
CTX = ROOT / ".claude/hooks/session-context.sh"

pytestmark = pytest.mark.skipif(shutil.which("jq") is None, reason="hook needs jq")


@pytest.fixture()
def proj(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for f in ["ANCHOR.md", "PLAN.md"]:
        shutil.copy(ROOT / f, tmp_path / f)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-qm", "init"], check=True)
    return tmp_path


def run_hook(proj, rel, hook=HOOK, key="file_path"):
    payload = json.dumps({"tool_name": "Edit", "tool_input": {key: str(proj / rel)}})
    r = subprocess.run([str(hook)], input=payload, text=True, capture_output=True,
                       env={"CLAUDE_PROJECT_DIR": str(proj), "PATH": "/usr/bin:/bin:/usr/local/bin"})
    return r.returncode


def tag(proj, name):
    subprocess.run(["git", "-C", str(proj), "tag", name], check=True)


def test_always_blocked(proj):
    for rel in ["ANCHOR.md", "data/MANIFEST_rival10_v1.sha256", "logs/TEST_ACCESS.log"]:
        assert run_hook(proj, rel) == 2, rel


def test_anchor_unlock(proj):
    (proj / ".unlock").mkdir(); (proj / ".unlock/ANCHOR").touch()
    assert run_hook(proj, "ANCHOR.md") == 0


def test_prereg_and_splits_before_and_after_tag(proj):
    assert run_hook(proj, "PREREG.md") == 0
    assert run_hook(proj, "splits/rival10_v1.json") == 0
    tag(proj, "prereg-v1")
    assert run_hook(proj, "PREREG.md") == 2
    assert run_hook(proj, "splits/rival10_v1.json") == 2


def test_eval_freeze_and_unlock(proj):
    assert run_hook(proj, "src/warden/eval/metrics.py") == 0
    tag(proj, "eval-v1.0")
    for rel in ["src/warden/eval/metrics.py", "conf/eval/protocol_v1.yaml", "tests/golden/cases.py"]:
        assert run_hook(proj, rel) == 2, rel
    (proj / ".unlock").mkdir(); (proj / ".unlock/EVAL").touch()
    assert run_hook(proj, "src/warden/eval/metrics.py") == 0


def test_frozen_marker_file_equals_tag(proj):
    (proj / "FROZEN.json").write_text('{"prereg-v1": "abc", "eval-v1.0": "abc"}')
    assert run_hook(proj, "PREREG.md") == 2
    assert run_hook(proj, "src/warden/eval/metrics.py") == 2
    assert run_hook(proj, "FROZEN.json") == 2
    assert run_hook(proj, "src/warden/losses/snr.py") == 0


def test_normal_paths_allowed(proj):
    tag(proj, "prereg-v1"); tag(proj, "eval-v1.0")
    for rel in ["src/warden/losses/snr.py", "conf/arm/warden.yaml", "EXPERIMENT_LOG.md", "paper/main.tex"]:
        assert run_hook(proj, rel) == 0, rel


def test_relative_path_input(proj):
    payload = json.dumps({"tool_input": {"file_path": "ANCHOR.md"}})
    r = subprocess.run([str(HOOK)], input=payload, text=True, capture_output=True,
                       env={"CLAUDE_PROJECT_DIR": str(proj), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 2


def test_session_context(proj):
    out = subprocess.run([str(CTX)], text=True, capture_output=True,
                         env={"CLAUDE_PROJECT_DIR": str(proj), "PATH": "/usr/bin:/bin"}).stdout
    # the current-phase line from PLAN.md, whatever the phase is (was a literal "Phase 0" until PLAN_v3)
    assert "A1 " in out and "A7 " in out and "当前阶段" in out and "prereg-v1: not yet" in out
