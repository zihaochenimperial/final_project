#!/usr/bin/env python
"""The ONLY entry point allowed to read the test split. Human-only (agents are denied by permissions).

Every invocation is appended to logs/TEST_ACCESS.log before any test id is touched.
"""
import argparse
import datetime
import getpass
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _common import git  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-test", action="store_true", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--arm", required=True)
    a = ap.parse_args()
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("refusing: working tree has uncommitted changes (test results must map to a commit)")
    line = "\t".join([datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                      git("rev-parse", "HEAD"), a.run_id, a.arm, getpass.getuser()])
    with open(ROOT / "logs/TEST_ACCESS.log", "a") as f:
        f.write(line + "\n")
    os.environ["WARDEN_CONFIRM_TEST"] = "1"
    print(f"logged test access: {line}")
    raise SystemExit("evaluation driver not implemented yet (TASK-010); access was logged")
