"""Wait for the existing trainer to exit, then call the frozen artifact auditor."""
from __future__ import annotations

import errno
import hashlib
import json
from pathlib import Path
import select
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-fit-transfer-resource-r1"
AUDITOR = ROOT / "scripts/verify-pitch-completion-v2-fit-transfer.py"


def wait_for_existing_process(pid: int):
    queue = select.kqueue()
    try:
        event = select.kevent(pid, filter=select.KQ_FILTER_PROC,
                              flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                              fflags=select.KQ_NOTE_EXIT)
        try:
            queue.control([event], 0, 0)
        except OSError as error:
            if error.errno == errno.ESRCH:
                return
            raise
        print(json.dumps({"event": "process-exit-listener-registered",
                          "training_restarted": False, "output_polling": False}), flush=True)
        while not queue.control(None, 1, 60):
            pass
    finally:
        queue.close()


def main():
    for path in (RUN, AUDITOR):
        path.resolve().relative_to(ROOT)
    commitment = json.loads((RUN / "commitment.json").read_text())
    auditor_sha256 = hashlib.sha256(AUDITOR.read_bytes()).hexdigest()
    if auditor_sha256 != commitment["resource_amendment"]["auditor_sha256"]:
        raise ValueError("Frozen artifact auditor changed")
    (RUN / "reports/process-listener-amendment.json").write_text(json.dumps({
        "reason": "Python kqueue object does not implement __enter__",
        "frozen_auditor_sha256": auditor_sha256,
        "listener_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_restarted": False,
        "training_or_evaluation_recipe_changed": False,
        "frozen_code_modified": False,
        "audit_invocation": "Frozen auditor called without its process-wait option",
    }, indent=2) + "\n")
    state = json.loads((RUN / "status.json").read_text())
    if state["state"] == "running":
        wait_for_existing_process(state["pid"])
    print(json.dumps({"event": "trainer-exited-starting-frozen-audit"}), flush=True)
    outcome = subprocess.run([sys.executable, str(AUDITOR), "--run", str(RUN)], cwd=ROOT)
    raise SystemExit(outcome.returncode)


if __name__ == "__main__":
    main()
