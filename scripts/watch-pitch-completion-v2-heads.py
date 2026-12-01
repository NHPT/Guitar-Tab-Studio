#!/usr/bin/env python3
"""Run artifact verification once on summary publication, using filesystem events."""
import os
from pathlib import Path
import select
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "apps/api/data/training/pitch-completion-v2-head-diagnosis"
deadline = time.monotonic() + 7200
fd = os.open(RUN, os.O_RDONLY)
queue = select.kqueue()
try:
    queue.control([select.kevent(fd, filter=select.KQ_FILTER_VNODE,
                                 flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                 fflags=select.KQ_NOTE_WRITE)], 0, 0)
    while not (RUN / "summary.json").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("No completed summary was published")
        queue.control(None, 1, min(60, deadline - time.monotonic()))
finally:
    queue.close()
    os.close(fd)
for name, log in (("verify-pitch-completion-v2-heads.py", "verification.log"),
                  ("plot-pitch-completion-v2-heads.py", "plot.log")):
    with (RUN / log).open("x") as stream:
        subprocess.run([sys.executable, str(ROOT / "scripts" / name)], cwd=ROOT,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
print("Independent verification and figure generation completed")
