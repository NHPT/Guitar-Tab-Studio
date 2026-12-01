from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from audit import (
    _configure_environment,
    _event,
    _wait_for_resources,
    _worker_creation_flags,
)


PILOT_REPORT = Path(
    "training/reports/slakh-mt3-candidate-completion-v1-pilot.json"
)
RESULTS = Path("results")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen CUDA resource pilot with Python."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing passed pilot report.",
    )
    parser.add_argument(
        "--min-free-gpu-memory-mib",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--max-gpu-utilization-percent",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--resource-poll-seconds",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--min-free-system-memory-mib",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--max-cpu-utilization-percent",
        type=int,
        default=85,
    )
    parser.add_argument("--no-resource-wait", action="store_true")
    return parser.parse_args()


def _passed_pilot(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    gates = report.get("gates")
    return (
        report.get("status") == "passed_resource_pilot"
        and isinstance(gates, dict)
        and bool(gates)
        and all(value is True for value in gates.values())
    )


def _run_streamed(
    command: list[str],
    *,
    root: Path,
    environment: dict[str, str],
    log: object,
) -> int:
    process = subprocess.Popen(
        command,
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=_worker_creation_flags(),
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    return process.wait()


def _write_environment_report(
    root: Path,
    environment: dict[str, str],
) -> None:
    results = root / RESULTS
    results.mkdir(parents=True, exist_ok=True)
    report = subprocess.run(
        [r".venv\Scripts\python.exe", "tools/environment_report.py"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    (results / "environment.json").write_text(
        report.stdout,
        encoding="utf-8",
    )
    if report.returncode != 0:
        raise RuntimeError(
            "CUDA environment validation failed: " + report.stderr.strip()
        )
    try:
        summary = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return
    (results / "nvidia-smi.txt").write_text(
        summary.stdout,
        encoding="utf-8",
    )


def _collect(root: Path, environment: dict[str, str]) -> None:
    result = subprocess.run(
        [r".venv\Scripts\python.exe", "collect.py"],
        cwd=root,
        env=environment,
    )
    if result.returncode != 0:
        raise RuntimeError("Result collection failed")


def main() -> None:
    arguments = parse_arguments()
    root = Path.cwd().resolve()
    expected_python = (root / ".venv/Scripts/python.exe").resolve()
    if Path(sys.executable).resolve() != expected_python:
        raise RuntimeError(
            r"Run with .venv\Scripts\python.exe pilot.py"
        )
    required = (
        Path("services/worker/stringtrace_ml"),
        Path("tools/environment_report.py"),
        Path("tools/restore_input_metadata.py"),
    )
    missing = [path.as_posix() for path in required if not (root / path).exists()]
    if missing:
        raise FileNotFoundError(
            "Run from the complete bundle directory; missing: "
            + ", ".join(missing)
        )
    if _passed_pilot(root / PILOT_REPORT) and not arguments.force:
        print(json.dumps({"pilot_status": "passed_resource_pilot"}))
        return

    environment = _configure_environment(root)
    restore = subprocess.run(
        [
            r".venv\Scripts\python.exe",
            "tools/restore_input_metadata.py",
        ],
        cwd=root,
        env=environment,
    )
    if restore.returncode != 0:
        raise RuntimeError("Input metadata validation failed")
    _write_environment_report(root, environment)

    results = root / RESULTS
    results.mkdir(parents=True, exist_ok=True)
    for relative in (
        Path("pilot.log"),
        Path("pilot-exit-code.txt"),
        Path("pilot-report.json"),
    ):
        (results / relative).unlink(missing_ok=True)
    (root / PILOT_REPORT).unlink(missing_ok=True)

    log_path = results / "pilot.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        _wait_for_resources(arguments, log)
        return_code = _run_streamed(
            [
                r".venv\Scripts\python.exe",
                "-m",
                "stringtrace_ml.audit_slakh_mt3_candidate_completion",
                "--training-root",
                "training",
                "--preregistration",
                "docs/slakh-mt3-candidate-completion-v1-preregistration.md",
                "--checkpoint",
                "training/.model-audit-v1/models/slakh_f1_0.65.pth",
                "--pilot",
            ],
            root=root,
            environment=environment,
            log=log,
        )
        _event(
            log,
            controller="pilot_exit",
            return_code=return_code,
        )
    (results / "pilot-exit-code.txt").write_text(
        f"{return_code}\n",
        encoding="ascii",
    )
    if (root / PILOT_REPORT).is_file():
        shutil.copy2(root / PILOT_REPORT, results / "pilot-report.json")
    _collect(root, environment)
    raise SystemExit(return_code)


if __name__ == "__main__":
    main()
