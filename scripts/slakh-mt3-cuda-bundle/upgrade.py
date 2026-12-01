from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


PILOT_REPORT = Path(
    "training/reports/slakh-mt3-candidate-completion-v1-pilot.json"
)
PROGRESS_CHECKPOINT = Path(
    "training/reports/slakh-mt3-candidate-completion-v1-progress.json"
)
UPGRADE_MARKER = Path(".fast-r3-upgraded.json")
OBSOLETE_POWERSHELL = (
    "Cleanup-Windows.ps1",
    "Collect-Existing-Audit-Windows.ps1",
    "Collect-Existing-Pilot-Windows.ps1",
    "Collect-Results-Windows.ps1",
    "Initialize-LocalRuntime-Windows.ps1",
    "Run-Audit-Windows.ps1",
    "Run-Pilot-Windows.ps1",
    "Setup-Windows.ps1",
)
STALE_AUDIT_OUTPUTS = (
    Path("training/reports/slakh-mt3-candidate-completion-v1.json"),
    Path("training/reports/slakh-mt3-candidate-completion-v1-progress.json"),
    Path("results/audit.log"),
    Path("results/audit-exit-code.txt"),
    Path("results/audit-report.json"),
    Path("slakh-mt3-cuda-results.zip"),
    Path("slakh-mt3-cuda-results.zip.sha256"),
)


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


def main() -> None:
    root = Path.cwd().resolve()
    expected_python = (root / ".venv/Scripts/python.exe").resolve()
    if not expected_python.is_file():
        raise FileNotFoundError(
            r"Preserved .venv is missing; expected .venv\Scripts\python.exe"
        )
    if Path(sys.executable).resolve() != expected_python:
        raise RuntimeError(
            r"Run with .venv\Scripts\python.exe upgrade.py"
        )
    required = (
        Path("audit.py"),
        Path("pilot.py"),
        Path("collect.py"),
        Path("cleanup.py"),
        Path("services/worker/stringtrace_ml"),
        Path("training/.model-audit-v1/models/slakh_f1_0.65.pth"),
    )
    missing = [path.as_posix() for path in required if not (root / path).exists()]
    if missing:
        raise FileNotFoundError(
            "Incomplete fast-r3 package: " + ", ".join(missing)
        )

    removed_powershell = 0
    for name in OBSOLETE_POWERSHELL:
        path = root / name
        if path.is_file():
            path.unlink()
            removed_powershell += 1

    pilot_path = root / PILOT_REPORT
    result_pilot = root / "results/pilot-report.json"
    if not _passed_pilot(pilot_path) and _passed_pilot(result_pilot):
        pilot_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result_pilot, pilot_path)

    preserve_resume = (root / PROGRESS_CHECKPOINT).is_file()
    already_upgraded = (root / UPGRADE_MARKER).is_file()
    removed_outputs = 0
    if not preserve_resume and not already_upgraded:
        for relative in STALE_AUDIT_OUTPUTS:
            path = root / relative
            if path.is_file():
                path.unlink()
                removed_outputs += 1

    marker_path = root / UPGRADE_MARKER
    temporary_marker = marker_path.with_suffix(".tmp")
    temporary_marker.write_text(
        json.dumps(
            {
                "version": 1,
                "venv_preserved": True,
                "pilot_ready": _passed_pilot(pilot_path),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_marker.replace(marker_path)

    print(
        json.dumps(
            {
                "status": "ready",
                "venv_preserved": True,
                "powershell_files_removed": removed_powershell,
                "stale_audit_outputs_removed": removed_outputs,
                "resume_preserved": preserve_resume,
                "pilot_ready": _passed_pilot(pilot_path),
                "next_command": (
                    r".venv\Scripts\python.exe audit.py"
                    if _passed_pilot(pilot_path)
                    else r".venv\Scripts\python.exe pilot.py"
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
