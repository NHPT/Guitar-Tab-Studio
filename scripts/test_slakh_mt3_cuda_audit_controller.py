from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import patch


CONTROLLER_PATH = (
    Path(__file__).parent / "slakh-mt3-cuda-bundle/audit.py"
)
SPEC = importlib.util.spec_from_file_location(
    "slakh_mt3_cuda_audit_controller",
    CONTROLLER_PATH,
)
assert SPEC is not None and SPEC.loader is not None
controller = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(controller)

UPGRADE_PATH = (
    Path(__file__).parent / "slakh-mt3-cuda-bundle/upgrade.py"
)
UPGRADE_SPEC = importlib.util.spec_from_file_location(
    "slakh_mt3_cuda_upgrade",
    UPGRADE_PATH,
)
assert UPGRADE_SPEC is not None and UPGRADE_SPEC.loader is not None
upgrade = importlib.util.module_from_spec(UPGRADE_SPEC)
UPGRADE_SPEC.loader.exec_module(upgrade)


class SlakhMT3CudaAuditControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_worker_command_uses_only_relative_bundle_paths(self) -> None:
        command = controller._worker_command(
            SimpleNamespace(tracks_per_process=16)
        )

        self.assertFalse(PureWindowsPath(command[0]).is_absolute())
        for index, value in enumerate(command):
            if index == 0 or index > 0 and command[index - 1].startswith("--"):
                self.assertFalse(PureWindowsPath(value).is_absolute())

    def test_resume_preserves_progress_and_appends_log(self) -> None:
        progress = self.root / controller.PROGRESS_CHECKPOINT
        progress.parent.mkdir(parents=True)
        progress.write_text("{}\n", encoding="utf-8")
        log = self.root / controller.AUDIT_LOG
        log.parent.mkdir(parents=True)
        log.write_text("existing\n", encoding="utf-8")

        mode = controller._prepare_run(self.root, restart=False)

        self.assertEqual(mode, "a")
        self.assertTrue(progress.is_file())
        self.assertEqual(log.read_text(encoding="utf-8"), "existing\n")

    def test_restart_removes_only_generated_audit_state(self) -> None:
        for relative in (
            controller.PROGRESS_CHECKPOINT,
            controller.AUDIT_REPORT,
            controller.RESULT_AUDIT_REPORT,
            controller.AUDIT_LOG,
            controller.AUDIT_EXIT_CODE,
        ):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("generated\n", encoding="utf-8")
        pilot = self.root / controller.PILOT_REPORT
        pilot.parent.mkdir(parents=True, exist_ok=True)
        pilot.write_text("pilot\n", encoding="utf-8")

        mode = controller._prepare_run(self.root, restart=True)

        self.assertEqual(mode, "w")
        self.assertTrue(pilot.is_file())
        self.assertFalse((self.root / controller.PROGRESS_CHECKPOINT).exists())

    def prepare_upgrade_root(self) -> Path:
        python = self.root / ".venv/Scripts/python.exe"
        required = (
            Path("audit.py"),
            Path("pilot.py"),
            Path("collect.py"),
            Path("cleanup.py"),
            Path("services/worker/stringtrace_ml/module.py"),
            Path("training/.model-audit-v1/models/slakh_f1_0.65.pth"),
        )
        for relative in required:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("present\n", encoding="utf-8")
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("python\n", encoding="utf-8")
        return python

    def passed_pilot(self) -> dict[str, object]:
        return {
            "status": "passed_resource_pilot",
            "gates": {"all_tracks_complete": True},
        }

    def test_upgrade_migrates_pilot_and_removes_legacy_state(self) -> None:
        python = self.prepare_upgrade_root()
        result_pilot = self.root / "results/pilot-report.json"
        result_pilot.parent.mkdir(parents=True, exist_ok=True)
        result_pilot.write_text(
            json.dumps(self.passed_pilot()),
            encoding="utf-8",
        )
        stale = self.root / "results/audit.log"
        stale.write_text("failed\n", encoding="utf-8")
        powershell = self.root / upgrade.OBSOLETE_POWERSHELL[0]
        powershell.write_text("legacy\n", encoding="utf-8")

        with (
            patch.object(upgrade.Path, "cwd", return_value=self.root),
            patch.object(upgrade.sys, "executable", str(python)),
        ):
            upgrade.main()

        self.assertTrue((self.root / upgrade.PILOT_REPORT).is_file())
        self.assertFalse(stale.exists())
        self.assertFalse(powershell.exists())
        self.assertTrue((self.root / ".venv").is_dir())
        self.assertTrue((self.root / upgrade.UPGRADE_MARKER).is_file())

    def test_upgrade_preserves_existing_fast_r3_resume(self) -> None:
        python = self.prepare_upgrade_root()
        progress = self.root / upgrade.PROGRESS_CHECKPOINT
        progress.parent.mkdir(parents=True, exist_ok=True)
        progress.write_text('{"next_record_index": 32}\n', encoding="utf-8")
        audit_log = self.root / "results/audit.log"
        audit_log.parent.mkdir(parents=True, exist_ok=True)
        audit_log.write_text("resume\n", encoding="utf-8")

        with (
            patch.object(upgrade.Path, "cwd", return_value=self.root),
            patch.object(upgrade.sys, "executable", str(python)),
        ):
            upgrade.main()

        self.assertTrue(progress.is_file())
        self.assertEqual(audit_log.read_text(encoding="utf-8"), "resume\n")


if __name__ == "__main__":
    unittest.main()
