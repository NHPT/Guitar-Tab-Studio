from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path


RECOVERABLE_CUDA_EXIT_CODE = 75
AUDIT_CHUNK_COMPLETE_EXIT_CODE = 76
AUDIT_REPORT = Path(
    "training/reports/slakh-mt3-candidate-completion-v1.json"
)
PILOT_REPORT = Path(
    "training/reports/slakh-mt3-candidate-completion-v1-pilot.json"
)
PROGRESS_CHECKPOINT = Path(
    "training/reports/slakh-mt3-candidate-completion-v1-progress.json"
)
RESULTS = Path("results")
AUDIT_LOG = RESULTS / "audit.log"
AUDIT_EXIT_CODE = RESULTS / "audit-exit-code.txt"
RESULT_AUDIT_REPORT = RESULTS / "audit-report.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or resume the frozen Windows CUDA quality audit."
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Discard the current aggregate checkpoint and restart at zero.",
    )
    parser.add_argument(
        "--tracks-per-process",
        type=int,
        default=16,
        help="Completed tracks per fresh CUDA worker process (default: 16).",
    )
    parser.add_argument(
        "--min-free-gpu-memory-mib",
        type=int,
        default=4096,
        help="Wait between chunks below this free GPU memory (default: 4096).",
    )
    parser.add_argument(
        "--max-gpu-utilization-percent",
        type=int,
        default=50,
        help="Wait between chunks above this GPU utilization (default: 50).",
    )
    parser.add_argument(
        "--resource-poll-seconds",
        type=float,
        default=30.0,
        help="Seconds between resource checks while waiting (default: 30).",
    )
    parser.add_argument(
        "--min-free-system-memory-mib",
        type=int,
        default=4096,
        help="Wait below this available system memory (default: 4096).",
    )
    parser.add_argument(
        "--max-cpu-utilization-percent",
        type=int,
        default=85,
        help="Wait above this CPU utilization (default: 85).",
    )
    parser.add_argument(
        "--max-same-record-restarts",
        type=int,
        default=4,
        help="CUDA restarts allowed without forward progress (default: 4).",
    )
    parser.add_argument(
        "--no-resource-wait",
        action="store_true",
        help="Start each chunk without checking current GPU load.",
    )
    return parser.parse_args()


def _validate_arguments(arguments: argparse.Namespace) -> None:
    if arguments.tracks_per_process <= 0:
        raise ValueError("--tracks-per-process must be positive")
    if arguments.min_free_gpu_memory_mib < 0:
        raise ValueError("--min-free-gpu-memory-mib cannot be negative")
    if not 0 <= arguments.max_gpu_utilization_percent <= 100:
        raise ValueError(
            "--max-gpu-utilization-percent must be between 0 and 100"
        )
    if arguments.resource_poll_seconds <= 0:
        raise ValueError("--resource-poll-seconds must be positive")
    if arguments.min_free_system_memory_mib < 0:
        raise ValueError("--min-free-system-memory-mib cannot be negative")
    if not 0 <= arguments.max_cpu_utilization_percent <= 100:
        raise ValueError(
            "--max-cpu-utilization-percent must be between 0 and 100"
        )
    if arguments.max_same_record_restarts <= 0:
        raise ValueError("--max-same-record-restarts must be positive")


def _verify_bundle_root(root: Path) -> None:
    required = (
        Path("audit.py"),
        Path(".venv/Scripts/python.exe"),
        Path("services/worker/stringtrace_ml"),
        Path("docs/slakh-mt3-candidate-completion-v1-preregistration.md"),
        Path("training/.model-audit-v1/models/slakh_f1_0.65.pth"),
        Path("tools/collect_results.py"),
    )
    missing = [path.as_posix() for path in required if not (root / path).exists()]
    if missing:
        raise FileNotFoundError(
            "Run from the extracted bundle directory; missing: "
            + ", ".join(missing)
        )
    if len(str(root)) > 80:
        raise ValueError(
            "Bundle path is too long; move it to a short path such as "
            r"D:\mt3-audit"
        )
    expected_python = (root / ".venv/Scripts/python.exe").resolve()
    if Path(sys.executable).resolve() != expected_python:
        raise RuntimeError(
            r"Run with .venv\Scripts\python.exe audit.py"
        )


def _verify_passed_pilot(root: Path) -> None:
    pilot_path = root / PILOT_REPORT
    migrated_path = root / RESULTS / "pilot-report.json"
    if not pilot_path.is_file() and migrated_path.is_file():
        pilot_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(migrated_path, pilot_path)
    try:
        report = json.loads(pilot_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("The resource pilot report is invalid") from error
    gates = report.get("gates")
    if (
        report.get("status") != "passed_resource_pilot"
        or not isinstance(gates, dict)
        or not gates
        or not all(value is True for value in gates.values())
    ):
        raise ValueError("The resource pilot has not passed all gates")


def _configure_environment(root: Path) -> dict[str, str]:
    runtime = root / ".runtime"
    directories = {
        "TEMP": runtime / "temp",
        "TMP": runtime / "temp",
        "HOME": runtime / "home",
        "XDG_CACHE_HOME": runtime / "xdg",
        "PYTHONPYCACHEPREFIX": runtime / "pycache",
        "CUDA_CACHE_PATH": runtime / "cuda-cache",
        "TORCH_HOME": runtime / "torch",
        "TORCH_EXTENSIONS_DIR": runtime / "torch-extensions",
        "TORCHINDUCTOR_CACHE_DIR": runtime / "torchinductor",
        "TRITON_CACHE_DIR": runtime / "triton",
        "HF_HOME": runtime / "huggingface",
        "NUMBA_CACHE_DIR": runtime / "numba",
        "MPLCONFIGDIR": runtime / "matplotlib",
    }
    for path in set(directories.values()):
        path.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {name: str(path) for name, path in directories.items()}
    )
    environment.update(
        {
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONHASHSEED": "0",
            "PYTHONPATH": "services/worker",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "TRANSFORMERS_VERBOSITY": "error",
            "STRINGTRACE_AUDIT_SESSION_TOKEN": secrets.token_hex(32),
        }
    )
    return environment


def _event(log: object, **values: object) -> None:
    line = json.dumps(values, sort_keys=True)
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()


def _gpu_resources() -> tuple[int, int] | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    first_line = result.stdout.strip().splitlines()
    if not first_line:
        return None
    try:
        free_memory, utilization = (
            int(value.strip()) for value in first_line[0].split(",", 1)
        )
    except (TypeError, ValueError):
        return None
    return free_memory, utilization


def _system_resources() -> tuple[int, int] | None:
    if os.name != "nt":
        return None
    import ctypes

    class FileTime(ctypes.Structure):
        _fields_ = (
            ("low", ctypes.c_uint32),
            ("high", ctypes.c_uint32),
        )

    class MemoryStatus(ctypes.Structure):
        _fields_ = (
            ("length", ctypes.c_uint32),
            ("memory_load", ctypes.c_uint32),
            ("total_physical", ctypes.c_uint64),
            ("available_physical", ctypes.c_uint64),
            ("total_page_file", ctypes.c_uint64),
            ("available_page_file", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("available_virtual", ctypes.c_uint64),
            ("available_extended_virtual", ctypes.c_uint64),
        )

    def file_time_value(value: FileTime) -> int:
        return value.low | value.high << 32

    def system_times() -> tuple[int, int, int]:
        idle = FileTime()
        kernel = FileTime()
        user = FileTime()
        success = ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle),
            ctypes.byref(kernel),
            ctypes.byref(user),
        )
        if not success:
            raise OSError("GetSystemTimes failed")
        return (
            file_time_value(idle),
            file_time_value(kernel),
            file_time_value(user),
        )

    memory = MemoryStatus()
    memory.length = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
        ctypes.byref(memory)
    ):
        return None
    try:
        first = system_times()
        time.sleep(0.5)
        second = system_times()
    except OSError:
        return None
    idle_delta = second[0] - first[0]
    total_delta = (second[1] - first[1]) + (second[2] - first[2])
    cpu_percent = (
        round(100.0 * (total_delta - idle_delta) / total_delta)
        if total_delta > 0
        else 0
    )
    available_memory_mib = int(memory.available_physical // (1024 * 1024))
    return available_memory_mib, max(0, min(cpu_percent, 100))


def _worker_creation_flags() -> int:
    return 0x00004000 if os.name == "nt" else 0


def _wait_for_resources(
    arguments: argparse.Namespace,
    log: object,
) -> None:
    if arguments.no_resource_wait:
        return
    unavailable_reported = False
    while True:
        gpu = _gpu_resources()
        system = _system_resources()
        if gpu is None and system is None:
            if not unavailable_reported:
                _event(log, controller="resource_guard_unavailable")
            return
        gpu_ready = (
            gpu is None
            or (
                gpu[0] >= arguments.min_free_gpu_memory_mib
                and gpu[1] <= arguments.max_gpu_utilization_percent
            )
        )
        system_ready = (
            system is None
            or (
                system[0] >= arguments.min_free_system_memory_mib
                and system[1] <= arguments.max_cpu_utilization_percent
            )
        )
        values = {
            "free_gpu_memory_mib": gpu[0] if gpu is not None else None,
            "gpu_utilization_percent": gpu[1] if gpu is not None else None,
            "free_system_memory_mib": (
                system[0] if system is not None else None
            ),
            "cpu_utilization_percent": (
                system[1] if system is not None else None
            ),
        }
        if gpu_ready and system_ready:
            _event(
                log,
                controller="resources_ready",
                **values,
            )
            return
        _event(
            log,
            controller="waiting_for_resources",
            **values,
        )
        unavailable_reported = True
        time.sleep(arguments.resource_poll_seconds)


def _next_record_index(root: Path) -> int:
    path = root / PROGRESS_CHECKPOINT
    if not path.is_file():
        return 0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        value = payload["next_record_index"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("Audit progress checkpoint is invalid") from error
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Audit progress checkpoint position is invalid")
    return value


def _worker_command(arguments: argparse.Namespace) -> list[str]:
    return [
        r".venv\Scripts\python.exe",
        "-m",
        "stringtrace_ml.audit_slakh_mt3_candidate_completion",
        "--training-root",
        "training",
        "--preregistration",
        "docs/slakh-mt3-candidate-completion-v1-preregistration.md",
        "--checkpoint",
        "training/.model-audit-v1/models/slakh_f1_0.65.pth",
        "--pilot-report",
        PILOT_REPORT.as_posix(),
        "--progress-checkpoint",
        PROGRESS_CHECKPOINT.as_posix(),
        "--max-audit-tracks-per-process",
        str(arguments.tracks_per_process),
        "--audit",
    ]


def _run_worker(
    root: Path,
    arguments: argparse.Namespace,
    environment: dict[str, str],
    log: object,
) -> int:
    process = subprocess.Popen(
        _worker_command(arguments),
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


def _collect_results(
    root: Path,
    environment: dict[str, str],
    log: object,
) -> None:
    process = subprocess.run(
        [r".venv\Scripts\python.exe", "tools/collect_results.py"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if process.stdout:
        print(process.stdout, end="", flush=True)
        log.write(process.stdout)
    if process.stderr:
        print(process.stderr, end="", file=sys.stderr, flush=True)
        log.write(process.stderr)
    log.flush()
    if process.returncode != 0:
        raise RuntimeError("Result collection failed")


def _write_exit_code(root: Path, value: int) -> None:
    path = root / AUDIT_EXIT_CODE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(f"{value}\n", encoding="ascii")
    os.replace(temporary, path)


def _prepare_run(root: Path, *, restart: bool) -> str:
    (root / RESULTS).mkdir(parents=True, exist_ok=True)
    progress_exists = (root / PROGRESS_CHECKPOINT).is_file()
    if restart:
        for relative in (
            PROGRESS_CHECKPOINT,
            AUDIT_REPORT,
            RESULT_AUDIT_REPORT,
            AUDIT_LOG,
            AUDIT_EXIT_CODE,
        ):
            (root / relative).unlink(missing_ok=True)
        return "w"
    if not progress_exists:
        for relative in (
            AUDIT_REPORT,
            RESULT_AUDIT_REPORT,
            AUDIT_EXIT_CODE,
        ):
            (root / relative).unlink(missing_ok=True)
        return "w"
    return "a"


def run(arguments: argparse.Namespace) -> int:
    _validate_arguments(arguments)
    root = Path.cwd().resolve()
    _verify_bundle_root(root)
    _verify_passed_pilot(root)
    environment = _configure_environment(root)
    log_mode = _prepare_run(root, restart=arguments.restart)
    with (root / AUDIT_LOG).open(
        log_mode,
        encoding="utf-8",
        buffering=1,
    ) as log:
        start_index = _next_record_index(root)
        _event(
            log,
            controller="audit_start",
            next_record_index=start_index,
            tracks_per_process=arguments.tracks_per_process,
        )
        same_record_restarts = 0
        while True:
            _wait_for_resources(arguments, log)
            before = _next_record_index(root)
            return_code = _run_worker(
                root,
                arguments,
                environment,
                log,
            )
            after = _next_record_index(root)
            _event(
                log,
                controller="worker_exit",
                return_code=return_code,
                next_record_index=after,
            )
            if return_code == 0:
                if not (root / AUDIT_REPORT).is_file():
                    raise RuntimeError(
                        "Worker returned success without an audit report"
                    )
                shutil.copy2(
                    root / AUDIT_REPORT,
                    root / RESULT_AUDIT_REPORT,
                )
                _write_exit_code(root, 0)
                _collect_results(root, environment, log)
                return 0
            if return_code == AUDIT_CHUNK_COMPLETE_EXIT_CODE:
                if after <= before:
                    raise RuntimeError(
                        "Audit chunk exited without checkpoint progress"
                    )
                same_record_restarts = 0
                continue
            if return_code == RECOVERABLE_CUDA_EXIT_CODE:
                if after > before:
                    same_record_restarts = 0
                else:
                    same_record_restarts += 1
                if (
                    same_record_restarts
                    > arguments.max_same_record_restarts
                ):
                    _write_exit_code(root, return_code)
                    _collect_results(root, environment, log)
                    raise RuntimeError(
                        "CUDA failed repeatedly at the same record; "
                        "the audit remains resumable"
                    )
                time.sleep(min(arguments.resource_poll_seconds, 30.0))
                continue
            _write_exit_code(root, return_code)
            _collect_results(root, environment, log)
            return return_code


def main() -> None:
    arguments = parse_arguments()
    try:
        raise SystemExit(run(arguments))
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
