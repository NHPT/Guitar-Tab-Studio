from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove generated audit state while preserving .venv."
    )
    parser.add_argument(
        "--include-pilot",
        action="store_true",
        help="Also remove the passed pilot report and pilot result files.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    root = Path.cwd().resolve()
    targets = [
        Path(".runtime"),
        Path("training/.tmp-slakh-mt3-candidate-completion-v1"),
        Path("training/reports/slakh-mt3-candidate-completion-v1.json"),
        Path(
            "training/reports/"
            "slakh-mt3-candidate-completion-v1-progress.json"
        ),
        Path("results/audit.log"),
        Path("results/audit-exit-code.txt"),
        Path("results/audit-report.json"),
        Path("slakh-mt3-cuda-results.zip"),
        Path("slakh-mt3-cuda-results.zip.sha256"),
    ]
    if arguments.include_pilot:
        targets.extend(
            (
                Path(
                    "training/reports/"
                    "slakh-mt3-candidate-completion-v1-pilot.json"
                ),
                Path("results/pilot.log"),
                Path("results/pilot-exit-code.txt"),
                Path("results/pilot-report.json"),
            )
        )
    removed = 0
    for relative in targets:
        path = root / relative
        if path.is_dir():
            shutil.rmtree(path)
            removed += 1
        elif path.is_file():
            path.unlink()
            removed += 1
    print(
        json.dumps(
            {
                "removed_paths": removed,
                "venv_preserved": (root / ".venv").is_dir(),
                "pilot_preserved": not arguments.include_pilot,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
