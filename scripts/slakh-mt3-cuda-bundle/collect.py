from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    root = Path.cwd().resolve()
    tool = root / "tools/collect_results.py"
    if not tool.is_file():
        raise FileNotFoundError("Run collect.py from the bundle directory")
    runpy.run_path(str(tool), run_name="__main__")


if __name__ == "__main__":
    main()
