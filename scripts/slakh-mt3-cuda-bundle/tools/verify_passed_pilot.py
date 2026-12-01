from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: verify_passed_pilot.py PILOT_REPORT")
    path = Path(sys.argv[1])
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "passed_resource_pilot":
        raise SystemExit("The resource pilot has not passed")
    gates = report.get("gates")
    if not isinstance(gates, dict) or not gates or not all(
        value is True for value in gates.values()
    ):
        raise SystemExit("The resource pilot gates are not all passing")
    print(json.dumps({"pilot_status": report["status"]}))


if __name__ == "__main__":
    main()
