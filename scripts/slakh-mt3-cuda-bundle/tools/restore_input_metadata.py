from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "input-index.json"


def main() -> None:
    payload = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    records = payload.get("audio")
    if not isinstance(records, list) or len(records) != 268:
        raise ValueError("Frozen audio index must contain 268 records")
    for record in records:
        path = (ROOT / str(record["path"])).resolve()
        path.relative_to(ROOT)
        if not path.is_file():
            raise FileNotFoundError("Frozen calibration audio is missing")
        if path.stat().st_size != int(record["size"]):
            raise ValueError("Frozen calibration audio size mismatch")
    print(json.dumps({"verified_audio_metadata": len(records)}))


if __name__ == "__main__":
    main()
