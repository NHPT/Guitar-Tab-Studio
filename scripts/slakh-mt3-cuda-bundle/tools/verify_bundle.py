from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS = ROOT / "SHA256SUMS"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    checked = 0
    for raw_line in CHECKSUMS.read_text(encoding="ascii").splitlines():
        expected, relative_name = raw_line.split("  ", 1)
        path = (ROOT / relative_name).resolve()
        path.relative_to(ROOT)
        if not path.is_file():
            raise FileNotFoundError(f"Missing bundle file: {relative_name}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"Bundle hash mismatch: {relative_name}")
        checked += 1
    print(f"Verified {checked} bundle files")


if __name__ == "__main__":
    main()
