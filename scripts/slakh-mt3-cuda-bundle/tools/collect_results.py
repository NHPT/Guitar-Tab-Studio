from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "slakh-mt3-cuda-results.zip"
ALLOWED_NAMES = (
    "environment.json",
    "nvidia-smi.txt",
    "pilot.log",
    "pilot-exit-code.txt",
    "pilot-report.json",
    "audit.log",
    "audit-exit-code.txt",
    "audit-report.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    files = [
        RESULTS / name
        for name in ALLOWED_NAMES
        if (RESULTS / name).is_file()
    ]
    if not files:
        raise ValueError("No result files are available")
    checksums = RESULTS / "SHA256SUMS"
    checksums.write_text(
        "".join(
            f"{sha256_file(path)}  {path.name}\n" for path in files
        ),
        encoding="ascii",
    )
    files.append(checksums)
    OUTPUT.unlink(missing_ok=True)
    with zipfile.ZipFile(
        OUTPUT,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as archive:
        for path in files:
            archive.write(path, f"results/{path.name}")
    digest_path = OUTPUT.with_suffix(OUTPUT.suffix + ".sha256")
    digest_path.write_text(
        f"{sha256_file(OUTPUT)}  {OUTPUT.name}\n",
        encoding="ascii",
    )
    print(OUTPUT.name)
    print(digest_path.name)


if __name__ == "__main__":
    main()
