from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = PROJECT_ROOT / "dist"
PATCH_NAME = "slakh-mt3-cuda-audit-v1-windows-py312-fast-r3-patch.zip"
PATCH_PATH = OUTPUT_DIRECTORY / PATCH_NAME
PATCH_FILES = (
    Path("scripts/slakh-mt3-cuda-bundle/audit.py"),
    Path("scripts/slakh-mt3-cuda-bundle/pilot.py"),
    Path("scripts/slakh-mt3-cuda-bundle/upgrade.py"),
    Path("scripts/slakh-mt3-cuda-bundle/collect.py"),
    Path("scripts/slakh-mt3-cuda-bundle/cleanup.py"),
    Path("scripts/slakh-mt3-cuda-bundle/README.md"),
    Path(
        "services/worker/stringtrace_ml/"
        "audit_slakh_mt3_candidate_completion.py"
    ),
    Path(
        "docs/"
        "slakh-mt3-candidate-completion-v1-fast-r3-runtime-amendment.md"
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_name(path: Path) -> str:
    template_prefix = Path("scripts/slakh-mt3-cuda-bundle")
    try:
        return path.relative_to(template_prefix).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    entries = [
        (PROJECT_ROOT / relative, archive_name(relative))
        for relative in PATCH_FILES
    ]
    missing = [
        path.relative_to(PROJECT_ROOT).as_posix()
        for path, _ in entries
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing patch files: " + ", ".join(missing))
    checksums = "".join(
        f"{sha256_file(path)}  {name}\n" for path, name in entries
    )
    PATCH_PATH.unlink(missing_ok=True)
    with zipfile.ZipFile(
        PATCH_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path, name in entries:
            archive.write(path, name)
        archive.writestr("PATCH-SHA256SUMS", checksums)
    digest = sha256_file(PATCH_PATH)
    digest_path = PATCH_PATH.with_suffix(PATCH_PATH.suffix + ".sha256")
    digest_path.write_text(
        f"{digest}  {PATCH_PATH.name}\n",
        encoding="ascii",
    )
    print(
        f"{PATCH_PATH.name}\n"
        f"{digest_path.name}\n"
        f"sha256={digest}"
    )


if __name__ == "__main__":
    main()
