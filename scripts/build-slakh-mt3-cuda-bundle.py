from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

from stringtrace_ml.audit_basic_pitch_raw_activation import _candidate_groups
from stringtrace_ml.audit_slakh_mt3_candidate_completion import (
    AUDIT_VERSION,
    CALIBRATION_CACHE_MAPPING_SHA256,
    CALIBRATION_CACHE_SET_SHA256,
    CHECKPOINT_SHA256,
    FORMAL_MANIFEST_SHA256,
    PARTITION_SHA256,
    PREREGISTRATION_SHA256,
    load_frozen_inputs,
)
from stringtrace_ml.data_sources import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = PROJECT_ROOT / "apps/api/data/training"
TEMPLATE_ROOT = PROJECT_ROOT / "scripts/slakh-mt3-cuda-bundle"
OUTPUT_DIRECTORY = PROJECT_ROOT / "dist"
BUNDLE_NAME = "slakh-mt3-cuda-audit-v1-windows-py312-fast-r3-complete"
STAGING_ROOT = OUTPUT_DIRECTORY / f".{BUNDLE_NAME}.staging"
BUNDLE_ROOT = STAGING_ROOT / BUNDLE_NAME
ZIP_PATH = OUTPUT_DIRECTORY / f"{BUNDLE_NAME}.zip"
COPY_IGNORE = shutil.ignore_patterns(
    ".DS_Store",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.ps1",
)


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def copy_file(source: Path, relative_destination: Path) -> Path:
    destination = BUNDLE_ROOT / relative_destination
    link_or_copy(source, destination)
    return destination


def copy_source_tree() -> None:
    source = PROJECT_ROOT / "services/worker/stringtrace_ml"
    destination = BUNDLE_ROOT / "services/worker/stringtrace_ml"
    shutil.copytree(
        source,
        destination,
        ignore=COPY_IGNORE,
    )


def write_sha256sums() -> None:
    paths = sorted(
        path
        for path in BUNDLE_ROOT.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    )
    lines = []
    for index, path in enumerate(paths, start=1):
        lines.append(
            f"{sha256_file(path)}  {path.relative_to(BUNDLE_ROOT).as_posix()}\n"
        )
        if index % 50 == 0:
            print(f"checksummed {index}/{len(paths)} files", flush=True)
    (BUNDLE_ROOT / "SHA256SUMS").write_text(
        "".join(lines),
        encoding="ascii",
    )


def write_zip() -> None:
    ZIP_PATH.unlink(missing_ok=True)
    paths = sorted(path for path in BUNDLE_ROOT.rglob("*") if path.is_file())
    with zipfile.ZipFile(
        ZIP_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=1,
        allowZip64=True,
    ) as archive:
        for index, path in enumerate(paths, start=1):
            relative = path.relative_to(BUNDLE_ROOT)
            archive.write(path, relative.as_posix())
            if index % 50 == 0:
                print(f"archived {index}/{len(paths)} files", flush=True)


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(STAGING_ROOT, ignore_errors=True)
    BUNDLE_ROOT.mkdir(parents=True)

    shutil.copytree(
        TEMPLATE_ROOT,
        BUNDLE_ROOT,
        dirs_exist_ok=True,
        ignore=COPY_IGNORE,
    )
    copy_source_tree()
    copy_file(
        PROJECT_ROOT
        / "apps/api/data/training/.model-audit-v1/wheels/"
        "mt3_infer-0.2.0-py3-none-any.whl",
        Path("wheels/mt3_infer-0.2.0-py3-none-any.whl"),
    )
    checkpoint_source = (
        TRAINING_ROOT / ".model-audit-v1/models/slakh_f1_0.65.pth"
    )
    copy_file(
        checkpoint_source,
        Path("training/.model-audit-v1/models/slakh_f1_0.65.pth"),
    )
    preregistration_source = (
        PROJECT_ROOT
        / "docs/slakh-mt3-candidate-completion-v1-preregistration.md"
    )
    copy_file(
        preregistration_source,
        Path("docs/slakh-mt3-candidate-completion-v1-preregistration.md"),
    )
    copy_file(
        PROJECT_ROOT
        / "docs/"
        "slakh-mt3-candidate-completion-v1-fast-r3-runtime-amendment.md",
        Path(
            "docs/"
            "slakh-mt3-candidate-completion-v1-fast-r3-runtime-amendment.md"
        ),
    )
    manifest_source = (
        TRAINING_ROOT / "governed-v1/formal-training-manifest-v3.jsonl"
    )
    copy_file(
        manifest_source,
        Path("training/governed-v1/formal-training-manifest-v3.jsonl"),
    )

    inputs = load_frozen_inputs(
        TRAINING_ROOT,
        preregistration_source,
        checkpoint_source,
    )
    audio_index = []
    cache_index = []
    cache_mapping_entries = []
    audio_bytes = 0
    cache_bytes = 0
    for index, record in enumerate(inputs.calibration_records, start=1):
        relative_audio = record.audio_path.relative_to(TRAINING_ROOT)
        destination = copy_file(
            record.audio_path,
            Path("training") / relative_audio,
        )
        source_stat = record.audio_path.stat()
        audio_bytes += source_stat.st_size
        audio_index.append(
            {
                "path": destination.relative_to(BUNDLE_ROOT).as_posix(),
                "size": source_stat.st_size,
                "mtime_ns": source_stat.st_mtime_ns,
                "sha256": record.audio_sha256,
            }
        )
        groups = _candidate_groups(
            record.annotation,
            manifest_path=inputs.manifest_path,
            candidate_cache_directory=inputs.candidate_cache_directory,
            training_root=inputs.training_root,
            cache_path_override=inputs.candidate_cache_paths[
                record.audio_sha256
            ],
        )
        relative_cache = (
            Path("training/governed-v1/.basic-pitch-cache")
            / groups.cache_path.name
        )
        copy_file(groups.cache_path, relative_cache)
        cache_bytes += groups.cache_path.stat().st_size
        cache_index.append(
            {
                "path": relative_cache.as_posix(),
                "size": groups.cache_path.stat().st_size,
                "sha256": groups.cache_sha256,
            }
        )
        cache_mapping_entries.append(
            {
                "audio_sha256": record.audio_sha256,
                "cache_name": groups.cache_path.name,
                "cache_sha256": groups.cache_sha256,
            }
        )
        if index % 25 == 0:
            print(f"staged {index}/268 calibration records", flush=True)

    (BUNDLE_ROOT / "input-index.json").write_text(
        json.dumps(
            {
                "version": AUDIT_VERSION,
                "audio": audio_index,
                "candidate_caches": cache_index,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (BUNDLE_ROOT / "bundle-manifest.json").write_text(
        json.dumps(
            {
                "version": AUDIT_VERSION,
                "calibration_tracks": len(audio_index),
                "calibration_audio_bytes": audio_bytes,
                "candidate_cache_files": len(cache_index),
                "candidate_cache_bytes": cache_bytes,
                "identities": {
                    "preregistration_sha256": PREREGISTRATION_SHA256,
                    "formal_manifest_sha256": FORMAL_MANIFEST_SHA256,
                    "partition_sha256": PARTITION_SHA256,
                    "calibration_cache_set_sha256": (
                        CALIBRATION_CACHE_SET_SHA256
                    ),
                    "calibration_cache_mapping_sha256": (
                        CALIBRATION_CACHE_MAPPING_SHA256
                    ),
                    "checkpoint_sha256": CHECKPOINT_SHA256,
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    cache_mapping_path = (
        BUNDLE_ROOT
        / "training/governed-v1/"
        "slakh-mt3-calibration-cache-index-v1.json"
    )
    cache_mapping_path.parent.mkdir(parents=True, exist_ok=True)
    cache_mapping_path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": sorted(
                    cache_mapping_entries,
                    key=lambda entry: entry["audio_sha256"],
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    write_sha256sums()
    write_zip()
    zip_sha256 = sha256_file(ZIP_PATH)
    ZIP_PATH.with_suffix(ZIP_PATH.suffix + ".sha256").write_text(
        f"{zip_sha256}  {ZIP_PATH.name}\n",
        encoding="ascii",
    )
    shutil.rmtree(STAGING_ROOT)
    print(
        json.dumps(
            {
                "zip": ZIP_PATH.name,
                "bytes": ZIP_PATH.stat().st_size,
                "sha256": zip_sha256,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
