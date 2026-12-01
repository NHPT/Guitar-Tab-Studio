"""Bounded, resumable acquisition of the four approved Guitar-TECHS archives."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from .download_guitarset import byte_ranges, validate_content_range


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_URL = "https://zenodo.org/api/records/14963133"
RESERVE_BYTES = 1024**3


@dataclass(frozen=True)
class ArchiveSpec:
    name: str
    size: int
    md5: str

    @property
    def url(self) -> str:
        return f"https://zenodo.org/records/14963133/files/{self.name}?download=1"


ARCHIVES = (
    ArchiveSpec("P1_chords.zip", 981_741_162, "be9ef8bbdceb1912d565254e607a6d94"),
    ArchiveSpec("P1_scales.zip", 453_349_723, "9c0b98e8fb42a522df727ea8bf545e4f"),
    ArchiveSpec("P2_chords.zip", 1_150_819_056, "eb6f74dd19162237189281688ad7ad2e"),
    ArchiveSpec("P2_scales.zip", 471_254_783, "96664853872f51e5f8aa4447313b7cf5"),
)


def project_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError("Path must stay inside the current project")
    return resolved


def digests(path: Path) -> dict[str, str]:
    result = {name: hashlib.new(name) for name in ("md5", "sha256")}
    with project_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            for digest in result.values():
                digest.update(block)
    return {name: digest.hexdigest() for name, digest in result.items()}


def write_json(path: Path, value: object) -> None:
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = project_path(path.with_name(path.name + ".writing"))
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verify_source(document: dict[str, object]) -> None:
    metadata = document.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("license") != {"id": "cc-by-4.0"}:
        raise ValueError("Official artifact license is not the approved CC BY 4.0")
    if document.get("id") != 14963133:
        raise ValueError("Unexpected official record identity")
    files = document.get("files")
    if not isinstance(files, list):
        raise ValueError("Official file inventory is missing")
    inventory = {item["key"]: item for item in files if isinstance(item, dict) and "key" in item}
    for spec in ARCHIVES:
        actual = inventory.get(spec.name, {})
        if actual.get("size") != spec.size or actual.get("checksum") != f"md5:{spec.md5}":
            raise ValueError(f"Official identity mismatch: {spec.name}")


def fetch_range(spec: ArchiveSpec, directory: Path, start: int, end: int) -> Path:
    destination = project_path(directory / f"{start}-{end}.chunk")
    command = [
        "curl", "-q", "--fail", "--location", "--silent", "--show-error",
        "--connect-timeout", "20", "--max-time", "180",
        "--max-filesize", str(end - start + 1), "--range", f"{start}-{end}",
        "--output", str(destination), "--write-out",
        "%{http_code}\t%{size_download}\t%header{content-range}", spec.url,
    ]
    errors: list[str] = []
    for attempt in range(4):
        destination.unlink(missing_ok=True)
        result = subprocess.run(command, capture_output=True, text=True)
        try:
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or "curl failed")
            fields = result.stdout.strip().split("\t", 2)
            if len(fields) != 3 or fields[0] != "206":
                raise RuntimeError("Range server did not return HTTP 206")
            validate_content_range(fields[2], start=start, end=end, total=spec.size)
            if int(float(fields[1])) != end - start + 1:
                raise RuntimeError("Downloaded byte count differs from requested range")
            if destination.stat().st_size != end - start + 1:
                raise RuntimeError("Downloaded chunk has an incorrect size")
            return destination
        except (ValueError, RuntimeError, OSError) as error:
            errors.append(str(error))
            destination.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{spec.name} range {start}-{end} failed: {'; '.join(errors)}")


def acquire(spec: ArchiveSpec, directory: Path, *, workers: int, chunk_size: int) -> dict[str, object]:
    destination = project_path(directory / spec.name)
    if destination.exists():
        actual = digests(destination)
        if destination.stat().st_size != spec.size or actual["md5"] != spec.md5:
            raise ValueError(f"Existing {spec.name} fails identity verification")
        print(f"{spec.name}: already verified", flush=True)
        return {"name": spec.name, "size_bytes": spec.size, "published_md5": spec.md5,
                "local_sha256": actual["sha256"]}
    partial = project_path(directory / (spec.name + ".partial"))
    state_path = project_path(directory / (spec.name + ".resume.json"))
    parts = project_path(directory / ".parts" / spec.name)
    parts.mkdir(parents=True, exist_ok=True)
    state: dict[str, object] = {
        "name": spec.name, "size": spec.size, "md5": spec.md5,
        "chunk_size": chunk_size, "chunks": {},
    }
    if state_path.exists():
        restored = json.loads(state_path.read_text())
        if any(restored.get(key) != state[key] for key in ("name", "size", "md5", "chunk_size")):
            raise ValueError("Resume state does not match the frozen download identity")
        state = restored
    chunks = state.get("chunks")
    if not isinstance(chunks, dict):
        raise ValueError("Invalid resumable chunk ledger")
    ranges = byte_ranges(spec.size, chunk_size)
    completed = 0
    missing = []
    with partial.open("r+b" if partial.exists() else "w+b") as output:
        output.truncate(spec.size)
        for start, end in ranges:
            key = str(start)
            if key in chunks:
                output.seek(start)
                digest = hashlib.sha256(output.read(end - start + 1)).hexdigest()
                if chunks[key] == digest:
                    completed += end - start + 1
                    continue
                del chunks[key]
            missing.append((start, end))
        if shutil.disk_usage(directory).free < spec.size - completed + RESERVE_BYTES:
            raise RuntimeError("Insufficient project disk space for download plus 1 GiB reserve")
        write_json(state_path, state)
        print(f"{spec.name}: {completed / spec.size:.1%} restored; {len(missing)} ranges", flush=True)
        last_percent = int(100 * completed / spec.size) // 5
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(fetch_range, spec, parts, start, end): (start, end)
                for start, end in missing
            }
            try:
                for future in as_completed(futures):
                    start, end = futures[future]
                    chunk_path = future.result()
                    data = chunk_path.read_bytes()
                    output.seek(start)
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                    chunks[str(start)] = hashlib.sha256(data).hexdigest()
                    write_json(state_path, state)
                    chunk_path.unlink()
                    completed += len(data)
                    percent = int(100 * completed / spec.size) // 5
                    if percent > last_percent:
                        print(f"{spec.name}: {completed / spec.size:.1%}", flush=True)
                        last_percent = percent
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
    actual = digests(partial)
    if actual["md5"] != spec.md5:
        raise ValueError(f"{spec.name} final MD5 mismatch; archive remains quarantined")
    os.replace(partial, destination)
    state_path.unlink()
    if not any(parts.iterdir()):
        parts.rmdir()
    print(f"{spec.name}: exact size and MD5 verified", flush=True)
    return {"name": spec.name, "size_bytes": spec.size, "published_md5": spec.md5,
            "local_sha256": actual["sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--source-record", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-mib", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or not 1 <= args.chunk_mib <= 16:
        parser.error("workers and chunk MiB must be within 1..16")
    directory = project_path(args.output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    source_record = project_path(args.source_record)
    verify_source(json.loads(source_record.read_text()))
    records = []
    for spec in ARCHIVES:
        records.append(acquire(spec, directory, workers=args.workers, chunk_size=args.chunk_mib * 1024**2))
        write_json(args.report, {
            "schema_version": 1, "kind": "guitar-techs-polyphonic-archive-acquisition",
            "source_url": SOURCE_URL, "license": "CC-BY-4.0",
            "source_record_sha256": digests(source_record)["sha256"],
            "archives": records, "passed": len(records) == len(ARCHIVES),
        })


if __name__ == "__main__":
    main()
