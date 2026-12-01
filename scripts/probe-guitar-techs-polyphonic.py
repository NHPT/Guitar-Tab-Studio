"""Inspect bounded official ZIP/MIDI samples, never admit them as training data."""
from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/worker"))
from stringtrace_ml.download_guitar_techs_polyphonic import ARCHIVES, project_path, write_json


def directory_entries(data: bytes, total: int) -> list[dict[str, object]]:
    marker = data.rfind(b"PK\x05\x06")
    if marker < 0:
        raise ValueError("ZIP directory end is missing")
    end = struct.unpack_from("<4s4H2IH", data, marker)
    offset = end[6] - (total - len(data))
    if offset < 0 or end[4] != end[3]:
        raise ValueError("ZIP directory is outside bounded sample or spans volumes")
    entries = []
    while data[offset:offset + 4] == b"PK\x01\x02":
        fields = struct.unpack_from("<4s6H3I5H2I", data, offset)
        name_length, extra_length, comment_length = fields[10:13]
        name = data[offset + 46:offset + 46 + name_length].decode("utf-8")
        entries.append({
            "name": name, "crc32": fields[7], "compressed_bytes": fields[8],
            "expanded_bytes": fields[9], "header_offset": fields[16],
        })
        offset += 46 + name_length + extra_length + comment_length
    if len(entries) != end[4]:
        raise ValueError("ZIP directory entry count mismatch")
    return entries


def fetch_sample(spec, entry: dict[str, object]) -> bytes:
    offset = int(entry["header_offset"])
    size = int(entry["compressed_bytes"])
    if size > 1024**2:
        raise ValueError("MIDI probe exceeds its bounded size")
    temporary = project_path(Path(".tmp") / (spec.name + ".midi-probe.bin"))
    result = subprocess.run([
        "curl", "-q", "--fail", "--location", "--silent", "--show-error",
        "--connect-timeout", "15", "--max-time", "45", "--max-filesize", str(size + 65536),
        "--range", f"{offset}-{min(spec.size - 1, offset + size + 65535)}",
        "--output", str(temporary), spec.url,
    ], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    data = temporary.read_bytes()
    header = struct.unpack_from("<4s5H3I2H", data)
    if header[0] != b"PK\x03\x04":
        raise ValueError("Range does not begin with the selected ZIP member")
    start = 30 + header[-2] + header[-1]
    payload = data[start:start + size]
    decoded = zlib.decompress(payload, -15) if header[3] == 8 else payload
    if len(decoded) != entry["expanded_bytes"] or zlib.crc32(decoded) != entry["crc32"]:
        raise ValueError("MIDI sample does not match the directory identity")
    return decoded


def main() -> None:
    inventories = {}
    probes = []
    for spec in ARCHIVES:
        label = spec.name.removesuffix(".zip").replace("_", "-")
        entries = directory_entries(
            project_path(Path(".tmp") / (label + "-zip-directory.bin")).read_bytes(), spec.size,
        )
        midi = [entry for entry in entries if "/midi/midi_" in str(entry["name"])
                and str(entry["name"]).endswith(".mid") and not str(entry["name"]).startswith("__MACOSX/")]
        labels = {Path(str(entry["name"])).stem.removeprefix("midi_") for entry in midi}
        inventories[label] = labels
        # P2 sample values are not opened, even for this smoke probe.
        if label.startswith("P1-"):
            entry = sorted(midi, key=lambda value: str(value["name"]))[0]
            payload = fetch_sample(spec, entry)
            midi_object = pretty_midi.PrettyMIDI(io.BytesIO(payload))
            probes.append({
                "archive": spec.name, "member": entry["name"],
                "instruments": [{"name": instrument.name, "notes": len(instrument.notes),
                                 "pitch_range": ([min(n.pitch for n in instrument.notes),
                                                  max(n.pitch for n in instrument.notes)]
                                                 if instrument.notes else [])}
                                for instrument in midi_object.instruments],
            })
    report = {
        "kind": "unadmitted-bounded-official-zip-probe",
        "archive_identity_verified": False,
        "content": {
            kind: {
                "P1_exercises": len(inventories["P1-" + kind]),
                "P2_exercises": len(inventories["P2-" + kind]),
                "shared_exercises": len(inventories["P1-" + kind] & inventories["P2-" + kind]),
            } for kind in ("chords", "scales")
        },
        "P1_midi_probes": probes,
        "model_metrics_observed": False, "P2_quality_observed": False,
    }
    write_json(Path(".tmp/guitar-techs-polyphonic-probe.json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
