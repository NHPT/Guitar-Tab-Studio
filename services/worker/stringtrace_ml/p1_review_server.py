"""Local P1 human-review workspace. No model, P2 audio, or training admission."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import secrets
import threading
import zipfile

import numpy as np
import soundfile as sf

from .download_guitar_techs_polyphonic import digests, project_path
from .pitch_completion_v2_data import safe_zip_members
from .pitch_completion_v2_gate_audit import (
    COMPLETENESS_CHECKS, audit_review_materials, completeness_template,
    evaluate_completeness, evaluate_manual_review,
)


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def atomic_bytes(path: Path, data: bytes) -> None:
    path = project_path(path)
    temporary = project_path(path.with_name(path.name + ".writing-" + secrets.token_hex(6)))
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ReviewStore:
    def __init__(self, review: Path, contract: Path, archives: Path, evidence: Path):
        self.review, self.contract, self.archives, self.evidence = map(
            project_path, (review, contract, archives, evidence),
        )
        self.lock = threading.RLock()
        self.token = secrets.token_urlsafe(32)
        self.csv_path = project_path(self.review / "manual-review.completed.csv")
        self.full_path = project_path(self.evidence / "P1-completeness-review.completed.json")
        self.attestation_path = project_path(self.evidence / "review-attestation.completed.json")
        acquisition_path = project_path(self.contract / "data-acquisition-audit.json")
        acquisition = json.loads(acquisition_path.read_text())
        recipe = json.loads((self.review / "review-recipe.json").read_text())
        if recipe["source_contract_sha256"] != digests(acquisition_path)["sha256"]:
            raise ValueError("Review source contract changed")
        for name in ("raw-recordings.jsonl", "alignment-corrections.jsonl"):
            if digests(self.contract / name)["sha256"] != acquisition["outputs"][name]:
                raise ValueError("Frozen P1 source index changed")
        if (
            recipe["raw_index_sha256"] != acquisition["outputs"]["raw-recordings.jsonl"]
            or recipe["correction_index_sha256"] != acquisition["outputs"]["alignment-corrections.jsonl"]
        ):
            raise ValueError("Review recipe and P1 contract differ")
        self.recordings = {}
        for line in (self.contract / "raw-recordings.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["proposed_role"] == "P1-training-eligible":
                if row.get("performer_id") != "P1" or not row["recording_id"].startswith("guitar-techs:P1:"):
                    raise ValueError("Unexpected role in P1 review")
                self.recordings[row["recording_id"]] = row
        self.full_baseline = completeness_template(list(self.recordings.values()))
        self.full = (
            json.loads(self.full_path.read_text()) if self.full_path.exists()
            else copy.deepcopy(self.full_baseline)
        )
        evaluate_completeness(self.full_baseline, self.full)
        by_identity = {(row["recording_id"], row["modality"]): row for row in self.full}
        self.full = [by_identity[(row["recording_id"], row["modality"])] for row in self.full_baseline]
        corrections = {}
        for line in (self.contract / "alignment-corrections.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["recording_id"] in self.recordings:
                    corrections[(row["recording_id"], row["modality"])] = row
        self.corrections = corrections
        self.baseline = self.read_csv(self.review / "manual-review.csv")
        if not self.csv_path.exists():
            atomic_bytes(self.csv_path, (self.review / "manual-review.csv").read_bytes())
        self.rows = self.read_csv(self.csv_path)
        self.durations = {
            row["sample_id"]: float(sf.info(project_path(self.review / row["clip_file"])).duration)
            for row in self.baseline
        }
        audit_review_materials(
            self.review, self.csv_path,
            self.attestation_path if self.attestation_path.exists() else None,
        )
        evaluate_completeness(self.full_baseline, self.full)
        self.views = {str(index): row for index, row in enumerate(self.full_baseline)}
        for row in self.baseline:
            if row["recording_id"] not in self.recordings:
                raise ValueError("Listening sample is outside the P1 source contract")
            recording = self.recordings[row["recording_id"]]
            view = next(v for v in recording["views"] if v["modality"] == row["modality"])
            if row["source_audio_sha256"] != view["audio_sha256"]:
                raise ValueError("Listening sample and complete source identity differ")
        # Verify only P1 archives; P2 archive audio is never opened.
        for name in sorted({row["archive"] for row in self.full_baseline}):
            if not name.startswith("P1_"):
                raise ValueError("Archive outside P1 scope")
            archive = project_path(self.archives / name)
            expected = next(row["archive_sha256"] for row in self.recordings.values() if row["archive"] == name)
            if digests(archive)["sha256"] != expected:
                raise ValueError("P1 archive hash changed")
            with zipfile.ZipFile(archive) as zipped:
                infos = {info.filename: info for info in safe_zip_members(zipped)}
                for view in self.full_baseline:
                    if view["archive"] == name and (
                        view["member"] not in infos or infos[view["member"]].file_size > 512 * 1024**2
                    ):
                        raise ValueError("P1 audio member is missing or too large")
        self.envelopes = {}
        self.verified_views = set()

    @staticmethod
    def read_csv(path: Path) -> list[dict[str, str]]:
        with project_path(path).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    @staticmethod
    def csv_bytes(rows: list[dict[str, str]]) -> bytes:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return stream.getvalue().encode("utf-8-sig")

    def attestation(self) -> dict[str, object] | None:
        return json.loads(self.attestation_path.read_text()) if self.attestation_path.exists() else None

    def gates(self, rows=None, full=None, attestation=None, csv_sha=None):
        return {
            "alignment": evaluate_manual_review(
                self.baseline, self.rows if rows is None else rows, self.durations,
                self.attestation() if attestation is None else attestation,
                digests(self.csv_path)["sha256"] if csv_sha is None else csv_sha,
            ) | {
                "kind": "pitch-completion-v2-P1-manual-alignment-gate",
                "scope": "P1-training-candidates-only",
                "G1_passed": False, "CPU_training_permitted": False,
                "P2_quality_metrics_observed": False,
                "clip_and_waveform_hashes_verified": len(self.baseline),
            },
            "completeness": evaluate_completeness(
                self.full_baseline, self.full if full is None else full,
            ),
            "G1_passed": False, "CPU_training_permitted": False, "GPU_training_permitted": False,
        }

    def state(self):
        with self.lock:
            return {
                "token": self.token, "revision": self.revision(),
                "samples": [
                    {key: value for key, value in row.items() if key not in (
                        "clip_file", "waveform_file", "clip_sha256", "waveform_sha256", "source_audio_sha256",
                    )} | {"clip_duration": self.durations[row["sample_id"]]}
                    for row in self.rows
                ],
                "views": [
                    {key: row[key] for key in (
                        "recording_id", "modality", "duration", "reviewer", "decision",
                        "human_audio_review_confirmed", "issues", "notes", *COMPLETENESS_CHECKS,
                    )} | {"id": str(index)}
                    for index, row in enumerate(self.full)
                ],
                "gates": self.gates(),
                "manual_review_required_for_training": False,
                "training": self.training_status(),
            }

    def training_status(self):
        path = project_path(self.contract.parent.parent / "pitch-completion-v2-run" / "status.json")
        if not path.exists():
            return {"state": "not-started"}
        status = json.loads(path.read_text())
        return {key: status.get(key) for key in (
            "state", "stage", "CPU_training_started", "GPU_training_started",
            "optimizer_steps", "epoch", "timestamp", "G2_passed", "G3_passed",
        )}

    def revision(self) -> str:
        self.refresh_from_disk()
        return hashlib.sha256(
            self.csv_path.read_bytes() + json_bytes(self.full) + json_bytes(self.attestation()),
        ).hexdigest()

    def refresh_from_disk(self):
        """A second tab or a separate reviewer edit must not be silently overwritten."""
        with self.lock:
            rows = self.read_csv(self.csv_path)
            evaluate_manual_review(
                self.baseline, rows, self.durations, self.attestation(),
                digests(self.csv_path)["sha256"],
            )
            full = (
                json.loads(self.full_path.read_text()) if self.full_path.exists()
                else copy.deepcopy(self.full_baseline)
            )
            evaluate_completeness(self.full_baseline, full)
            by_identity = {(row["recording_id"], row["modality"]): row for row in full}
            self.rows = rows
            self.full = [by_identity[(row["recording_id"], row["modality"])] for row in self.full_baseline]

    def save(self, payload: dict[str, object]):
        with self.lock:
            if payload.get("revision") != self.revision():
                raise ValueError("页面结果已更新，请重新载入后保存")
            if payload.get("human_confirmed") is not True:
                raise ValueError("保存前需要明确确认人工审阅")
            mode = payload.get("mode")
            edited = copy.deepcopy(self.rows if mode == "alignment" else self.full)
            if mode == "alignment":
                row = next((row for row in edited if row["sample_id"] == payload.get("id")), None)
                fields = ("reviewed_audio_onset_seconds", "reviewer", "decision", "notes")
            elif mode == "completeness":
                row = next((row for index, row in enumerate(edited) if str(index) == payload.get("id")), None)
                fields = ("reviewer", "decision", "issues", "notes", *COMPLETENESS_CHECKS)
            else:
                raise ValueError("Unknown review mode")
            if row is None:
                raise ValueError("Unknown P1 review record")
            changes = payload.get("changes")
            if not isinstance(changes, dict) or set(changes) != set(fields):
                raise ValueError("Review fields differ from the editable contract")
            if not isinstance(changes["decision"], str) or changes["decision"] not in ("approve", "reject", "unresolved"):
                raise ValueError("请选择明确审核结论")
            if not isinstance(changes["reviewer"], str) or not changes["reviewer"].strip():
                raise ValueError("请填写审核者")
            if not isinstance(changes["notes"], str) or len(changes["notes"]) > 10000:
                raise ValueError("Notes must be text within 10000 characters")
            if mode == "alignment":
                if not isinstance(changes["reviewed_audio_onset_seconds"], str):
                    raise ValueError("Observed onset must be explicit text")
            elif (
                any(type(changes[field]) is not bool for field in COMPLETENESS_CHECKS)
                or not isinstance(changes["issues"], list)
                or any(not isinstance(issue, str) or not issue.strip() for issue in changes["issues"])
            ):
                raise ValueError("完整性检查或问题记录格式无效")
            row.update(changes)
            row["reviewer"] = row["reviewer"].strip()
            if mode == "alignment":
                data = self.csv_bytes(edited)
                evaluate_manual_review(
                    self.baseline, edited, self.durations, self.attestation(),
                    hashlib.sha256(data).hexdigest(),
                )
                atomic_bytes(self.csv_path, data)
                self.rows = edited
            else:
                row["human_audio_review_confirmed"] = True
                evaluate_completeness(self.full_baseline, edited)
                atomic_bytes(self.full_path, json_bytes(edited))
                self.full = edited
            self.persist_gates(self.gates())
            return self.state()

    def export(self, payload):
        with self.lock:
            if payload.get("revision") != self.revision():
                raise ValueError("页面结果已更新，请重新载入")
            if payload.get("human_confirmed") is not True:
                raise ValueError("导出前需要明确确认人工观测声明")
            preflight = self.gates()["alignment"]
            if preflight["pending"] or preflight["rejected_or_unresolved"]:
                raise ValueError("全部起音样本确认通过后才能导出完整审核声明")
            attestation = {
                "method": "human-audio-and-waveform-review", "human_observations_confirmed": True,
                "review_csv_sha256": digests(self.csv_path)["sha256"],
                "reviewers": sorted({row["reviewer"] for row in self.rows}),
                "review_completed_at": datetime.now(timezone.utc).isoformat(),
            }
            gates = self.gates(attestation=attestation)
            atomic_bytes(self.attestation_path, json_bytes(attestation))
            self.persist_gates(gates)
            return {
                "attestation": attestation, "gates": gates,
                "completeness_review_sha256": (
                    digests(self.full_path)["sha256"] if self.full_path.exists() else None
                ),
            }

    def persist_gates(self, gates):
        atomic_bytes(self.evidence / "P1-manual-review-gate.json", json_bytes(gates["alignment"]))
        atomic_bytes(self.evidence / "P1-completeness-review-gate.json", json_bytes(gates["completeness"]))
        self.sync_progress(gates)

    def sync_progress(self, gates):
        progress_path = project_path(self.evidence / "gate-progress-audit.json")
        if not progress_path.exists():
            return
        progress = json.loads(progress_path.read_text())
        progress["P1_manual_alignment"] = gates["alignment"]
        progress["P1_full_annotation_review"] = gates["completeness"]
        for name in ("P1-manual-review-gate.json", "P1-completeness-review-gate.json"):
            progress["supporting_report_sha256"][name] = digests(self.evidence / name)["sha256"]
        atomic_bytes(progress_path, json_bytes(progress))

    def clip(self, sample_id: str) -> Path:
        row = next((row for row in self.baseline if row["sample_id"] == sample_id), None)
        if row is None:
            raise ValueError("Unknown P1 listening sample")
        return project_path(self.review / row["clip_file"])

    def view(self, view_id: str):
        if view_id not in self.views:
            raise ValueError("Unknown P1 source audio")
        return self.views[view_id]

    def open_view(self, view_id: str):
        row = self.view(view_id)
        archive = zipfile.ZipFile(project_path(self.archives / row["archive"]))
        return archive, archive.open(row["member"])

    def verify_view(self, view_id: str):
        with self.lock:
            if view_id in self.verified_views:
                return
            archive, stream = self.open_view(view_id)
            try:
                identity = hashlib.sha256()
                while chunk := stream.read(1024 * 512):
                    identity.update(chunk)
                if identity.hexdigest() != self.view(view_id)["source_audio_sha256"]:
                    raise ValueError("P1 source audio member hash differs")
                self.verified_views.add(view_id)
            finally:
                stream.close()
                archive.close()

    @staticmethod
    def envelope(stream):
        with sf.SoundFile(stream) as audio:
            duration = audio.frames / audio.samplerate
            size = max(1, math.ceil(audio.frames / 1400))
            values = [
                float(np.max(np.abs(block))) if block.size else 0.0
                for block in audio.blocks(blocksize=size, dtype="float32", always_2d=True)
            ]
            return {"duration": duration, "peaks": values}

    def waveform(self, mode: str, identity: str):
        key = (mode, identity)
        with self.lock:
            if key in self.envelopes:
                return self.envelopes[key]
        if mode == "alignment":
            result = self.envelope(self.clip(identity))
        elif mode == "completeness":
            self.verify_view(identity)
            archive, stream = self.open_view(identity)
            try:
                result = self.envelope(stream)
            finally:
                stream.close()
                archive.close()
        else:
            raise ValueError("Unknown waveform mode")
        with self.lock:
            self.envelopes[key] = result
        return result

    def annotations(self, view_id: str):
        view = self.view(view_id)
        recording = self.recordings[view["recording_id"]]
        correction = self.corrections[(view["recording_id"], view["modality"])]
        return {
            "raw_events": recording["raw_events"],
            "correction": correction,
        }


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "P1Review"

    def log_message(self, *_):
        pass

    @property
    def store(self) -> ReviewStore:
        return self.server.store

    def allowed(self) -> bool:
        expected = f"127.0.0.1:{self.server.server_port}"
        return (
            self.headers.get("Host") == expected
            and self.headers.get("Origin", f"http://{expected}") == f"http://{expected}"
            and self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")
        )

    def reply(self, data: bytes, kind="application/json; charset=utf-8", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self'; "
                         "media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def media(self, stream, total: int):
        start, end, code = 0, total - 1, 200
        value = self.headers.get("Range")
        if value:
            try:
                if not value.startswith("bytes=") or "," in value:
                    raise ValueError()
                left, right = value[6:].split("-", 1)
                if left:
                    start = int(left)
                    end = min(int(right), total - 1) if right else total - 1
                else:
                    suffix = int(right)
                    if suffix <= 0:
                        raise ValueError()
                    start = max(0, total - suffix)
                if start < 0 or start > end or start >= total:
                    raise ValueError()
            except (ValueError, TypeError):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        stream.seek(start)
        self.send_response(code)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.end_headers()
        remaining = end - start + 1
        while remaining:
            chunk = stream.read(min(512 * 1024, remaining))
            if not chunk:
                break
            self.wfile.write(chunk)
            remaining -= len(chunk)

    def do_GET(self):
        if not self.allowed():
            self.reply(json_bytes({"error": "Local origin required"}), code=403)
            return
        path = self.path.split("?", 1)[0]
        try:
            assets = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/review.js": ("review.js", "application/javascript; charset=utf-8"),
                "/review.css": ("review.css", "text/css; charset=utf-8"),
            }
            if path in assets:
                filename, kind = assets[path]
                self.reply(project_path(Path(__file__).parent / "p1_review_ui" / filename).read_bytes(), kind)
            elif path == "/api/state":
                self.reply(json_bytes(self.store.state()))
            elif path.startswith("/api/waveform/"):
                mode, identity = path.removeprefix("/api/waveform/").split("/", 1)
                self.reply(json_bytes(self.store.waveform(mode, identity)))
            elif path.startswith("/api/annotations/"):
                self.reply(json_bytes(self.store.annotations(path.removeprefix("/api/annotations/"))))
            elif path.startswith("/media/clip/"):
                clip = self.store.clip(path.removeprefix("/media/clip/"))
                with clip.open("rb") as stream:
                    self.media(stream, clip.stat().st_size)
            elif path.startswith("/media/view/"):
                identity = path.removeprefix("/media/view/")
                self.store.verify_view(identity)
                archive, stream = self.store.open_view(identity)
                try:
                    self.media(stream, archive.getinfo(self.store.view(identity)["member"]).file_size)
                finally:
                    stream.close()
                    archive.close()
            else:
                self.reply(json_bytes({"error": "Resource not found"}), code=404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, KeyError, OSError) as error:
            self.reply(json_bytes({"error": str(error) if isinstance(error, ValueError) else "P1 resource unavailable"}), code=400)

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Review-Token") != self.store.token:
            self.reply(json_bytes({"error": "Local review token required"}), code=403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 65536 or not self.headers.get("Content-Type", "").startswith("application/json"):
                raise ValueError("Invalid review request")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Review request must be an object")
            if self.path == "/api/save":
                self.reply(json_bytes(self.store.save(payload)))
            elif self.path == "/api/export":
                self.reply(json_bytes(self.store.export(payload)))
            else:
                self.reply(json_bytes({"error": "Resource not found"}), code=404)
        except (ValueError, KeyError, TypeError) as error:
            self.reply(json_bytes({"error": str(error)}), code=400)


def make_server(store: ReviewStore, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), ReviewHandler)
    server.daemon_threads = True
    server.store = store
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("apps/api/data/training/guitar-techs-polyphonic-v2"))
    parser.add_argument("--port", type=int, default=5192)
    args = parser.parse_args()
    root = project_path(args.root)
    store = ReviewStore(
        root / "P1-alignment-review", root / "contract", root / "archives", root / "gate-evidence",
    )
    server = make_server(store, args.port)
    print(json.dumps({
        "preview": f"http://127.0.0.1:{server.server_port}",
        "pending_onsets": store.gates()["alignment"]["pending"],
        "pending_full_views": store.gates()["completeness"]["pending"],
        "P2_audio_accessible": False, "training_started": False,
    }), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
