"""Use isolated generated audio to verify P1 persistence and HTTP behavior."""
from __future__ import annotations

import copy
import hashlib
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import soundfile as sf

from stringtrace_ml.download_guitar_techs_polyphonic import project_path
from stringtrace_ml.p1_review_server import ReviewStore, json_bytes, make_server
from stringtrace_ml.pitch_completion_v2_gate_audit import (
    IMMUTABLE_REVIEW_FIELDS, parent_metadata_exposure,
)


def identity(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fixture(root: Path) -> dict[str, Path]:
    paths = {key: root / key for key in ("review", "contract", "archives", "evidence")}
    for path in paths.values():
        path.mkdir()
    stream = io.BytesIO()
    sf.write(stream, np.sin(np.arange(4000) * .1).astype(np.float32) * .2, 20000, format="WAV")
    audio = stream.getvalue()
    archive = paths["archives"] / "P1_fixture.zip"
    views = []
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for modality in ("directinput", "micamp"):
            member = f"P1_fixture/audio/{modality}.wav"
            zipped.writestr(member, audio)
            views.append({
                "modality": modality, "member": member, "audio_sha256": identity(audio),
                "duration": .2,
            })
    recording = {
        "recording_id": "guitar-techs:P1:chords:fixture", "proposed_role": "P1-training-eligible",
        "performer_id": "P1", "archive": archive.name, "archive_sha256": identity(archive.read_bytes()),
        "midi_sha256": "synthetic-midi", "raw_events_sha256": "synthetic-events",
        "views": views, "raw_events": [{
            "raw_onset": .1, "raw_offset": .15, "string": 1, "fret": 0,
            "pitch": 64, "position_valid": True,
        }],
    }
    raw = paths["contract"] / "raw-recordings.jsonl"
    # JSONL keeps each record on one line.
    raw.write_text(json.dumps(recording) + "\n")
    correction = paths["contract"] / "alignment-corrections.jsonl"
    correction.write_text("\n".join(json.dumps({
        "recording_id": recording["recording_id"], "modality": view["modality"],
        "offset_seconds": 0,
    }) for view in views) + "\n")
    report = paths["contract"] / "data-acquisition-audit.json"
    report.write_bytes(json_bytes({
        "outputs": {path.name: identity(path.read_bytes()) for path in (raw, correction)},
    }))
    recipe = paths["review"] / "review-recipe.json"
    recipe.write_bytes(json_bytes({
        "source_contract_sha256": identity(report.read_bytes()),
        "raw_index_sha256": identity(raw.read_bytes()),
        "correction_index_sha256": identity(correction.read_bytes()),
    }))
    samples = []
    for index, view in enumerate(views):
        clip = paths["review"] / f"sample-{index}.wav"
        wave = paths["review"] / f"sample-{index}.png"
        clip.write_bytes(audio)
        wave.write_bytes(b"fixture-waveform-evidence")
        samples.append({
            **dict.fromkeys(IMMUTABLE_REVIEW_FIELDS, ""),
            "sample_id": f"sample-{index}", "recording_id": recording["recording_id"],
            "modality": view["modality"], "content_type": "chords",
            "raw_onset_seconds": ".1", "estimated_onset_seconds": ".1",
            "clip_start_seconds": "0", "clip_file": clip.name, "waveform_file": wave.name,
            "clip_sha256": identity(audio), "waveform_sha256": identity(wave.read_bytes()),
            "source_audio_sha256": identity(audio),
            "reviewed_audio_onset_seconds": "", "reviewer": "", "decision": "", "notes": "",
        })
    baseline = paths["review"] / "manual-review.csv"
    baseline.write_bytes(ReviewStore.csv_bytes(samples))
    (paths["review"] / "review-materials-audit.json").write_bytes(json_bytes({
        "blank_review_sha256": identity(baseline.read_bytes()),
        "recipe_sha256": identity(recipe.read_bytes()), "samples": len(samples),
    }))
    return paths


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        temporary = project_path(Path(".tmp"))
        temporary.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="p1-workspace-test-", dir=temporary)
        self.paths = fixture(Path(self.temporary.name))
        self.store = self.open_store()
        self.baseline = (self.paths["review"] / "manual-review.csv").read_bytes()

    def tearDown(self):
        self.temporary.cleanup()

    def open_store(self):
        return ReviewStore(**self.paths)

    def save_onset(self, index=0, value=".103", **extra):
        payload = {
            "mode": "alignment", "id": f"sample-{index}", "revision": self.store.revision(),
            "human_confirmed": True,
            "changes": {
                "reviewed_audio_onset_seconds": value, "reviewer": "fixture-reviewer",
                "decision": "approve", "notes": "generated fixture only",
            },
        }
        payload.update(extra)
        return self.store.save(payload)

    def test_blank_then_save_reload_and_keep_frozen_evidence(self):
        self.assertTrue(all(row["reviewed_audio_onset_seconds"] == "" for row in self.store.rows))
        result = self.save_onset()
        self.assertEqual(result["gates"]["alignment"]["pending"], 1)
        self.assertIsNone(result["gates"]["alignment"]["median_absolute_residual_seconds"])
        reopened = self.open_store()
        self.assertEqual(reopened.rows[0]["reviewed_audio_onset_seconds"], ".103")
        self.assertEqual((self.paths["review"] / "manual-review.csv").read_bytes(), self.baseline)
        self.assertFalse(result["gates"]["CPU_training_permitted"])

    def test_reject_bad_observations_confirmation_and_stale_revision(self):
        before = self.store.csv_path.read_bytes()
        for value in ("", "NaN", "Infinity", "-0.1", "0.201"):
            with self.assertRaises(ValueError):
                self.save_onset(value=value)
        with self.assertRaises(ValueError):
            self.save_onset(human_confirmed=False)
        with self.assertRaises(ValueError):
            self.save_onset(revision="old-page")
        self.assertEqual(self.store.csv_path.read_bytes(), before)

    def test_external_edit_reloads_and_rejects_stale_page(self):
        old_revision = self.store.revision()
        edited = copy.deepcopy(self.store.rows)
        edited[0].update({
            "reviewer": "second-fixture-reviewer", "decision": "approve",
            "reviewed_audio_onset_seconds": ".105",
        })
        self.store.csv_path.write_bytes(self.store.csv_bytes(edited))
        loaded = self.store.state()
        self.assertEqual(loaded["samples"][0]["reviewed_audio_onset_seconds"], ".105")
        with self.assertRaises(ValueError):
            self.save_onset(revision=old_revision)
        self.assertEqual(self.open_store().rows[0]["reviewer"], "second-fixture-reviewer")

    def test_complete_export_and_invalidate_after_edit(self):
        with self.assertRaises(ValueError):
            self.store.export({"revision": self.store.revision(), "human_confirmed": True})
        self.save_onset(0)
        self.save_onset(1)
        with self.assertRaises(ValueError):
            self.store.export({"revision": self.store.revision(), "human_confirmed": False})
        result = self.store.export({"revision": self.store.revision(), "human_confirmed": True})
        self.assertTrue(result["gates"]["alignment"]["human_attestation_verified"])
        self.assertTrue(result["gates"]["alignment"]["manual_alignment_gate_passed"])
        self.assertEqual(result["attestation"]["review_csv_sha256"], identity(self.store.csv_path.read_bytes()))
        self.assertFalse(result["gates"]["G1_passed"])
        self.assertTrue(self.open_store().gates()["alignment"]["human_attestation_verified"])
        self.save_onset(0, value=".104")
        self.assertFalse(self.store.gates()["alignment"]["human_attestation_verified"])
        self.assertIsNone(self.store.gates()["alignment"]["p95_absolute_residual_seconds"])

    def test_full_review_requires_all_checks_and_records_issues(self):
        checks = {
            "missed_notes_reviewed": True, "extra_notes_reviewed": True,
            "repeated_attacks_reviewed": True, "string_fret_positions_reviewed": True,
        }
        changes = {"reviewer": "fixture-reviewer", "decision": "approve", "issues": [], "notes": "", **checks}
        payload = {
            "mode": "completeness", "id": "0", "revision": self.store.revision(),
            "human_confirmed": True, "changes": changes,
        }
        changes["missed_notes_reviewed"] = False
        with self.assertRaises(ValueError):
            self.store.save(payload)
        changes["missed_notes_reviewed"] = True
        changes["issues"] = ["fixture missing note at .1"]
        with self.assertRaises(ValueError):
            self.store.save(payload)
        changes["decision"] = "reject"
        self.store.save(payload)
        self.assertEqual(self.open_store().full[0]["issues"], changes["issues"])
        self.assertEqual(self.store.gates()["completeness"]["rejected_or_unresolved"], 1)
        payload["revision"] = self.store.revision()
        changes["decision"] = "approve"
        changes["issues"] = []
        self.store.save(payload)
        self.assertEqual(self.open_store().gates()["completeness"]["approved"], 1)

    def test_http_media_ranges_scope_and_save_reload(self):
        server = make_server(self.store, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        host = f"127.0.0.1:{server.server_port}"
        try:
            client.request("GET", "/media/view/0", headers={"Range": "bytes=30-95"})
            response = client.getresponse()
            expected = self.store.clip("sample-0").read_bytes()
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), expected[30:96])
            for value in ("bytes=999999-", "bytes=3-2", "bytes=-0", "bytes=1-2,5-8"):
                client.request("GET", "/media/clip/sample-0", headers={"Range": value})
                response = client.getresponse()
                response.read()
                self.assertEqual(response.status, 416)
            client.request("GET", "/media/view/2")
            response = client.getresponse()
            response.read()
            self.assertEqual(response.status, 400)
            client.request("GET", "/api/state", headers={"Origin": "http://external.invalid"})
            response = client.getresponse()
            response.read()
            self.assertEqual(response.status, 403)
            payload = {
                "mode": "alignment", "id": "sample-0", "human_confirmed": True,
                "revision": self.store.revision(),
                "changes": {
                    "reviewer": "fixture-reviewer", "decision": "approve", "notes": "",
                    "reviewed_audio_onset_seconds": ".103",
                },
            }
            client.request("POST", "/api/save", body=json_bytes(payload), headers={"Content-Type":"application/json"})
            response = client.getresponse()
            response.read()
            self.assertEqual(response.status, 403)
            client.request("POST", "/api/save", body=json_bytes(payload), headers={
                "Content-Type":"application/json", "X-Review-Token":self.store.token,
                "Origin":f"http://{host}",
            })
            response=client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["gates"]["alignment"]["pending"], 1)
        finally:
            client.close()
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()
        self.assertEqual(self.open_store().rows[0]["reviewed_audio_onset_seconds"], ".103")

    def test_streamed_waveform_and_raw_annotations(self):
        waveform = self.store.waveform("completeness", "0")
        self.assertAlmostEqual(waveform["duration"], .2)
        self.assertGreater(len(waveform["peaks"]), 0)
        self.assertLessEqual(len(waveform["peaks"]), 1400)
        self.assertEqual(self.store.annotations("0")["raw_events"][0]["fret"], 0)
        self.assertFalse(self.store.gates()["alignment"]["approved_observations"])


class ParentMetadataTest(unittest.TestCase):
    def test_consumed_parent_metadata_is_not_audio_verification(self):
        temporary = project_path(Path(".tmp"))
        temporary.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="p1-parent-test-", dir=temporary) as directory:
            manifest = Path(directory) / "fixture.jsonl"
            parent = {
                "track_id": "old-parent", "split": "train", "audio": "not-opened.wav",
                "provenance": {"dataset": "GuitarSet", "audio_sha256": "parent-hash"},
                "events": [{"must_not_be_analyzed": True}],
            }
            hidden = copy.deepcopy(parent)
            hidden["split"] = "test"
            hidden["provenance"]["audio_sha256"] = "hidden-hash"
            manifest.write_text(json.dumps(parent) + "\n" + json.dumps(hidden) + "\n")
            rows = [{"track_id":"eligible-child", "provenance":{
                "dataset":"GuitarSet", "derived_from_audio_sha256":"parent-hash",
            }}]
            with patch("stringtrace_ml.pitch_completion_v2_gate_audit.FORMAL_SHA256", identity(manifest.read_bytes())):
                summary, details = parent_metadata_exposure(rows, manifest)
            self.assertEqual(summary["derivatives_with_consumed_parent"], 1)
            self.assertEqual(summary["declared_parent_hash_matched"], 1)
            self.assertEqual(summary["consumed_parent_audio_rehashed"], 0)
            self.assertFalse(summary["consumed_parent_fresh_validation_eligible"])
            self.assertEqual(details[0]["matched_parent_metadata"][0]["track_id"], "old-parent")


if __name__ == "__main__":
    unittest.main()
