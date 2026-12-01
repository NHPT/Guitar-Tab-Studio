from __future__ import annotations

import copy
import io
import hashlib
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pretty_midi
import soundfile

from stringtrace_ml.download_guitar_techs_polyphonic import ARCHIVES, ArchiveSpec, verify_source
from stringtrace_ml import import_guitar_techs_polyphonic
from stringtrace_ml.import_guitar_techs_polyphonic import (
    content_plan, corrected_notes, raw_notes,
)
from stringtrace_ml.pitch_completion_v2_data import (
    component_audit, cross_pool_audit, joint_development_rows, lineage_tokens,
    safe_zip_members, symbolic_identity,
)
from stringtrace_ml.download_guitar_techs_polyphonic import digests, write_json
from stringtrace_ml.prepare_polyphonic_alignment_review import prepare_review, sample_onsets


class PolyphonicImportTests(unittest.TestCase):
    def midi_bytes(self, values: list[tuple[str, int, float, float]]) -> bytes:
        midi = pretty_midi.PrettyMIDI()
        instruments = {}
        for name, pitch, onset, offset in values:
            instrument = instruments.setdefault(name, pretty_midi.Instrument(24, name=name))
            instrument.notes.append(pretty_midi.Note(100, pitch, onset, offset))
        midi.instruments = list(instruments.values())
        output = io.BytesIO()
        midi.write(output)
        return output.getvalue()

    def test_chord_unison_and_repeated_attacks_survive_import(self):
        notes = raw_notes(self.midi_bytes([
            ("e", 64, 0.5, 0.8), ("B", 64, 0.5, 0.8),
            ("e", 64, 0.81, 1.1), ("E", 40, 0.5, 0.8),
        ]))
        self.assertEqual(len(notes), 4)
        self.assertEqual(sum(note["pitch"] == 64 for note in notes), 3)
        self.assertEqual([note["fret"] for note in notes if note["string"] == 2], [5])
        self.assertEqual(sum(note["string"] == 1 for note in notes), 2)

    def test_invalid_fret_is_retained_and_masks_interval(self):
        notes = raw_notes(self.midi_bytes([("E", 65, 0.5, 0.8)]))
        self.assertEqual(notes[0]["fret"], 25)
        self.assertFalse(notes[0]["position_valid"])
        effective, unknown = corrected_notes(notes, 0.02, 2)
        self.assertEqual(len(effective), 1)
        self.assertFalse(effective[0]["positive_label_valid"])
        self.assertAlmostEqual(unknown[0][0], 0.52)

    def test_correction_never_rewrites_or_drops_raw_notes(self):
        notes = raw_notes(self.midi_bytes([("e", 64, 0, 0.2), ("B", 60, 1, 1.4)]))
        original = copy.deepcopy(notes)
        effective, unknown = corrected_notes(notes, -0.1, 1.2)
        self.assertEqual(notes, original)
        self.assertEqual(len(effective), 2)
        self.assertFalse(effective[0]["positive_label_valid"])
        self.assertFalse(effective[1]["positive_label_valid"])
        self.assertEqual(len(unknown), 2)

    def test_same_string_overlap_is_unknown_without_merging_events(self):
        notes = raw_notes(self.midi_bytes([("e", 64, 0.5, 1), ("e", 66, 0.7, 1.2)]))
        effective, unknown = corrected_notes(notes, 0, 2)
        self.assertEqual(len(effective), 2)
        self.assertEqual(len(unknown), 1)
        self.assertAlmostEqual(unknown[0][0], 0.7)
        self.assertAlmostEqual(unknown[0][1], 1)

    def test_unmapped_string_and_excessive_correction_fail_closed(self):
        with self.assertRaises(ValueError):
            raw_notes(self.midi_bytes([("unknown", 64, 0.5, 1)]))
        notes = raw_notes(self.midi_bytes([("e", 64, 0.5, 1)]))
        for offset in (0.151, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                corrected_notes(notes, offset, 2)

    def test_content_roles_are_order_invariant_and_one_role_per_work(self):
        labels = {"chords": {f"chord-{i}" for i in range(28)}, "scales": {f"scale-{i}" for i in range(12)}}
        roles = content_plan(labels)
        self.assertEqual(roles, content_plan(dict(reversed(list(labels.items())))))
        self.assertEqual(sum(value == "P2-unread-gate" for value in roles.values()), 8)
        self.assertEqual(len(roles), 40)

    def test_review_samples_preserve_unique_early_middle_late_onsets(self):
        notes = [{"raw_onset": index / 10} for index in range(101)]
        self.assertEqual(sample_onsets(notes + notes), [1, 5, 9])
        self.assertEqual(sample_onsets([{"raw_onset": 0.5}]), [0.5])
        with self.assertRaises(ValueError):
            sample_onsets([])

    def test_review_materials_exclude_P2_and_never_overwrite_manual_ledger(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / ".tmp") as temporary:
            root = Path(temporary)
            contract, archives, output = root / "contract", root / "archives", root / "review"
            contract.mkdir()
            archives.mkdir()
            audio = io.BytesIO()
            soundfile.write(audio, np.zeros(22050, dtype=np.float32), 22050, format="WAV")
            archive_path = archives / "fixture.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("directinput.wav", audio.getvalue())
                archive.writestr("micamp.wav", audio.getvalue())
            views = [
                {"member": modality + ".wav", "modality": modality, "audio_sha256": modality}
                for modality in ("directinput", "micamp")
            ]
            rows = [
                {
                    "recording_id": "P1:fixture", "content_id": "chords:fixture",
                    "proposed_role": "P1-training-eligible", "archive": archive_path.name,
                    "archive_sha256": digests(archive_path)["sha256"], "views": views,
                    "raw_events": [{"raw_onset": 0.5}],
                },
                {"recording_id": "P2:fixture", "proposed_role": "P2-unread-gate"},
            ]
            corrections = [
                {"recording_id": "P1:fixture", "modality": view["modality"],
                 "status": "estimated-unreviewed", "offset_seconds": 0.02}
                for view in views
            ] + [{"recording_id": "P2:fixture", "modality": "never-inspect"}]
            for name, values in (
                ("raw-recordings.jsonl", rows), ("alignment-corrections.jsonl", corrections),
            ):
                (contract / name).write_text("".join(json.dumps(value) + "\n" for value in values))
            write_json(contract / "data-acquisition-audit.json", {
                "outputs": {
                    name: digests(contract / name)["sha256"]
                    for name in ("raw-recordings.jsonl", "alignment-corrections.jsonl")
                },
            })
            def fake_plot(path, *args):
                path.write_bytes(b"fixture-waveform")
            with patch(
                "stringtrace_ml.prepare_polyphonic_alignment_review.write_waveform", fake_plot,
            ):
                report = prepare_review(contract, archives, output)
            self.assertEqual(report["samples"], 2)
            self.assertFalse(report["manual_review_complete"])
            self.assertFalse(report["G1_passed"])
            self.assertNotIn("P2:fixture", (output / "manual-review.csv").read_text())
            with self.assertRaises(ValueError):
                prepare_review(contract, archives, output)

    def test_complete_import_preserves_lineage_and_keeps_training_gate_closed(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / ".tmp") as temporary:
            root = Path(temporary)
            archives = root / "archives"
            archives.mkdir()
            audio = io.BytesIO()
            soundfile.write(audio, np.zeros(22050, dtype=np.float32), 22050, format="WAV")
            specs = []
            for spec in ARCHIVES:
                stem = spec.name.removesuffix(".zip")
                path = archives / spec.name
                with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                    for label in ("one", "two"):
                        midi = self.midi_bytes([("e", 64, 0.2, 0.4), ("B", 64, 0.2, 0.4)])
                        # Distinct performances have distinct MIDI and audio artifacts.
                        midi += (stem + label).encode()
                        archive.writestr(f"{stem}/midi/midi_{label}.mid", midi)
                        for modality in ("directinput", "micamp"):
                            archive.writestr(
                                f"{stem}/audio/{modality}/{modality}_{label}.wav",
                                audio.getvalue() + (stem + label + modality).encode(),
                            )
                specs.append(ArchiveSpec(spec.name, path.stat().st_size, hashlib.md5(path.read_bytes()).hexdigest()))
            with patch.object(import_guitar_techs_polyphonic, "ARCHIVES", tuple(specs)):
                report = import_guitar_techs_polyphonic.import_archives(archives, root / "output", align=False)
            self.assertEqual(report["recordings"], 8)
            self.assertEqual(report["audio_views"], 16)
            self.assertEqual(report["role_recordings"]["quarantine-content-counterpart"], 4)
            self.assertFalse(report["G1_passed"])
            self.assertFalse(report["GPU_training_permitted"])
            self.assertFalse(report["CPU_training_permitted"])
            self.assertNotIn("P2_structural_notes", report)
            rows = [json.loads(line) for line in (root / "output/raw-recordings.jsonl").read_text().splitlines()]
            self.assertTrue(all(len(row["raw_events"]) == 2 for row in rows))
            self.assertTrue(all(len(row["views"]) == 2 for row in rows))
            self.assertTrue(all(row["admission"] == "held-until-G1-and-preregistration" for row in rows))
            # Identical symbolic sequences must flag overlap even with different file hashes.
            self.assertFalse(report["archive_and_ingestion_gate_passed"])


class AcquisitionBoundaryTests(unittest.TestCase):
    def source(self):
        return {
            "id": 14963133, "metadata": {"license": {"id": "cc-by-4.0"}},
            "files": [{"key": spec.name, "size": spec.size, "checksum": "md5:" + spec.md5}
                      for spec in ARCHIVES],
        }

    def test_wrong_source_license_checksum_or_missing_archive_is_rejected(self):
        verify_source(self.source())
        bad = self.source()
        bad["metadata"]["license"]["id"] = "cc-by-nc-4.0"
        with self.assertRaises(ValueError):
            verify_source(bad)
        bad = self.source()
        bad["files"][0]["checksum"] = "md5:" + "0" * 32
        with self.assertRaises(ValueError):
            verify_source(bad)
        bad = self.source()
        bad["files"].pop()
        with self.assertRaises(ValueError):
            verify_source(bad)

    def zip_archive(self, info):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as output:
            output.writestr(info, b"data")
        stream.seek(0)
        return zipfile.ZipFile(stream)

    def test_zip_traversal_absolute_windows_and_links_are_rejected(self):
        for name in ("../outside.mid", "/outside.mid", "C:/outside.mid", "a\\outside.mid"):
            with self.zip_archive(zipfile.ZipInfo(name)) as archive:
                with self.assertRaises(ValueError):
                    safe_zip_members(archive)
        info = zipfile.ZipInfo("linked")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.zip_archive(info) as archive:
            with self.assertRaises(ValueError):
                safe_zip_members(archive)

    def test_zip_regular_nested_member_is_allowed(self):
        with self.zip_archive(zipfile.ZipInfo("P1_chords/midi/midi_Set1.mid")) as archive:
            self.assertEqual(len(safe_zip_members(archive)), 1)


class IsolationTests(unittest.TestCase):
    def row(self, track_id, player, *, source="GuitarSet", work=None, audio=None):
        provenance = {
            "source_id": source, "dataset": source, "player_id": player,
            "session_id": "session-" + player, "recording_id": track_id,
            "lineage_id": track_id,
        }
        if work:
            provenance["work_id"] = work
        if audio:
            provenance["audio_sha256"] = audio
        return {"track_id": track_id, "group_id": "group-" + player,
                "provenance": provenance, "events": []}

    def test_performer_and_shared_piece_form_transitive_component(self):
        rows = [
            self.row("00_BN1-129-Eb_comp", "00"),
            self.row("00_Funk1-97-C_solo", "00"),
            self.row("01_Funk1-97-C_comp", "01"),
        ]
        report = component_audit(rows)
        self.assertEqual(report["components"], 1)
        self.assertEqual(report["source_component_sizes"]["GuitarSet"], [3])
        self.assertFalse(report["passed"])

    def test_audio_derivatives_cannot_split_across_sources(self):
        rows = [
            self.row("one", "a", source="one-source", work="one", audio="same-hash"),
            self.row("two", "b", source="two-source", work="two", audio="same-hash"),
        ]
        self.assertEqual(component_audit(rows)["components"], 1)

    def test_arrangements_tempos_and_derivatives_share_work_identity(self):
        left, _ = lineage_tokens(self.row("00_BN1-129-Eb_comp", "00"))
        right, _ = lineage_tokens(self.row("01_BN1-147-Eb_solo-mixture-demucs-guitar", "01"))
        self.assertTrue(any(value.startswith("work:") for value in left & right))

    def test_unresolved_lineage_does_not_silently_pass(self):
        rows = [
            {"track_id": "one", "group_id": "one", "provenance": {"dataset": "custom"}, "events": []},
            {"track_id": "two", "group_id": "two", "provenance": {"dataset": "custom"}, "events": []},
        ]
        report = component_audit(rows)
        self.assertFalse(report["passed"])
        self.assertIn("required_lineage_relations_not_fully_documented", report["failures"])

    def addition(self, *, role="P2-unread-gate", pitch=64, midi="new-midi", audio="new-audio"):
        return {
            "recording_id": "new-recording", "content_id": "chords:one",
            "proposed_role": role, "midi_sha256": midi,
            "raw_events": [{"string": 1, "fret": pitch - 64, "pitch": pitch}],
            "views": [{"audio_sha256": audio}, {"audio_sha256": audio + "-mic"}],
        }

    def test_old_implicit_pitch_and_new_raw_midi_share_symbolic_identity(self):
        old = self.row("old", "a", source="custom", work="old")
        old["events"] = [{"string": 1, "fret": 0}]
        self.assertEqual(symbolic_identity(old), symbolic_identity(self.addition()))
        audit = cross_pool_audit([old], [self.addition()])
        self.assertEqual(audit["cross_role_conflicts_by_identity"], {"symbolic": 1})
        self.assertFalse(audit["identity_gate_passed"])

    def test_cross_pool_detects_old_source_midi_and_derived_audio(self):
        old = self.row("old", "a", source="custom", work="old")
        old["provenance"].update({
            "source_midi_sha256": "new-midi", "derived_from_audio_sha256": "new-audio",
        })
        audit = cross_pool_audit([old], [self.addition()])
        self.assertEqual(audit["cross_role_conflicts_by_identity"], {"audio": 1, "midi": 1})
        self.assertFalse(audit["protected_assets_opened"])

    def test_quarantined_counterparts_do_not_count_as_admitted_role_collisions(self):
        training = self.addition(role="P1-training-eligible")
        quarantine = self.addition(role="quarantine-content-counterpart")
        audit = cross_pool_audit([], [training, quarantine])
        self.assertTrue(audit["identity_gate_passed"])
        self.assertFalse(audit["training_permitted"])

    def test_new_P1_views_and_old_P1_are_one_development_component(self):
        old = self.row("old", "P1", source="Guitar-TECHS", work="old-work")
        addition = self.addition(role="P1-training-eligible")
        addition.update({
            "performer_id": "P1", "session_id": None, "tuning": [64, 59, 55, 50, 45, 40],
            "provenance": {"source_id": "guitar-techs-zenodo-14963133", "license": "CC-BY-4.0"},
        })
        for view, modality in zip(addition["views"], ("directinput", "micamp"), strict=True):
            view["modality"] = modality
        adapted = joint_development_rows([old], [addition])
        self.assertEqual(len(adapted), 2)
        self.assertEqual(component_audit(adapted)["components"], 1)
        addition["proposed_role"] = "P2-unread-gate"
        self.assertEqual(joint_development_rows([old], [addition]), [old])

    def test_one_guitarset_component_can_stay_in_gradients(self):
        rows = [self.row("00_BN1-129-Eb_comp", "00")]
        rows += [
            self.row(f"other-{index}", f"player-{index}", source="custom", work=f"work-{index}")
            for index in range(10)
        ]
        # Find a seed whose fixed content-only proposal leaves GuitarSet in train.
        audit = next(
            report for seed in range(10)
            if (report := component_audit(rows, seed=seed))["proposal"]["train_source_records"]
            .get("GuitarSet") == 1
        )
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["warnings"], ["guitarset_cannot_contribute_to_both_train_and_selection"])


if __name__ == "__main__":
    unittest.main()
