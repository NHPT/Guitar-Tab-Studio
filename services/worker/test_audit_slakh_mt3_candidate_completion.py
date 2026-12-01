from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from stringtrace_ml.audit_basic_pitch_raw_activation import CandidateGroups
from stringtrace_ml.audit_slakh_mt3_candidate_completion import (
    AuditChunkComplete,
    AuditProgress,
    DecodedNote,
    DecodeResult,
    EXPECTED_RUNTIME_VERSIONS,
    FrozenInputs,
    InputVerificationCache,
    RecoverableCudaError,
    _audit_progress_identity,
    _is_fatal_cuda_error,
    _load_audit_progress,
    _prepare_cached_decoder,
    _projected_runtime_seconds,
    _runtime_versions,
    _write_audit_progress,
    audit_candidate_completion,
    _validate_state_dict,
    candidate_proposals,
    decode_audio,
    event_digest,
    program_family,
)
from stringtrace_ml.model import PITCH_COUNT


class SlakhMT3CandidateCompletionAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def candidate_groups(self) -> CandidateGroups:
        cache_path = self.root / "candidate.json"
        cache_path.write_text("{}\n", encoding="utf-8")
        masks = np.zeros((2, PITCH_COUNT), dtype=np.uint8)
        masks[0, 60 - 40] = 1
        return CandidateGroups(
            cache_path=cache_path,
            cache_sha256="a" * 64,
            onsets=np.asarray([1.0, 2.0], dtype=np.float64),
            masks=masks,
            events=1,
            excluded_events=0,
        )

    def note(
        self,
        onset: float,
        pitch: int,
        *,
        program: int = 24,
        is_drum: bool = False,
    ) -> DecodedNote:
        return DecodedNote(
            onset=onset,
            offset=onset + 0.2,
            pitch=pitch,
            velocity=100,
            program=program,
            is_drum=is_drum,
        )

    def test_candidate_proposals_only_complete_existing_groups(self) -> None:
        notes = (
            self.note(1.01, 60),
            self.note(1.02, 64),
            self.note(1.03, 64, program=25),
            self.note(2.046, 67),
            self.note(2.0, 35),
            self.note(2.0, 70, is_drum=True),
        )

        proposals, diagnostics = candidate_proposals(
            notes,
            self.candidate_groups(),
        )

        self.assertEqual(proposals, {(0, 64 - 40)})
        self.assertEqual(diagnostics["predicted_items"], 1)
        self.assertEqual(diagnostics["ignored_existing_pitches"], 1)
        self.assertEqual(diagnostics["ignored_duplicate_proposals"], 1)
        self.assertEqual(diagnostics["ignored_unmatched_onsets"], 1)
        self.assertEqual(diagnostics["ignored_out_of_range_notes"], 1)
        self.assertEqual(diagnostics["ignored_drum_notes"], 1)

    def test_event_digest_is_ordered_and_covers_decoder_diagnostics(self) -> None:
        first = DecodeResult(
            notes=(self.note(1.0, 60), self.note(2.0, 64)),
            invalid_events=1,
            dropped_events=2,
        )
        repeated = DecodeResult(
            notes=(self.note(1.0, 60), self.note(2.0, 64)),
            invalid_events=1,
            dropped_events=2,
        )
        changed = DecodeResult(
            notes=(self.note(1.0, 60), self.note(2.0, 64)),
            invalid_events=1,
            dropped_events=3,
        )

        self.assertEqual(event_digest(first), event_digest(repeated))
        self.assertNotEqual(event_digest(first), event_digest(changed))

    def test_state_dict_rejects_non_tensor_entries(self) -> None:
        accepted = _validate_state_dict(
            {"weight": torch.zeros(1)},
            tensor_type=torch.Tensor,
        )
        self.assertEqual(tuple(accepted), ("weight",))
        with self.assertRaisesRegex(ValueError, "non-Tensor"):
            _validate_state_dict(
                {"weight": torch.zeros(1), "metadata": 1},
                tensor_type=torch.Tensor,
            )

    def test_program_family_uses_general_midi_family_and_drum_override(self) -> None:
        self.assertEqual(program_family(self.note(0.0, 60, program=24)), "guitar")
        self.assertEqual(program_family(self.note(0.0, 60, program=40)), "strings")
        self.assertEqual(
            program_family(self.note(0.0, 60, program=40, is_drum=True)),
            "drums",
        )

    def test_runtime_accepts_official_cuda_local_version_suffixes(self) -> None:
        versions = {
            **EXPECTED_RUNTIME_VERSIONS,
            "torch": "2.7.1+cu126",
            "torchaudio": "2.7.1+cu126",
            "torchvision": "0.22.1+cu126",
        }
        with (
            patch.object(
                sys,
                "version_info",
                SimpleNamespace(major=3, minor=12),
            ),
            patch(
                "importlib.metadata.version",
                side_effect=lambda name: versions[name],
            ),
        ):
            report = _runtime_versions()

        self.assertEqual(report["python"], "3.12")
        self.assertEqual(report["torch"], "2.7.1+cu126")

    def test_runtime_rejects_non_python_312(self) -> None:
        with (
            patch.object(
                sys,
                "version_info",
                SimpleNamespace(major=3, minor=11),
            ),
            self.assertRaisesRegex(RuntimeError, "Python 3.12 is required"),
        ):
            _runtime_versions()

    def test_cached_decoder_assigns_attention_layer_indices(self) -> None:
        blocks = [
            SimpleNamespace(
                layer=[
                    SimpleNamespace(
                        SelfAttention=SimpleNamespace(layer_idx=None),
                    ),
                    SimpleNamespace(
                        EncDecAttention=SimpleNamespace(layer_idx=None),
                    ),
                ]
            )
            for _ in range(3)
        ]
        model = SimpleNamespace(
            decoder=SimpleNamespace(block=blocks),
        )

        _prepare_cached_decoder(model)

        self.assertEqual(
            [block.layer[0].SelfAttention.layer_idx for block in blocks],
            [0, 1, 2],
        )
        self.assertEqual(
            [block.layer[1].EncDecAttention.layer_idx for block in blocks],
            [0, 1, 2],
        )

    def test_runtime_projection_is_finite_or_unavailable(self) -> None:
        self.assertIsNone(_projected_runtime_seconds(10.0, 100.0, 0.0))
        self.assertEqual(
            _projected_runtime_seconds(10.0, 100.0, 20.0),
            50.0,
        )

    def test_audit_progress_round_trips_and_rejects_identity_change(
        self,
    ) -> None:
        inputs = SimpleNamespace(
            calibration_records=(object(), object()),
            calibration_audio_set_sha256="b" * 64,
        )
        identity = _audit_progress_identity(
            inputs,
            pilot={"sha256": "c" * 64, "status": "passed_resource_pilot"},
        )
        path = self.root / "progress.json"
        progress = AuditProgress(
            next_record_index=1,
            counts=Counter({"tracks": 1, "predicted_items": 2}),
            predicted_by_pitch=Counter({60: 2}),
            program_families=Counter({"guitar": 2}),
            inference_seconds=3.0,
            model_load_seconds=1.0,
            model_load_count=1,
            peak_allocated_bytes=10,
            peak_reserved_bytes=20,
        )

        _write_audit_progress(path, progress, identity=identity)
        loaded = _load_audit_progress(path, identity=identity)

        self.assertEqual(loaded.next_record_index, 1)
        self.assertEqual(loaded.counts["predicted_items"], 2)
        self.assertEqual(loaded.predicted_by_pitch[60], 2)
        changed = {**identity, "record_count": 3}
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            _load_audit_progress(path, identity=changed)

    def test_cuda_illegal_access_is_a_fatal_worker_error(self) -> None:
        outer = RuntimeError("wrapper")
        outer.__cause__ = RuntimeError(
            "CUDA error: an illegal memory access was encountered"
        )

        self.assertTrue(_is_fatal_cuda_error(outer))
        self.assertFalse(_is_fatal_cuda_error(ValueError("bad audio")))

    def test_input_hash_cache_is_scoped_to_one_controller_session(
        self,
    ) -> None:
        source = self.root / "input.bin"
        source.write_bytes(b"frozen")
        cache_path = self.root / "verification.json"
        first = InputVerificationCache(
            cache_path,
            root=self.root,
            session_token="a" * 64,
        )
        digest = first.sha256(source)
        first.write()

        same_session = InputVerificationCache(
            cache_path,
            root=self.root,
            session_token="a" * 64,
        )
        with patch(
            "stringtrace_ml.audit_slakh_mt3_candidate_completion.sha256_file",
            side_effect=AssertionError("unexpected rehash"),
        ):
            self.assertEqual(same_session.sha256(source), digest)

        new_session = InputVerificationCache(
            cache_path,
            root=self.root,
            session_token="b" * 64,
        )
        with patch(
            "stringtrace_ml.audit_slakh_mt3_candidate_completion.sha256_file",
            return_value="c" * 64,
        ) as rehash:
            self.assertEqual(new_session.sha256(source), "c" * 64)
        rehash.assert_called_once_with(source.resolve())

    def audit_inputs(self, count: int = 2) -> FrozenInputs:
        records = tuple(
            SimpleNamespace(
                annotation=object(),
                audio_path=self.root / f"audio-{index}.wav",
                audio_sha256=str(index),
            )
            for index in range(count)
        )
        return FrozenInputs(
            training_root=self.root,
            manifest_path=self.root / "manifest.jsonl",
            candidate_cache_directory=self.root,
            checkpoint_path=self.root / "model.pth",
            calibration_records=records,
            candidate_cache_paths={
                record.audio_sha256: self.root / f"{index}.json"
                for index, record in enumerate(records)
            },
            partition_counts={},
            calibration_audio_set_sha256="d" * 64,
        )

    def audit_patches(self, *, decode: object) -> tuple[object, ...]:
        groups = self.candidate_groups()
        labels = np.zeros_like(groups.masks, dtype=np.bool_)
        targets = SimpleNamespace(
            excluded_reference_events=0,
            out_of_range_reference_events=0,
            matched_reference_groups=0,
            missing_onset_reference_groups=0,
            matched_candidate_groups=0,
        )
        decode_patch = patch(
            "stringtrace_ml.audit_slakh_mt3_candidate_completion."
            "decode_audio",
            **(
                {"side_effect": decode}
                if isinstance(decode, BaseException)
                else {"return_value": decode}
            ),
        )
        return (
            patch(
                "stringtrace_ml.audit_slakh_mt3_candidate_completion."
                "_verify_passed_pilot",
                return_value={
                    "sha256": "e" * 64,
                    "status": "passed_resource_pilot",
                },
            ),
            patch(
                "stringtrace_ml.audit_slakh_mt3_candidate_completion."
                "load_safe_adapter",
                return_value=(object(), {"decoder_kv_cache": True}),
            ),
            patch(
                "stringtrace_ml.audit_slakh_mt3_candidate_completion."
                "_candidate_groups",
                return_value=groups,
            ),
            patch(
                "stringtrace_ml.audit_slakh_mt3_candidate_completion."
                "_reference_targets",
                return_value=(labels, targets),
            ),
            patch(
                "stringtrace_ml.audit_slakh_mt3_candidate_completion."
                "_load_audio",
                return_value=np.zeros(16, dtype=np.float32),
            ),
            decode_patch,
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(torch.cuda, "max_memory_allocated", return_value=10),
            patch.object(torch.cuda, "max_memory_reserved", return_value=20),
        )

    def test_chunked_audit_resumes_from_atomic_progress(self) -> None:
        progress_path = self.root / "progress.json"
        decode = DecodeResult(notes=(), invalid_events=0, dropped_events=0)
        patches = self.audit_patches(decode=decode)
        with ExitStack() as stack:
            for current_patch in patches:
                stack.enter_context(current_patch)
            with self.assertRaises(AuditChunkComplete):
                audit_candidate_completion(
                    self.audit_inputs(),
                    pilot_report_path=self.root / "pilot.json",
                    progress_path=progress_path,
                    max_tracks_per_process=1,
                )

        checkpoint = json.loads(progress_path.read_text(encoding="utf-8"))
        self.assertEqual(checkpoint["next_record_index"], 1)

        patches = self.audit_patches(decode=decode)
        with ExitStack() as stack:
            for current_patch in patches:
                stack.enter_context(current_patch)
            report = audit_candidate_completion(
                self.audit_inputs(),
                pilot_report_path=self.root / "pilot.json",
                progress_path=progress_path,
                max_tracks_per_process=2,
            )

        self.assertEqual(report["counts"]["tracks"], 2)
        self.assertEqual(report["resources"]["model_load_count"], 2)

    def test_cuda_failure_does_not_commit_current_track(self) -> None:
        progress_path = self.root / "progress.json"
        failure = RuntimeError(
            "CUDA error: an illegal memory access was encountered"
        )
        patches = self.audit_patches(decode=failure)
        with ExitStack() as stack:
            for current_patch in patches:
                stack.enter_context(current_patch)
            with self.assertRaises(RecoverableCudaError):
                audit_candidate_completion(
                    self.audit_inputs(count=1),
                    pilot_report_path=self.root / "pilot.json",
                    progress_path=progress_path,
                    max_tracks_per_process=1,
                )

        checkpoint = json.loads(progress_path.read_text(encoding="utf-8"))
        self.assertEqual(checkpoint["next_record_index"], 0)
        self.assertEqual(checkpoint["aggregates"]["counts"].get("tracks", 0), 0)

    def test_decode_uses_fixed_segment_batches(self) -> None:
        class FakeAdapter:
            codec = object()

            def __init__(self) -> None:
                self.batch_sizes: list[int] = []

            def preprocess(
                self,
                _audio: np.ndarray,
                _sample_rate: int,
            ) -> dict[str, object]:
                return {
                    "inputs": torch.zeros((35, 1), dtype=torch.float32),
                    "frame_times": np.arange(35, dtype=np.float64)[:, None],
                    "paddings": [1] * 35,
                }

            def forward(
                self,
                features: dict[str, object],
            ) -> dict[str, np.ndarray]:
                inputs = features["inputs"]
                assert isinstance(inputs, torch.Tensor)
                size = int(inputs.shape[0])
                self.batch_sizes.append(size)
                return {
                    "tokens": np.zeros((size, 1), dtype=np.int64),
                    "frame_times": np.asarray(features["frame_times"]),
                }

        adapter = FakeAdapter()
        decode = Mock(
            return_value=(SimpleNamespace(notes=[]), 0, 0),
        )
        vocab_utils = ModuleType("mt3_infer.adapters.vocab_utils")
        vocab_utils.decode_and_combine_predictions = decode
        adapters = ModuleType("mt3_infer.adapters")
        adapters.vocab_utils = vocab_utils
        with patch.dict(
            sys.modules,
            {
                "mt3_infer.adapters": adapters,
                "mt3_infer.adapters.vocab_utils": vocab_utils,
            },
        ):
            result = decode_audio(
                adapter,
                np.zeros(16_000, dtype=np.float32),
            )

        self.assertEqual(adapter.batch_sizes, [16, 16, 3])
        self.assertEqual(len(decode.call_args.args[0]), 35)
        self.assertEqual(result.notes, ())


if __name__ == "__main__":
    unittest.main()
