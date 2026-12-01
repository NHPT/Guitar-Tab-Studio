"""Meaningful sounding/position and supervision regression fixtures."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from stringtrace_ml.pitch_completion_v2_model import dense_targets
from stringtrace_ml.pitch_completion_v2_sounding import corrected_track, resolve_event, sounding_examples


def fixture():
    return {
        "track_id": "agpt-fixture-naturalharmonics", "source": "AG-PT-set",
        "provenance": {"dataset": "AG-PT-set"}, "role": "internal", "label_policy": "positive-only",
        "p1_addition": False, "tuning": [64, 59, 55, 50, 45, 40], "capo": 0,
        "duration": 3, "excluded_ranges": [], "unknown_string_intervals": [],
        "events": [{"onset": 1, "offset": 1.4, "string": 1, "fret": 5,
                    "pitch": 69, "technique": "harmonic", "positive_label_valid": True}],
    }


class SoundingContractTests(unittest.TestCase):
    def setUp(self):
        self.recipe = json.loads(Path("configs/pitch-completion-v2-training.json").read_text())

    def test_node_mapping_keeps_physical_position_and_separate_repeated_attacks(self):
        for node, pitch in ((5, 88), (7, 83), (12, 76)):
            t = fixture()
            t["events"][0].update(fret=node, pitch=64 + node)
            old = copy.deepcopy(t)
            t["events"].append({**t["events"][0], "onset": 1.8, "offset": 2.2})
            evidence = {i: {"supported": True, "theoretical_sounding_pitch": pitch} for i in (0, 1)}
            new = corrected_track(t, evidence)
            self.assertEqual([e["pitch"] for e in new["events"]], [pitch, pitch])
            self.assertEqual([e["fret"] for e in new["events"]], [node, node])
            self.assertEqual(new["events"][0]["position_pitch"], old["events"][0]["pitch"])
            self.assertEqual(len(t["events"]), 2)
            self.assertEqual(t["events"][0], old["events"][0])

    def test_old_empty_group_can_acquire_real_residual_and_false_target_disappears(self):
        t = corrected_track(fixture(), {0: {"supported": True, "theoretical_sounding_pitch": 88}})
        candidates = [{"onset": 1, "offset": 1.4, "pitch": 69}]
        self.assertEqual(sounding_examples(t, candidates, self.recipe)[0]["target_pitches"], [88])
        candidates[0]["pitch"] = 88
        self.assertEqual(sounding_examples(t, candidates, self.recipe)[0]["target_pitches"], [])

    def test_dense_sound_and_fret_targets_are_independent(self):
        t = corrected_track(fixture(), {0: {"supported": True, "theoretical_sounding_pitch": 88}})
        times = np.arange(56) * self.recipe["hop"] / self.recipe["sample_rate"] * 8
        d = dense_targets(t, 1, times, self.recipe)
        active = d["dense_pitch"][:, 48].bool()
        self.assertTrue(active.any())
        self.assertFalse(d["dense_pitch"][:, 29].any())
        self.assertTrue(torch.all(d["fret"][active, 0] == 6))
        self.assertTrue(torch.equal(d["dense_pitch"].bool(), d["pitch_mask"]))

    def test_ambiguous_or_unsupported_harmonics_cannot_supply_negative_or_pitch_labels(self):
        for source, name, technique in (("AG-PT-set", "agpt-fixture-naturalharmonics", "harmonic"),
                                        ("Guitar-TECHS", "techs-fixture", "pinch-harmonic")):
            t = fixture()
            t.update(source=source, track_id=name)
            t["events"][0]["technique"] = technique
            t = corrected_track(t, {})
            self.assertIsNone(t["events"][0]["sounding_pitch"])
            self.assertFalse(t["events"][0]["positive_label_valid"])
            e = sounding_examples(t, [{"onset": 1, "offset": 1.3, "pitch": 69}], self.recipe)[0]
            self.assertFalse(e["completion_supervised"])
            self.assertEqual(e["mask_reason"], "unresolved-sounding-pitch")

    def test_ambiguous_node_and_conflicting_evidence_fail_closed(self):
        t = fixture()
        t["events"][0]["fret"] = 9
        with self.assertRaises(ValueError):
            resolve_event(t, t["events"][0])
        t = fixture()
        with self.assertRaises(ValueError):
            resolve_event(t, t["events"][0], {"supported": True, "theoretical_sounding_pitch": 69})

    def test_p1_native_pitch_is_not_recomputed_from_fret(self):
        t = fixture()
        t.update(source="Guitar-TECHS-polyphonic", track_id="p1-fixture", p1_addition=True)
        t["events"][0].update(technique="unknown", pitch=72)
        new = corrected_track(t, {})
        self.assertEqual(new["events"][0]["pitch"], 72)
        self.assertEqual(new["events"][0]["pitch_semantics"], "native-p1-pitch")


if __name__ == "__main__":
    unittest.main()
