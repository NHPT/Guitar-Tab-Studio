"""V2 contract checks with memory fixtures only, no official quality metrics."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from stringtrace_ml.pitch_completion_v2_inputs import (
    existing_examples, group_indexes,
)
from stringtrace_ml.pitch_completion_v2_model import (
    V2Model, append_supplements, audio_features, decode_masks, dense_targets, v2_loss,
)


def recipe():
    return json.loads(Path("configs/pitch-completion-v2-training.json").read_text())


def track():
    return {
        "track_id": "fixture", "source": "fixture", "label_policy": "positive-only",
        "duration": 3, "tuning": [64, 59, 55, 50, 45, 40],
        "excluded_ranges": [], "unknown_string_intervals": [],
        "provenance": {"dataset": "AG-PT-set"},
        "events": [{"onset": 1, "offset": 1.2, "string": 1, "fret": 0,
                    "pitch": 64, "positive_label_valid": True}],
    }


class TargetContractTest(unittest.TestCase):
    def test_unknown_intervals_do_not_supply_dense_negative_labels(self):
        r, t = recipe(), track()
        times = np.arange(56) * r["hop"] / r["sample_rate"] * 8
        labels = dense_targets(t, 1, times, r)
        self.assertTrue(torch.equal(labels["pitch_mask"], labels["dense_pitch"].bool()))
        self.assertTrue(torch.equal(labels["onset_mask"], labels["dense_onset"].bool()))
        self.assertTrue((labels["fret"][labels["fret_mask"]] > 0).all())

    def test_same_string_overlaps_are_masked_and_repeated_attacks_survive(self):
        r, t = recipe(), track()
        t["events"].append({**t["events"][0], "onset": 1.1, "offset": 1.3, "fret": 2, "pitch": 66})
        times = np.arange(56) * r["hop"] / r["sample_rate"] * 8
        labels = dense_targets(t, 1, times, r)
        absolute = times + 1 - r["pre_onset_seconds"]
        collision = (absolute >= 1.1) & (absolute < 1.2)
        self.assertFalse(labels["fret_mask"][torch.from_numpy(collision), 0].any())
        self.assertEqual(len(group_indexes(t["events"], .15, distinct_strings=True)), 2)

    def test_known_empty_groups_remain_negatives_and_sparse_unknown_groups_are_masked(self):
        r, t = recipe(), track()
        candidates = [{"onset": 1, "offset": 1.2, "pitch": 64},
                      {"onset": 2, "offset": 2.2, "pitch": 64}]
        before = copy.deepcopy(candidates)
        examples = existing_examples(t, candidates, r)
        self.assertTrue(examples[0]["completion_supervised"])
        self.assertEqual(examples[0]["target_pitches"], [])
        self.assertFalse(examples[1]["completion_supervised"])
        t["provenance"]["dataset"] = "GuitarSet"
        self.assertTrue(existing_examples(t, candidates, r)[1]["completion_supervised"])
        self.assertEqual(candidates, before)

    def test_two_reference_attacks_cannot_be_merged_into_one_completion_target(self):
        r, t = recipe(), track()
        t["events"].append({**t["events"][0], "onset": 1.01, "offset": 1.3, "fret": 2, "pitch": 66})
        examples = existing_examples(t, [{"onset": 1, "offset": 1.4, "pitch": 60}], r)
        self.assertFalse(examples[0]["completion_supervised"])
        self.assertEqual(examples[0]["mask_reason"], "reference-string-collision")

    def test_supplements_preserve_dicts_and_reject_duplicates(self):
        base = [{"onset": 1., "offset": 1.2, "pitch": 64, "confidence": .8, "extra": "preserved"}]
        before = copy.deepcopy(base)
        output = append_supplements(base, [0], [67], {67: .7})
        self.assertEqual(base, before)
        self.assertIs(output[0], base[0])
        self.assertEqual(output[1]["onset"], base[0]["onset"])
        for pitches in ([64], [67, 67], [39]):
            with self.assertRaises(ValueError):
                append_supplements(base, [0], pitches, {p: .7 for p in pitches})


class ModelContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_encoder_shape_cpu_determinism_and_finite_optimizer_update(self):
        r = recipe()
        window = np.zeros(int(round(r["window_seconds"] * r["sample_rate"])), np.float32)
        window[12000:16000] = np.sin(np.arange(4000) * .02) * .2
        feature = audio_features(window, r)
        self.assertEqual(feature.shape, (6, 513, 442))
        model = V2Model(r, reduced=True)
        model.eval()
        inputs = torch.from_numpy(feature.astype(np.float32))[None]
        mask = torch.zeros(1, 49)
        with torch.no_grad():
            first, second = model(inputs, mask), model(inputs, mask)
        self.assertTrue(all(torch.equal(first[k], second[k]) for k in first))
        self.assertEqual(first["pitch"].shape, (1, 56, 49))
        self.assertEqual(first["fret"].shape, (1, 56, 6, 26))
        self.assertEqual(first["cardinality"].shape, (1, 7))
        times = np.arange(56) * r["hop"] / r["sample_rate"] * 8
        labels = {k: v[None] for k, v in dense_targets(track(), 1, times, r).items()}
        target = torch.zeros(1, 49)
        target[0, 24] = 1
        batch = {**labels, "target": target, "candidate_mask": mask,
                 "cardinality": torch.tensor([1]), "completion_weight": torch.ones(1)}
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        loss, _ = v2_loss(model(inputs, mask), batch, r)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        before = next(model.parameters()).detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, next(model.parameters()).detach()))

    def test_unknown_mask_has_no_gradient_and_decoder_cannot_add_present_pitch(self):
        r = recipe()
        output = {
            "pitch": torch.zeros(1, 2, 49, requires_grad=True),
            "onset": torch.zeros(1, 2, 49, requires_grad=True),
            "fret": torch.zeros(1, 2, 6, 26, requires_grad=True),
            "completion": torch.full((1, 49), 8., requires_grad=True),
            "cardinality": torch.tensor([[-8., 8., -8., -8., -8., -8., -8.]], requires_grad=True),
        }
        mask = torch.zeros(1, 49)
        mask[0, 0] = 1
        batch = {
            "dense_pitch": torch.zeros(1, 2, 49), "dense_onset": torch.zeros(1, 2, 49),
            "pitch_mask": torch.zeros(1, 2, 49), "onset_mask": torch.zeros(1, 2, 49),
            "fret": torch.zeros(1, 2, 6, dtype=torch.long), "fret_mask": torch.zeros(1, 2, 6),
            "target": torch.zeros(1, 49), "candidate_mask": mask,
            "cardinality": torch.tensor([0]), "completion_weight": torch.zeros(1),
        }
        loss, _ = v2_loss(output, batch, r)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertTrue(all(v.grad.abs().sum().item() == 0 for v in output.values()))
        added, _ = decode_masks(output, mask, .5)
        self.assertFalse(added[0, 0])
        self.assertEqual(added.sum().item(), 1)


if __name__ == "__main__":
    unittest.main()
