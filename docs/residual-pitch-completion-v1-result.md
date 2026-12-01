# Residual pitch completion v1 result

Status: rejected at the training-only calibration gate. No checkpoint was
written, and governed GuitarSet, AG-PT-set, and Guitar-TECHS candidate reports
were not read.

## Frozen run identity

| Evidence | SHA-256 |
|---|---|
| Preregistration | `340da4e4b7ed8ba7f459e4b3757b776f42e965ff57c9a65af4e57eaaf8f63f78` |
| Input audit | `279457650ebfefa17fad3798be521a6bd4fd7e4ccea7b840db2f64bf0f4191a7` |
| Training log | `f44d06cef8ed8c48fdb58219e1a8dd418e5009e3c902ab9a026ed8f1dc3f680d` |
| Formal-v3 manifest | `cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d` |
| Candidate-cache set | `9c7bf7dfbeb85146c8bf2c2dcd5a15772d2c62f1ea00b1665dd6a264e85e47c2` |
| Position checkpoint v12 | `3e1e3507627b15c7ec1863022e6ae2ad8da5717a73cab7b6352d90e0d108c5dd` |

The deterministic partition contains 729 gradient tracks and 268
training-only calibration tracks. Gradient data contains 81,470 candidate
groups, 8,703 groups with at least one completion target, and 10,972 unique
group-pitch targets across 47 supported MIDI bins. Calibration contains
24,470 groups and 2,670 targets. All 997 feature caches already existed; the
run generated no replacement features.

## Training-only result

The fixed gate required one epoch/threshold pair with added-pitch precision
at least `0.75` and missing-pitch recall at least `0.10`.

| Epoch | Representative threshold | Precision | Recall | F1 | Decision |
|---:|---:|---:|---:|---:|---|
| 1 | `0.60` | `0.173554` | `0.165169` | `0.169257` | fail precision |
| 2 | `0.70` | `0.241830` | `0.263296` | `0.252107` | fail precision |
| 3 | `0.70` | `0.243902` | `0.314607` | `0.274779` | fail precision |

The strongest point that retained at least `0.10` recall was epoch 2,
threshold `0.80`: precision `0.386728`, recall `0.126592`. Epoch 3 at the same
threshold reached precision `0.381407` and recall `0.164419`.

High thresholds did not satisfy both conditions. Epoch 3 at `0.90` reached
precision `0.674419` but only `0.043446` recall. Epoch 1 at `0.90` had no
false positives, but recovered only four of 2,670 targets (`0.001498` recall).
No pair was eligible, so `selected` remained null.

## Decision

The onset-local CQT patch contains some completion signal, but this
50,609-parameter mask-conditioned head does not separate true missing pitches
from the much larger inactive pitch space at usable precision and recall.
The result is not close enough to justify weakening the precision gate.

The experiment is closed:

- no checkpoint or research bundle is retained;
- no governed or cross-source evaluation is authorized;
- do not retry nearby thresholds, positive weights, extra epochs, hidden
  sizes, or dropout values;
- do not claim the failed head as progress toward the production model.

The broader audit conclusion remains valid: missing pitch candidates are a
large oracle bottleneck. A successor requires materially stronger evidence,
such as a pretrained multi-pitch representation or pitch-local harmonic
features with an independent feasibility audit. It must be preregistered as a
new architecture rather than presented as a continuation of v1.
