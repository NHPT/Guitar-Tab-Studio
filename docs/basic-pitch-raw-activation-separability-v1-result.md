# Basic Pitch raw activation separability audit v1 result

Status: rejected at the fixed training-only separability gate. No checkpoint
was created, and no governed validation report, review queue, test split, or
sealed asset was read.

## Frozen evidence

| Evidence | SHA-256 |
|---|---|
| Preregistration | `52c658f17917c1c682b231170dca88d48fec39469d8e859385fa200641b77fbc` |
| Aggregate report | `4ff2a813283970cb40ac191ccab25f0715a1e0aa7c8161fa73401deb1f95ca62` |
| Raw semantic cache set | `a1b4cd62e850fe4b2b8c38e2ce64abaf4d3fa61b21417fe00e8defb247708d9f` |
| Formal-v3 manifest | `cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d` |
| Formal-v3 train candidate-cache set | `9c7bf7dfbeb85146c8bf2c2dcd5a15772d2c62f1ea00b1665dd6a264e85e47c2` |
| Basic Pitch Core ML model tree | `235fbb1bd06e85fc25706e6cf63344f10d60e911da6a26258128438585e3bf5e` |

The audit used only the frozen 268-track training-internal calibration
partition. Its partition SHA-256 remained
`c45b0af54438e183b5e39bd97e79185a74be2170d35ca1f91e47ef490feeaf0f`.
All 268 raw caches were generated once and passed strict schema, model,
candidate-cache, group-shape, range, and semantic-content validation.

## Audit population

| Count | Value |
|---|---:|
| Existing candidate groups | 24,470 |
| Existing candidate events | 43,147 |
| Base pitch items masked | 43,141 |
| Absent pitch items evaluated | 1,155,889 |
| Missing-reference positives | 2,670 |
| Absent negatives | 1,153,219 |
| Matched reference groups | 16,050 |
| Matched candidate groups | 15,891 |
| Reference groups with no onset group | 522 |
| Excluded candidate/reference events | 0 / 0 |
| Out-of-range reference events | 0 |

The positive prevalence among all absent MIDI 40 through 88 items was about
`0.231%`. No negatives were sampled away, including absent pitches at
candidate groups with no matched reference.

## Frozen-grid result

The gate required added-pitch precision at least `0.75` and missing-pitch
recall at least `0.10`. None of the 240 fixed score, threshold, and per-group
cap combinations reached precision `0.75`.

| Operating point | Score / threshold / cap | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Best F1 | `onset_note_min / 0.40 / 1` | `0.193359` | `0.222472` | `0.206897` |
| Best precision with recall `>= 0.10` | `onset_note_min / 0.60 / 1` | `0.243902` | `0.138577` | `0.176738` |
| Maximum precision anywhere | `onset_note_min / 0.70 / 1` | `0.251923` | `0.098127` | `0.141240` |
| Best onset-only precision | `onset / 0.90 / 1` | `0.224747` | `0.033333` | `0.058056` |

The best-F1 rule recovered 594 positives but emitted 2,478 false positives.
The strongest rule retaining the required recall recovered 370 positives and
emitted 1,147 false positives. Adding exact-pitch contour evidence did not
improve separation: both contour-inclusive fixed scores had lower maximum
precision than the onset-plus-note minimum.

## Decision

Basic Pitch raw local activations contain some missing-pitch signal, but they
do not separate true missing pitches from the full absent pitch space at a
usable operating point. The maximum observed precision was about one third
of the required gate.

This experiment closes the Basic Pitch-derived raw-activation and nearby
pitch-local CQT route:

- do not retry nearby windows, score formulas, thresholds, rank caps,
  frontend thresholds, or source-specific rules;
- do not train a head on these frozen raw features or reinterpret the failed
  audit as model progress;
- do not read governed validation results for this route;
- do not change the default Worker frontend or retain a research checkpoint.

The next model investigation must use a materially different, license-verified
pretrained multi-pitch representation. Its actual weights, dataset terms,
commercial-use constraints, pitch/time mapping, and local reproducibility
must be audited before a new architecture is preregistered. Human residual
onset review remains independent and does not change this decision.
