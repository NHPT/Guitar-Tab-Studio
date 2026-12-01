# Basic Pitch raw activation separability audit v1 preregistration

Status: frozen before implementation and before the formal calibration audit.
This is a training-only feasibility audit, not a model-training run.

## Question

Residual pitch completion v1 showed that a learned global CQT embedding could
not separate missing reference pitches from absent pitches at the required
precision and recall. This audit asks a narrower question:

> At an onset group already emitted by the production Basic Pitch frontend,
> do Basic Pitch 0.4 raw onset, note, and contour activations directly
> separate an absent reference pitch from all other absent guitar-range
> pitches?

The audit cannot create an onset group, train a head, alter a candidate,
choose a governed-validation threshold, or authorize a production change.

## Frozen boundary

Only the 268-track formal-v2 calibration partition inside formal-v3 train is
allowed. The partition fraction is `0.20`, its seed is `20261122`, and its
selected-key SHA-256 is
`c45b0af54438e183b5e39bd97e79185a74be2170d35ca1f91e47ef490feeaf0f`.
The 24 Guitar-TECHS P3 records remain outside calibration.

The audit must reject validation/test records, review paths, sealed paths,
quarantined references, duplicate track IDs, duplicate audio paths, duplicate
cache identities, paths outside the training root, and any partition drift.
It must not read governed candidate reports, pending review queues, sealed
assets, test splits, or residual-pitch-completion training output.

| Frozen input | SHA-256 |
|---|---|
| Formal-v3 manifest | `cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d` |
| Formal-v3 train candidate-cache set | `9c7bf7dfbeb85146c8bf2c2dcd5a15772d2c62f1ea00b1665dd6a264e85e47c2` |
| Residual pitch completion v1 result | `968d3f02d98b53a830e728433c2dc7ee9c7c4647bc7300ce1c92a9abeb2b4631` |
| Basic Pitch Core ML model tree | `235fbb1bd06e85fc25706e6cf63344f10d60e911da6a26258128438585e3bf5e` |

The fixed runtime is Basic Pitch `0.4.0`. Its raw outputs are `onset` and
`note` matrices with 88 columns for MIDI 21 through 108, and a `contour`
matrix with 264 columns at three bins per semitone. Frame times must use
Basic Pitch 0.4 `model_frames_to_time`; a replacement linear time formula is
not allowed.

## Existing candidate groups only

The base frontend remains onset threshold `0.35`, frame threshold `0.25`,
and minimum note length `70 ms`. Existing candidates are grouped within
`45 ms`. References are grouped by onset and unique string under the same
`45 ms` rule, then assigned to the nearest existing candidate group within
`50 ms`.

Candidates and references whose own onset satisfies
`excluded.start <= onset < excluded.end` are excluded. Reference pitch is
annotation-specific open-string tuning plus absolute physical fret; capo is
metadata and is not added. Only MIDI 40 through 88 is audited.

For every eligible existing candidate group:

1. all base candidate pitches in MIDI 40 through 88 are masked;
2. each remaining pitch bin is one audit item;
3. an item is positive only when that physical pitch belongs to a reference
   assigned to the group and is absent from the base candidate mask;
4. every other absent pitch is a negative, including every absent pitch at an
   unmatched candidate group;
5. multiple strings with the same physical pitch produce one set-valued
   positive.

No negative subsampling, class balancing, source weighting, or unsupported
pitch filtering is allowed.

## Raw local evidence

For each existing group and each MIDI 40 through 88 pitch, cache exactly:

- `onset_peak`: maximum raw onset activation from `group onset - 50 ms`
  through `group onset + 50 ms`;
- `note_peak`: maximum raw note activation from `group onset - 50 ms`
  through `group onset + 70 ms`;
- `contour_peak`: maximum raw contour activation over the pitch's three
  contour bins and the same `-50 ms` through `+70 ms` interval.

Window endpoints are inclusive. At least the nearest Basic Pitch frame must
be used if floating-point boundaries would otherwise select no frame.
Activations remain float32 in the cache. Cache files must include strict
schema, model, candidate-cache, group-count, shape, range, and content
validation. They may contain hashes but no track ID, audio path, or source
label. Preparing a raw cache must not modify the existing candidate cache.

## Frozen score grid

The following score functions are fixed:

1. `onset`: `onset_peak`;
2. `onset_note_min`: `min(onset_peak, note_peak)`;
3. `onset_note_geomean`: square root of
   `onset_peak * note_peak`;
4. `all_min`: minimum of onset, note, and contour peaks;
5. `all_geomean`: cube root of their product.

Each score is evaluated at thresholds
`0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90`.
After thresholding, retain the highest scoring absent pitches per group under
fixed caps `1`, `2`, `3`, and unbounded. Ties use lower MIDI pitch first.
Every non-retained positive remains a false negative; all predicted negatives
remain eligible false positives. The grid therefore does not discard
negative audit items.

Select among gate-passing rules by higher F1, higher precision, higher recall,
higher threshold, lower finite cap, then the score-function order above.

## Stop gate

A rule passes only when aggregate added-pitch precision is at least `0.75`
and missing-pitch recall is at least `0.10`. Metrics use only the frozen
training-internal calibration partition.

If no rule passes, stop the Basic Pitch-derived raw-activation and nearby
pitch-local CQT route. Do not tune windows, formulas, thresholds, rank caps,
frontend thresholds, or source-specific rules, and do not read governed
validation results.

If a rule passes, the result authorizes only a separate preregistration for a
pitch-local completion architecture. It does not authorize model training,
governed evaluation, runtime integration, or production promotion.

## Fixed outputs

- raw local cache:
  `apps/api/data/training/.basic-pitch-raw-activation-v1/`;
- aggregate report:
  `apps/api/data/training/reports/basic-pitch-raw-activation-separability-v1.json`;
- decision:
  `docs/basic-pitch-raw-activation-separability-v1-result.md`.

The aggregate report may contain contracts, counts, metrics, runtime/model
versions, and deterministic hashes. It must not contain track IDs, group IDs,
audio paths, cache filenames, source labels, or per-track metrics.
