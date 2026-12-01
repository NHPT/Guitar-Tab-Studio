# Residual frontend coverage v1 audit

Status: complete. This is an aggregate-only audit of the frozen Basic Pitch
candidate frontend. It read governed train/validation manifests and existing
candidate caches only. It did not generate caches, inspect review queues,
read sealed assets, or access any test split.

## Contract

The audit uses the production candidate frontend without threshold search:

- Basic Pitch onset `0.35`, frame `0.25`, minimum note length `70 ms`;
- candidate onset groups within `45 ms`;
- reference groups matched to the nearest candidate group within `50 ms`;
- repeated same-string/same-fret references within `0.75 s`;
- physical pitch from each annotation's tuning plus absolute fret;
- reference and candidate events with `start <= onset < end` excluded before
  grouping.

Every eligible reference event belongs to exactly one category:

1. no candidate onset group;
2. a candidate onset group exists but does not contain the reference pitch;
3. both onset group and pitch are present and downstream-recoverable.

The report contains source-level aggregates and manifest/cache hashes only.
It contains no track, group, audio, or local-path identity.

## Frozen evidence

| Evidence | SHA-256 |
|---|---|
| Validation audit report | `bcc80461d781f9adee89afc300933b57564991ef73767294514a53afc1031b15` |
| Formal-v3 train audit report | `a0f9c738e4ea49778ba2d7a26e2ec2596a4af411ff45b4907872550bd7eb52b0` |
| GuitarSet governed manifest | `7646fcb2e321b48e85c8e4b4f0c2ed278cc05f0b7267cc97c4daa2e673443e2d` |
| AG-PT validation manifest | `83abea78a2786131bdf3776def93d80c4141cb825afadf44a7908c925d67d708` |
| Guitar-TECHS validation manifest | `6f796466be2cae19783c177b4a821389a1f1fee3a7d1346e98dd1c4761540a4b` |
| Formal-v3 manifest | `cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d` |
| Validation cache set, 204 files | `f26a83731921d864daab252f85e76f651c2e7469657fc6212e814954f98d6151` |
| Formal-v3 train cache set, 997 files | `9c7bf7dfbeb85146c8bf2c2dcd5a15772d2c62f1ea00b1665dd6a264e85e47c2` |

The machine-readable reports are
`reports/residual-frontend-coverage-v1.json` and
`reports/residual-frontend-formal-v3-train-v1.json`.

## Validation result

| Source | Tracks | References | No onset group | Onset present, pitch absent | Onset and pitch covered |
|---|---:|---:|---:|---:|---:|
| GuitarSet | 120 | 20,506 | 884 | 2,937 | 16,685 (`81.37%`) |
| AG-PT-set | 72 | 3,690 | 15 | 98 | 3,577 (`96.94%`) |
| Guitar-TECHS | 12 | 1,090 | 47 | 33 | 1,010 (`92.66%`) |
| Total | 204 | 25,286 | 946 | 3,068 | 21,272 (`84.13%`) |

The frozen frontend finds an onset group for `96.26%` of all references. Of
the 4,014 uncovered references, 3,068 (`76.43%`) already have an onset group
and lack only the correct pitch. Missing onset groups account for 946
(`23.57%`) of the deficit.

Repeated references have the same shape:

| Scope | Repeated references | No onset group | Onset present, pitch absent | Onset and pitch covered |
|---|---:|---:|---:|---:|
| All sources | 12,550 | 471 | 1,732 | 10,347 (`82.45%`) |

Guitar-TECHS contributes only six repeated references, so its `33.33%`
repeated onset/pitch coverage is not a stable source-level estimate.

The frontend produced 50,337 candidate events in 27,536 groups. Only 21,157
candidate events match a reference pitch assigned to their group; 29,180 are
inactive under this oracle. Recovery therefore cannot be judged by recall
alone. Any supplemental frontend must control added-candidate precision and
pass end-to-end onset, TAB, and repeated-note preservation gates.

## Training-side result

Formal-v3 train contains 997 tracks and 110,996 reference events:

| Category | Events |
|---|---:|
| No onset group | 3,773 |
| Onset present, pitch absent | 13,654 |
| Onset and pitch covered | 93,569 |

Of the 17,427 uncovered training references, 78.35% are pitch-completion
targets at already detected onset groups. This provides substantially broader
supervision than the pending manual residual-onset queue and does not depend
on unreviewed labels.

## Decision

Do not run another global low-threshold Basic Pitch retry. Earlier
`0.25 / 0.20` supplementation already introduced enough inactive candidates
to produce only microscopic downstream gains, and this audit shows that
three quarters of the remaining oracle deficit is pitch-local rather than
onset-local.

Proceed with one preregistered onset-conditioned pitch-completion experiment.
It may add absent pitches only inside frozen production candidate groups. It
must not create onset groups, remove Basic Pitch candidates, change string
assignment, tune source-specific thresholds, or use pending human reviews.
The fixed contract and stop gates are in
`residual-pitch-completion-v1-preregistration.md`.

That experiment was implemented and completed. It failed the training-only
precision/recall gate, wrote no checkpoint, and did not read governed
evaluation results. The final stop decision is in
`residual-pitch-completion-v1-result.md`.
