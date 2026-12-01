# Pitch completion v2 preregistration draft

Status: historical proposal, amended before the first v2 metric on 2026-11-25.
CPU/GPU research training is explicitly authorized. The controlling startup
protocol is `pitch-completion-v2-training-amendment.md` and the exact recipe is
`../configs/pitch-completion-v2-training.json`. The input preparation commitment
freezes the recipe, implementation, audio, candidates, and partition before
model creation. Conflicting startup requirements below are superseded.

## Hypothesis

A guitar-domain encoder trained from scratch with dense pitch, onset, and
string/fret supervision can learn missing-pitch evidence that was absent from
the frozen v12 spectral embedding, Basic Pitch raw activations, and Slakh MT3
event stream.

The isolated question is:

> Can an onset-group-conditioned, cardinality-aware multi-pitch head recover
> missing pitches with added-pitch precision at least `0.75` and missing-pitch
> recall at least `0.10`, without changing any existing onset or candidate?

This is not an onset-recovery, string-assignment, technique, decoder, or
end-to-end retraining experiment.

## Closed predecessors

The following are explicitly closed and may not be reused as v2 inputs:

- residual pitch completion v1 architecture, v12 spectral embedding, loss,
  positive weights, and thresholds;
- Basic Pitch raw onset, note, contour, and nearby pitch-local CQT features;
- `slakh_f1_0.65.pth`, its decoder, timing shifts, filters, rank caps,
  thresholds, fine-tuning, and neighboring MT3 checkpoints;
- official MT3, MERT, music2vec, SynthTab, GOAT, GAPS, DadaGP, and any other
  weight or data artifact without a production-compatible file-level license
  and complete training lineage.

The consumed 268-track calibration partition, with selected-key SHA-256
`c45b0af54438e183b5e39bd97e79185a74be2170d35ca1f91e47ef490feeaf0f`,
is excluded from the current v2 starting pool. It may never be relabeled as
fresh independent validation or reused for post-hoc tuning.

This is not a permanent training prohibition. Before any v2 experiment, a new
frozen preregistration may explicitly reclassify licensed records from this
partition as training-only, with new separate selection/evaluation boundaries
and a preserved exposure ledger. This draft performs no such reclassification.

## Data boundary to freeze

### Eligible existing pool

The starting pool is the former 729-track gradient partition:

- 384 GuitarSet tracks;
- 209 AG-PT-set tracks;
- 34 Guitar-TECHS tracks;
- 102 project-synthetic tracks;
- 8.3360 hours and 87,107 reference events;
- 81,470 existing candidate groups;
- 8,703 positive completion groups and 10,972 missing-pitch targets.

The final preregistration must record the formal-v3 manifest, candidate-cache,
audio-set, selected-track, and source-ledger SHA-256 values. It must not embed
track IDs or local paths in user-facing reports.

### New Guitar-TECHS data

The acquisition audit must freeze:

- a content-level allocation of chord and scale exercises before any metrics;
- P1 views of training-assigned content as training-eligible;
- P2 views of gate-assigned content as unread validation-only;
- the opposite performer's views of each content item as quarantined;
- official archive size and MD5;
- local archive and extracted-file SHA-256;
- raw MIDI timestamps;
- separately persisted deterministic alignment corrections;
- performer, recording, modality, and derivation lineage.

All audio views from one underlying performance must remain in one partition.
P2 labels and candidate metrics may be validated structurally, but their
quality aggregates must remain unread until the selected v2 checkpoint and
decoder are frozen.

P2 is a proposed boundary, not a verified independent dataset. Shared P1/P2
chord or scale content must be grouped into one role. The final input audit
must state which recording, content, performer, and session relations are
disjoint and which are already known from historical evaluation.

The official ZIP directory audit found the same 28 chord and 12 scale exercise
identities in both performers. The acquisition implementation therefore ranks
content with SHA-256 over `[20261125, content_type, source_label]` and reserves
20% per content type, rounded to the nearest integer, for P2: six chord and
two scale exercises. P1 is eligible for the other 32 exercises. Opposite-side
recordings are quarantined. Exact audio, MIDI, and symbolic-content hashes can
still veto this allocation. This is a frozen data recipe, not model admission.

### Internal selection

A deterministic connected-component split must be generated before model
implementation. Components join records through performer, work, recording,
session, source audio, derived audio, and content fingerprints.

The split must:

- use only the eligible existing pool and P1 additions;
- reserve approximately 20% of components for internal selection;
- preserve at least 70% of GuitarSet completion targets in gradients;
- keep every P3 modality together;
- keep every synthetic derivative family together;
- have no audio, annotation, candidate-cache, or lineage overlap;
- publish only aggregate source counts and a selected-component digest.

The final split is immutable. No alternate seed or repartition is permitted
after any v2 metric is observed.

The existing-pool audit joins all 384 GuitarSet records into one component.
That component may remain entirely in gradients; it cannot contribute to both
training and internal selection. This is a limitation of the split, not by
itself a failed gate. The preliminary audit still fails for undocumented
lineage relations and has not admitted a split.

The joint audit aliases the verified old and new Guitar-TECHS source identity
and joins P1 chord/scale additions to the historical P1 performer component.
Two audio views remain one recording. Exact content checks compare physical
string/fret/pitch sequences, deriving omitted pitch from the old annotation's
tuning and absolute fret rather than treating an absent field as distinct
content.

These internal records have trained historical models. Holding them out of v2
gradients makes them internal development data only; it does not reset their
history or establish fresh independent validation.

## Candidate frontend and targets

The production frontend remains:

- Basic Pitch onset threshold `0.35`;
- frame threshold `0.25`;
- minimum note length `70 ms`;
- candidate groups within `45 ms`;
- reference groups matched within `50 ms`;
- MIDI pitch range 40 through 88.

For every existing candidate group:

1. preserve all base candidates byte-for-byte;
2. assign the nearest eligible reference group under the frozen matching rule;
3. target reference pitches absent from the base candidate mask;
4. set target cardinality to `0..6`;
5. mask already-present pitches from completion loss and decoding;
6. retain all zero-target groups as negatives;
7. reject any group requiring an out-of-range pitch or more than six missing
   pitches.

No supplemental event may create an onset group, change an onset, remove a
candidate, or emit a duplicate group/pitch pair.

## Frozen architecture proposal

The final preregistration may change numeric dimensions only before any model
implementation or model metric is produced.

### Input

- mono audio at 22,050 Hz;
- 2.56-second window from 0.64 seconds before to 1.92 seconds after the
  candidate-group onset;
- three deterministic complex STFT resolutions with window lengths 1024,
  2048, and 4096 and hop length 128;
- log magnitude plus normalized phase-difference channels;
- per-record amplitude normalization computed from the input window only.

No CQT, Basic Pitch activation, MT3 event, Demucs latent, or prior learned
feature is an input.

### Guitar-domain encoder

- frequency-preserving 2D convolutional stem;
- four depthwise-separable residual stages;
- temporal dilation in the final two stages;
- maximum 8 million trainable parameters;
- no frequency-axis global average before the auxiliary heads;
- initialized from the fixed training seed, with no external weights.

Three dense auxiliary heads supervise the shared encoder:

1. 49-bin frame pitch activity;
2. 49-bin frame onset activity;
3. six independent string heads over silence plus frets 0 through 24.

Sparse-label sources contribute only where their labels are declared complete.
Unlabeled intervals do not become negative examples.

### Onset-group completion head

- extract encoded frames within 240 ms before and 480 ms after the group;
- concatenate the 49-bin candidate mask and group-relative time embedding;
- use 49 learned pitch queries with two cross-attention layers;
- emit 49 absent-pitch logits;
- emit a separate seven-class missing-cardinality distribution for `0..6`;
- mask present pitches before loss and decoding.

The decoded count is the cardinality argmax. If it is zero, emit nothing.
Otherwise, rank absent pitches by the joint incomplete-group and pitch
probability and emit at most that count, subject to the selected global
probability threshold. Source-specific thresholds and per-source heads are
prohibited.

Supplemental duration is the median duration of the base candidates in the
group. Supplemental confidence is the joint probability. Existing candidates
and downstream string assignment remain unchanged.

## Objective and optimization

The CPU preregistration must supply exact coefficients, dimensions, seed,
sampling, decoder, and resource budgets before the first CPU model metric.
The full-run preregistration must commit to those decisions before GPU use;
CPU gate results cannot be used to retune them.
The objective families are fixed now:

- dense frame pitch binary cross-entropy;
- dense onset focal loss;
- six-string fret cross-entropy with unknown-label masking;
- group completion asymmetric focal loss over absent pitches;
- missing-cardinality cross-entropy;
- probability calibration score on the internal-selection partition only,
  used for reporting rather than a gradient-bearing loss.

The internal-selection partition never contributes gradients, fitted loss
coefficients, class weights, or negative-sampling decisions.

No source-specific output threshold, post-hoc filter, timing shift, alternate
decoder, or validation-informed negative sampling is allowed.

The full run is limited to one architecture, one seed, one optimization
schedule, and one threshold grid. A failed run closes nearby changes to layer
count, width, loss weights, epochs, augmentations, and thresholds.

## Pre-GPU gates

### G0: license and artifact gate

Pass only if all four Guitar-TECHS archives match their published identities,
the extracted assets inherit the verified CC BY 4.0 source identity, and no
unapproved external weight or source is present.

### G1: alignment and isolation gate

Pass only if:

- every admitted audio/MIDI pair has a deterministic correction record;
- correction magnitude is at most 150 ms;
- positive-only supervision and unknown-interval masks are enforced for
  unreviewed P1 labels; human residual/completeness review is optional for
  research startup and its actual status remains unmodified;
- v2 train and internal selection have zero cross-component overlap;
- proposed P2 validation has no recording, source-audio, annotation, shared
  musical content, or derived-audio overlap with v2 train/internal selection;
- historical evaluation roles remain evaluation-only, with known performer
  exposure documented; the P2 technique and chord/scale records share a
  performer and cannot be claimed to be performer-independent;
- review and production-sealed assets are inaccessible to training and model
  selection; isolation checks use existing exclusion commitments rather than
  opening protected records;
- P2 population and independence are checked at evaluation admission after
  model freeze, not at research training startup;
- all input and partition hashes are frozen.

The P1 manual-review material recipe is fixed before model metrics: include
every training-eligible recording, both audio views, and the unique raw-onset
groups nearest the 10th, 50th, and 90th percentiles. Export 0.4 seconds before
and 0.8 seconds after each estimated onset, clipped to the actual audio bounds.
The reviewer records the observed source-audio onset in a separate CSV; the
estimated onset is never accepted as human truth. This package supplies
training-side review materials only. It neither proves complete annotations
nor satisfies the isolated P2 review requirement.

### G2: CPU implementation gate

Run without governed, P2, historical test, review, or sealed data:

- two identical forward passes must be bitwise deterministic on CPU;
- all losses and gradients must remain finite;
- a fixed 512-group balanced diagnostic subset must overfit to completion F1
  at least `0.95`;
- decoded events must preserve every base candidate and onset;
- peak resident memory must remain within the final declared CPU budget.

Failure indicates an implementation or capacity error and blocks GPU use.

### G3: low-cost CPU quality gate

Train a reduced-width encoder and the same output contract for one fixed epoch
on a deterministic subset of v2 training, then evaluate internal selection
once.

The pilot must reach:

- added-pitch precision at least `0.50`;
- missing-pitch recall at least `0.10`;
- at least 50 true-positive additions;
- zero changed, removed, duplicated, or newly timed base candidates.

The pilot is a rejection gate only. Its checkpoint, threshold, and metrics
cannot initialize or tune the full model.

## Full-run selection gate

The full model may run only after G0-G3 pass and this document is replaced by
a frozen preregistration with exact hashes, dimensions, coefficients,
optimization, augmentation, epochs, seed, threshold grid, runtime image, and
resource budget.

Selection uses internal data only. An epoch/threshold is eligible only if:

- added-pitch precision is at least `0.75`;
- missing-pitch recall is at least `0.10`;
- at least 100 missing pitches are recovered;
- every source with at least 100 positive targets has precision at least
  `0.60`;
- dense pitch and onset metrics do not regress from their epoch-zero
  train-only baselines;
- no base candidate or onset changes.

Select highest completion F1, then precision, recall, true positives, higher
threshold, and earlier epoch. If no pair is eligible, stop without reading P2
or governed validation.

## Independent and historical evaluation order

### 1. Unread P2 chord/scale validation

Open once after checkpoint and decoder freeze. Pass only if:

- at least 200 eligible missing-pitch targets remain after the frozen audit;
- added-pitch precision is at least `0.75`;
- missing-pitch recall is at least `0.10`;
- no base candidate or onset changes.

Failure closes v2 without governed or historical evaluation.

### 2. Historical governed regression

Evaluate once in this order:

1. GuitarSet governed validation;
2. AG-PT-set validation;
3. Guitar-TECHS historical P2 technique validation.

Each source must satisfy the existing completion precision/recall gate. Pitch
F1 must strictly improve, while TAB F1, onset F1, and repeated TAB recall must
not decrease from the frozen v24 baselines. Failure stops the sequence.

These sets are historical regression evidence, not independent validation.

### 3. Production sealed evaluation

Prohibited during v2 feasibility, training, selection, debugging, and research
promotion. V2 cannot change the production backend until the separate sealed
gate contains the required new real recordings and passes all production
thresholds.

## Stop conditions

Stop the route without a nearby retry if any of the following occurs:

- a required license or archive identity is absent or contradictory;
- P2 cannot supply the minimum independent completion population;
- alignment or lineage isolation fails;
- G2 or G3 fails;
- full-run internal selection fails;
- unread P2 validation fails;
- any historical source regresses;
- the implementation requires a closed predecessor or source-specific rule.

Acquiring genuinely new, license-verified guitar data or proposing a
materially different objective requires a new feasibility review and
preregistration, not an amendment after metrics are known.

## Planned outputs

- data acquisition audit:
  `reports/pitch-completion-v2-data-acquisition-audit.json`;
- partition audit:
  `reports/pitch-completion-v2-partition-audit.json`;
- CPU implementation report:
  `reports/pitch-completion-v2-cpu-implementation-gate.json`;
- CPU quality pilot:
  `reports/pitch-completion-v2-cpu-quality-gate.json`;
- full training log:
  `reports/pitch-completion-v2-training.jsonl`;
- independent P2 report:
  `reports/pitch-completion-v2-p2-independent.json`;
- governed reports:
  `reports/pitch-completion-v2-governed-*.json`;
- selected checkpoint:
  `checkpoints/pitch-completion-v2.pt`;
- final decision:
  `docs/pitch-completion-v2-result.md`.

Private research recovery snapshots are permitted during training. Only a
checkpoint passing the full-run selection gate may be labeled selected.
