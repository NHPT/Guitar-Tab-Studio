# Guitar Tab Studio model training

## Scope

The trainable transcription backend predicts two synchronized targets:

1. Fret activity: one of silence or fret 0-24 for each of six strings.
2. Re-articulation onset: one independent attack probability for each string.

The separate onset head is required for repeated attacks on the same string and
fret. A frame-only pitch model cannot distinguish those attacks while the note
remains active.

Technique classification remains a separate stage. A trained string/fret model
must not have its positions rewritten by the legacy fingering heuristics.

`tabcnn-gru-v2` keeps the pooled CQT frequency positions before the recurrent
layers. The retired v1 encoder averaged the complete frequency axis and could
learn attack timing but discarded much of the information required to identify
pitch, string and fret. Checkpoint loading remains backward compatible with v1.

## Data contract

Training manifests use JSON Lines schema version 1. Every record contains:

- `track_id`: unique excerpt identifier.
- `group_id`: schema v1 compatibility identifier. It must conservatively group
  every record connected by performer, original work, recording session or
  derived-audio lineage; it cannot represent only one of those dimensions.
- `audio`: path relative to the manifest. Absolute paths are rejected by the
  training and release governance gates.
- `split`: `train`, `validation`, or `test`.
- `tuning`: open-string MIDI pitches ordered string 1 through 6.
- `capo`: physical capo fret.
- `events`: onset, offset, physical string, absolute physical fret, technique
  and confidence. The UI subtracts the display capo when rendering TAB.
- `beats`, `bpm`, and `time_signature`.
- `provenance`: stable `source_id`, source version, license, rights basis,
  source/content hashes and transformation recipe.

No `group_id` may appear in more than one split.

The tracked source ledger is
`services/worker/stringtrace_ml/source_ledger.json`. It records each source
version, license URL, verification status, allowed purposes, rights flags and
hash policy. Audit a manifest before composition or training:

```bash
PYTHONPATH=services/worker .venv/bin/python \
  -m stringtrace_ml.data_sources \
  --manifest apps/api/data/training/guitarset/manifest.jsonl \
  --purpose training
```

The audit fails closed for unknown IDs, license mismatches, quarantined
sources, prohibited purposes and absolute local paths. Training entry points
run the same audit and store only manifest hashes, source counts and the ledger
identity in new checkpoints.

Community schema v2 stores `performer_id`, `work_id`, `recording_id`,
`session_id` and `lineage_id` separately. Its splitter builds connected
components across those relationships and audio fingerprints before assigning
a split.

## Community-governed data and experiments

The current repository-local review commands remain the authoritative workflow
until the community control plane is implemented. Future community
contributions must preserve the same event schema and hash guarantees while
adding stricter separation:

- A personal project correction is not a training label.
- A consented contribution first enters quarantine for rights, format, safety
  and duplicate checks.
- Raw submissions remain immutable and separate from consensus and adjudicated
  gold labels.
- Training datasets are frozen releases with provenance, license, group split,
  manifest hash and dataset card.
- Sealed evaluation records are never sent to annotation or training services.

Community experiments may select only approved dataset releases, recipes and
bounded parameters in the initial release. Each run must record the code
revision, container digest, dataset and split hashes, parameters, random seed,
environment lock, artifact hashes, metrics and model card. A community run can
register a candidate but cannot update the production model alias.

The role model, consensus rules, rights policy, DVC/MLflow integration and
delivery phases are specified in the
[community annotation and open training roadmap](community-ml-roadmap.md).

## Dataset policy

### GuitarSet

The importer reads the six per-string `note_midi` JAMS annotations without
requiring the `jams` Python package.

- Players `00-03`: train.
- Player `04`: validation.
- Player `05`: legacy held-out benchmark. It is no longer the final sealed test
  because multiple gated evaluations and later error analysis have used it.
- Microphone audio is preferred over hex-pickup mixes for real-world transfer.

Download the two required archives from the official Zenodo record with
verified, resumable HTTP range requests:

```bash
.venv/bin/stringtrace-download-guitarset \
  --output-directory apps/api/data/training/guitarset/downloads \
  --workers 8 \
  --chunk-mib 1
```

The command accepts only the official files and checks their published size
and MD5 before replacing the destination:

- `annotation.zip`: `b39b78e63d3446f2e54ddb7a54df9b10`
- `audio_mono-mic.zip`: `275966d6610ac34999b58426beb119c3`

Interrupted downloads resume from validated range parts. Do not extract an
archive until this command reports its MD5 as verified.

After extraction, convert the JAMS annotations and microphone recordings:

```bash
.venv/bin/stringtrace-import-guitarset \
  --root apps/api/data/training/guitarset \
  --audio-kind mic \
  --output apps/api/data/training/guitarset/manifest.jsonl
```

The full dataset is not downloaded automatically. Local free space must be
checked before importing GuitarSet or SynthTab.

### Licensed technique position transfer

The technique corpus can be converted into auxiliary standard-tuning
string/fret supervision without exposing its validation or test partitions:

```bash
.venv/bin/stringtrace-convert-technique-positions \
  --manifest apps/api/data/training/technique-combined-v2.jsonl \
  --output apps/api/data/training/technique-position-train-v1.jsonl \
  --audit-output apps/api/data/training/reports/technique-position-train-v1-audit.json
```

The converter resolves every record through the source ledger, exports only
the original `train` split, preserves `group_id`, writes relative audio paths
and drops positions outside frets 0-24. Guitar-TECHS is currently approved for
training. AG-PT-set is also approved after its CC BY 4.0 status was
independently verified against the official Zenodo record; only its
performer-grouped training split may enter training composition.
IDMT-SMT-GUITAR is CC BY-NC-ND 4.0 and is evaluation-only. Older generated
manifests do not override these policies.

The current acquisition snapshot is
`governed-v1/formal-training-manifest-v3.jsonl`. It preserves all four v2
sources, then adds 24 Guitar-TECHS P3 music tracks with 3,882 valid 0-24 fret
events. The result contains 1,117 records (997 train, 120 validation),
131,502 events and 144 groups. It has no test records, group split leakage or
source-policy violations. Its SHA-256 is
`cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d`.

The v2 snapshot remains
`governed-v1/formal-training-manifest-v2.jsonl`: 1,093 records (973 train,
120 validation), 127,620 events and 143 groups, SHA-256
`630d08ede28ba7c220793715738444dab22ca53e3cde3c2311bbc6b028879916`.
It preserves the original 600 GuitarSet, 12 Guitar-TECHS and 128 physical
synthetic records, then adds 353 AG-PT-set training records with 16,908 valid
0-24 fret events.

The v28 snapshot remains `formal-training-manifest.jsonl` with 740 records
and its original SHA-256
`cb8b456d4ca8736249d3494543a8019d459463d420fb939983865db194707a26`;
neither newer snapshot authorizes a production run by itself.
AG-PT-set validation is kept separate in
`governed-v1/agpt-position-validation.jsonl`: 72 records, 3,690 valid events,
one held-out performer group, SHA-256
`83abea78a2786131bdf3776def93d80c4141cb825afadf44a7908c925d67d708`.
It is marked evaluation-only and is not part of either formal training
snapshot.

Import and audit the P3 partition independently before composition:

```bash
.venv/bin/stringtrace-import-guitar-techs \
  --root apps/api/data/training/guitar-techs \
  --players P3 \
  --output \
    apps/api/data/training/guitar-techs/p3-music-technique-manifest-v1.jsonl

.venv/bin/stringtrace-convert-technique-positions \
  --manifest \
    apps/api/data/training/guitar-techs/p3-music-technique-manifest-v1.jsonl \
  --output \
    apps/api/data/training/governed-v1/guitar-techs-p3-music-position-train-candidate-v1.jsonl \
  --audit-output \
    apps/api/data/training/reports/guitar-techs-p3-music-position-train-candidate-v1-conversion.json

.venv/bin/stringtrace-audit-guitar-techs-p3 \
  --root apps/api/data/training/guitar-techs \
  --technique-manifest \
    apps/api/data/training/guitar-techs/p3-music-technique-manifest-v1.jsonl \
  --position-manifest \
    apps/api/data/training/governed-v1/guitar-techs-p3-music-position-train-candidate-v1.jsonl \
  --formal-manifest \
    apps/api/data/training/governed-v1/formal-training-manifest-v2.jsonl \
  --output \
    apps/api/data/training/reports/guitar-techs-p3-music-position-candidate-v1-audit.json
```

Only after that candidate audit passes, compose and audit formal-v3:

```bash
.venv/bin/stringtrace-compose-training-manifest \
  --manifest \
    apps/api/data/training/governed-v1/guitarset-mixture-combined.jsonl \
  --manifest \
    apps/api/data/training/governed-v1/guitar-techs-position-train.jsonl \
  --manifest \
    apps/api/data/training/governed-v1/agpt-position-train.jsonl \
  --manifest \
    apps/api/data/training/governed-v1/synthetic-physical-fret-v1/manifest.jsonl \
  --manifest \
    apps/api/data/training/governed-v1/guitar-techs-p3-music-position-train-candidate-v1.jsonl \
  --output \
    apps/api/data/training/governed-v1/formal-training-manifest-v3.jsonl \
  --report \
    apps/api/data/training/reports/governed-v1-formal-training-v3-composition.json

.venv/bin/stringtrace-data-source-audit \
  --manifest \
    apps/api/data/training/governed-v1/formal-training-manifest-v3.jsonl \
  --purpose training \
  --output \
    apps/api/data/training/reports/governed-v1-formal-training-v3-source-audit.json

.venv/bin/stringtrace-manifest-isolation \
  --reference-manifest \
    apps/api/data/training/governed-v1/formal-training-manifest-v3.jsonl \
  --candidate-manifest \
    apps/api/data/training/governed-v1/agpt-position-validation.jsonl \
  --candidate-manifest \
    apps/api/data/training/governed-v1/guitar-techs-position-validation.jsonl \
  --output \
    apps/api/data/training/reports/governed-v1-formal-training-v3-cross-source-isolation.json
```

The formal-v3 composition, source audit and cross-source isolation reports
have SHA-256 values `6d3b2731e1699df887eabf947b309e665cd196ba93955dfb395a4a76320e4cb0`,
`ed171d832719ddfac766aabe3e45161e0961f0d0eb819812a052dcdebebad770`
and `59dbc6a2d5f60ff88dc52d4980389f2be78e13128fe54067e5cc84ab103e2d17`.
The isolation audit reports zero audio-hash, group, performer and track
overlap against both locked validation manifests.

### Deterministic symbolic synthesis

The synthetic generator accepts structured JSON and MIDI. JSON records use
beat-relative timing plus explicit physical string/fret positions. MIDI notes
receive a deterministic playable fingering. In both formats, `fret` is the
absolute physical fret and `capo` is independent metadata; the generator does
not add or subtract capo during conversion.

```bash
PYTHONPATH=services/worker .venv/bin/python \
  -m stringtrace_ml.generate_synthetic \
  --symbolic-input data/original-exercise.json \
  --rights-basis original \
  --output apps/api/data/training/symbolic-original-v1 \
  --seed 20261106
```

Each output record includes the symbolic source hash, normalized content hash,
recipe hash, seed, generated-audio hash and explicit rights basis. Identical
symbolic content receives the same group identity, so copies or render
variants cannot cross train/validation/test splits. Generated records remain
non-benchmark candidates. MusicXML and GuitarPro import and multi-renderer
augmentation remain future work.

For transfer experiments, training and validation manifests and candidate
caches can be selected independently:

```bash
.venv/bin/stringtrace-train-onset-position \
  --manifest apps/api/data/training/technique-position-train-v1.jsonl \
  --validation-manifest apps/api/data/training/guitarset/manifest.jsonl \
  --validation-candidate-cache apps/api/data/training/guitarset/.basic-pitch-cache \
  --initialize-from apps/api/data/training/checkpoints/guitarset-onset-position-confidence-v5.pt \
  --output apps/api/data/training/checkpoints/technique-transfer.pt
```

Only the GuitarSet validation split may select a transfer checkpoint. The
GuitarSet test split remains locked unless the validation result materially
clears the existing candidate.

### Source-verified project excerpts

Source-score measures may be exported directly only when every note in the
selected excerpt has a `positionSource` starting with `source-score`:

```bash
.venv/bin/stringtrace-prepare-reference \
  --project apps/api/data/state/projects/<project-id>.json \
  --audio apps/api/data/jobs/<job-id>/source.m4a \
  --output apps/api/data/training/reference \
  --measure 1 \
  --capo 1
```

Model-generated project notes are candidates, not labels. They cannot be
exported directly. Rank difficult, non-overlapping excerpts before creating
review packages:

```bash
.venv/bin/stringtrace-reference-queue \
  --project apps/api/data/state/projects/<project-id>.json \
  --coverage apps/api/data/training/reports/reference-coverage.json \
  --output apps/api/data/training/reports/reference-review-queue.json \
  --excerpt-measures 2 \
  --limit 12
```

Pass a model-prediction document with at least two model event lists to add
event-level presence, timing, string/fret and confidence disagreement:

```bash
PYTHONPATH=services/worker .venv/bin/python \
  -m stringtrace_ml.reference_queue \
  --project apps/api/data/state/projects/<project-id>.json \
  --model-predictions apps/api/data/training/reports/model-predictions.json \
  --output apps/api/data/training/reports/model-disagreement-queue.json
```

Unanimous high-confidence events are marked `auto-candidate`; conflicts,
missing events, timing disagreement and low confidence are `review-only`.
Neither disposition is gold. Gold export still requires an approved human
review.

The queue prioritizes same-string intervals within 120 ms, frets 12 and above,
strings missing from every supplied real-reference condition, and continuous
position uncertainty. The default weights are `3`, `2`, `2`, and `1`
respectively. It excludes excerpts containing source-score notes and greedily
selects non-overlapping windows. The score only schedules review work; it is
not a label, evaluation metric or training weight.

Create a review package for one queued contiguous excerpt:

```bash
.venv/bin/stringtrace-reference-review init \
  --project apps/api/data/state/projects/<project-id>.json \
  --audio apps/api/data/jobs/<job-id>/source.m4a \
  --review apps/api/data/training/reviews/<review-id>.json \
  --measure 10 \
  --measure 11
```

The command writes a JSON candidate list and an adjacent WAV excerpt. Listen to
the complete excerpt, edit the event list to add missed notes and remove false
positives, and verify onset/offset, string and absolute physical fret. Candidate
techniques are reset to `unknown`; they remain unknown unless technique review
is explicitly approved.

Approve only after the entire excerpt has been checked:

```bash
.venv/bin/stringtrace-reference-review approve \
  --review apps/api/data/training/reviews/<review-id>.json \
  --reviewer-alias reviewer-1 \
  --timing-reviewed \
  --string-fret-reviewed \
  --completeness-reviewed

.venv/bin/stringtrace-prepare-reference \
  --project apps/api/data/state/projects/<project-id>.json \
  --audio apps/api/data/jobs/<job-id>/source.m4a \
  --review apps/api/data/training/reviews/<review-id>.json \
  --output apps/api/data/training/reference
```

Use a non-identifying reviewer alias. Approval binds the event content, project
snapshot, source audio and review WAV with SHA-256. Export fails if any bound
input changes. The exported record always uses `split=test` and the project ID
as `group_id`; source URLs and local paths are not copied into its provenance.
Reviewed and source-score excerpts are never used to fit or calibrate the
model.

When production transcribes a synchronized derivative such as the Demucs
guitar stem, keep `--audio` bound to the reviewed source and render the
secondary condition explicitly:

```bash
.venv/bin/stringtrace-prepare-reference \
  --project apps/api/data/state/projects/<project-id>.json \
  --audio apps/api/data/jobs/<job-id>/source.m4a \
  --review apps/api/data/training/reviews/<review-id>.json \
  --render-audio apps/api/data/jobs/<job-id>/media/guitar.m4a \
  --render-offset 0.04644 \
  --audio-condition guitar-stem \
  --output apps/api/data/training/reference-guitar-stem-approved
```

The offset must be measured independently, not tuned against evaluation
scores. Provenance records the derivative hash, condition and compensation;
the derivative is marked as transferred from an approved review rather than
as directly human-reviewed audio.

Report coverage separately for each real audio condition:

```bash
.venv/bin/stringtrace-reference-coverage \
  --manifest source-mix=apps/api/data/training/reference/manifest.jsonl \
  --manifest guitar-stem-approved=apps/api/data/training/reference-guitar-stem-approved/manifest.jsonl \
  --output apps/api/data/training/reports/reference-coverage.json
```

The report includes events by string and technique, missing strings, fret
buckets, frets 12 and above, same-string intervals within 120 ms, capo values,
tempo range, source type and annotation provenance. It rejects any real
reference manifest containing a non-test split.

### Synthetic smoke data

Synthetic plucks only verify that feature extraction, labels, training,
checkpoint loading and decoding work together. Synthetic scores are excluded
from accuracy claims.

```bash
.venv/bin/stringtrace-generate-synthetic \
  --output apps/api/data/training/synthetic-smoke
```

## Training and evaluation

```bash
.venv/bin/stringtrace-train \
  --manifest apps/api/data/training/guitarset/manifest.jsonl \
  --output apps/api/data/training/checkpoints/string-fret.pt \
  --epochs 50

.venv/bin/stringtrace-train \
  --manifest apps/api/data/training/guitarset/manifest.jsonl \
  --output apps/api/data/training/checkpoints/string-fret.pt \
  --resume apps/api/data/training/checkpoints/string-fret.pt \
  --epochs 50 \
  --attack-fret-weight 2 \
  --attack-fret-frames 6

.venv/bin/stringtrace-train \
  --manifest apps/api/data/training/guitarset/manifest.jsonl \
  --output apps/api/data/training/checkpoints/string-fret-hard-sampled.pt \
  --resume apps/api/data/training/checkpoints/string-fret.pt \
  --epochs 52 \
  --hard-sample-fast-bonus 0.5 \
  --hard-sample-high-fret-bonus 0.5
```

Train the onset-window candidate model against cached Basic Pitch detections:

```bash
.venv/bin/stringtrace-train-onset-position \
  --manifest apps/api/data/training/guitarset/manifest.jsonl \
  --initialize-from apps/api/data/training/checkpoints/guitarset-onset-position-candidate-v4.pt \
  --output apps/api/data/training/checkpoints/guitarset-onset-position-confidence-v5.pt \
  --epochs 6 \
  --silence-weight 0.5 \
  --candidate-cache apps/api/data/training/guitarset/.basic-pitch-cache \
  --candidate-confidence \
  --candidate-onset-threshold 0.35 \
  --candidate-frame-threshold 0.25 \
  --candidate-minimum-note-length 70

.venv/bin/stringtrace-evaluate-onset-position \
  --manifest apps/api/data/training/guitarset/manifest.jsonl \
  --checkpoint apps/api/data/training/checkpoints/guitarset-onset-position-confidence-v5.pt \
  --split validation \
  --mode direct \
  --minimum-direct-probability 0.50 \
  --basic-pitch-cache apps/api/data/training/guitarset/.basic-pitch-cache \
  --pitch-onset-threshold 0.35 \
  --pitch-frame-threshold 0.25 \
  --pitch-minimum-note-length 70 \
  --output apps/api/data/training/reports/guitarset-onset-position-confidence-v5-validation.json
```

Evaluate legacy frame models and the real-reference gate separately:

```bash
.venv/bin/stringtrace-evaluate \
  --manifest apps/api/data/training/reference/manifest.jsonl \
  --checkpoint apps/api/data/training/checkpoints/string-fret.pt \
  --split test \
  --output apps/api/data/training/reports/reference.json

.venv/bin/stringtrace-calibrate-decoder \
  --manifest apps/api/data/training/guitarset/manifest.jsonl \
  --checkpoint apps/api/data/training/checkpoints/string-fret.pt \
  --split validation \
  --activity-contexts 0.023,0.035,0.046,0.058,0.070 \
  --activity-delays 0,0.012,0.023,0.035,0.046 \
  --minimum-event-confidences 0.38,0.40,0.42,0.44 \
  --output apps/api/data/training/reports/decoder-calibration.json

.venv/bin/stringtrace-evaluate-worker \
  --manifest apps/api/data/training/reference/manifest.jsonl \
  --analysis apps/api/data/jobs/<job-id>/analysis.json \
  --output apps/api/data/training/reports/basic-pitch-reference.json

.venv/bin/stringtrace-model-gate \
  --report apps/api/data/training/reports/reference.json \
  --baseline apps/api/data/training/reports/basic-pitch-reference.json
```

Training creates a persistent `.feature-cache` next to the manifest by default.
Each source recording is transformed once, then split into cached CQT windows.
The cache key includes the audio file metadata, feature configuration and window
layout, so stale entries are not reused after those inputs change. Use
`--no-feature-cache` only for diagnostics.

Metrics are intentionally separated:

- Onset F1: attack timing only.
- Pitch F1: sounding pitch, regardless of string.
- Tablature F1: onset, string and fret must all match.
- Repeated-tablature recall: repeated attacks on the same string/fret.
- Beat-relative onset: timing recall and error normalized by the local annotated
  beat duration.
- Decoder errors: exact TAB, same-pitch wrong-string, same-string wrong-fret,
  wrong-string-and-pitch, spurious-onset and missed-onset counts.

Pitch and tablature matching compare the absolute physical frets stored by the
model, Worker and project. The annotated capo is display metadata and is not
added again during evaluation.

Decoder calibration extracts features and runs the checkpoint once per track,
then evaluates the complete parameter grid against the validation split. Do
not calibrate on the test split or source-verified project excerpts.

Hard sampling raises the probability of windows containing same-string attacks
within 140 ms or frets 12 and above. It preserves the number of samples per
epoch and stores the sampling configuration in checkpoint metadata. It is an
experimental training option, not a production decoder rule.

Pitch-shift augmentation moves cached CQT bins and absolute fret labels
together by one to three semitones. It runs in memory and does not duplicate
the feature cache:

```bash
.venv/bin/stringtrace-train \
  --manifest apps/api/data/training/guitarset/manifest.jsonl \
  --output apps/api/data/training/checkpoints/string-fret-shifted.pt \
  --resume apps/api/data/training/checkpoints/string-fret.pt \
  --epochs 52 \
  --pitch-shift-probability 0.5 \
  --pitch-shift-min 1 \
  --pitch-shift-max 3
```

## Production gate v2 (authoritative)

A checkpoint must not become the default backend until all conditions hold:

1. A new sealed real-recording layer contains at least 100 independent works
   that have never participated in model design and have aligned onset/pitch
   references. GuitarSet player 05 remains a legacy benchmark only.
2. A score layer contains at least 100 reviewed playable-position lattices.
   These set-valued references do not claim the performer's actual fingering.
3. A physical-gold layer contains 20 to 30 independent recordings with
   observed or creator-confirmed exact string/fret references.
4. Tablature F1 on physical gold is at least 0.75 and at least 0.15 above the
   Basic Pitch baseline.
5. Repeated same-string/same-fret onset recall on physical gold is at least 0.85.
6. The real-recording layer separately passes onset, pitch, repeated-note and
   domain-robustness gates.
7. No split leakage or invalid onset, pitch, lattice or string/fret events are
   reported.
8. Error review includes audio/TAB playback, not only loss curves.
9. All conditions are conjunctive; passing a candidate-unlock or validation
   threshold does not waive any production requirement.

Prior-data exclusion and strict single-layer sealing are implemented in
`services/sealed_gate/seal.py`; internet metadata discovery and rights tiers
are implemented in `services/sealed_gate/catalog.py`. The current exclusion
commitment covers 40 historical manifests, 1,876 track identities and 1,733
audio hashes. The expanded internet snapshot contains 1,983 metadata records;
private selection has locked 100 Layer A audio records, 100 Layer B scores and
20 Layer C review candidates, while admitted recordings remain zero. Asset
acquisition and machine-generated position lattices do not waive item-level
rights or reference review. The aggregate-only layer-aware evaluator and
review workflow are implemented; human reference review and item admission
remain incomplete. Existing datasets must not be repartitioned or renamed to
satisfy any layer. The contract and implementation boundary are recorded in
`sealed-evaluation-v1.md`.

A failed gate does not stop research training or explicit local evaluation. It
only blocks changing the default Worker backend, so an experimental checkpoint
cannot silently replace the more reliable baseline for new projects.

For a community-produced checkpoint, the metric gate above is necessary but not
sufficient. The platform must also reproduce the run in a clean environment,
verify complete data and model lineage, pass the sealed evaluation and
robustness suites, then complete shadow and canary operation. In the current
single-maintainer phase, the owner may approve after every automated gate
passes and must record `approval_mode=single-maintainer`. Once another
maintainer is available, the submitter cannot independently approve promotion.

The API applies an approved promotion to real inference jobs through
deterministic job hashing. Shadow execution writes to an isolated non-public
directory and never replaces the response returned to the user. Canary and
champion execution fail over to the current or previous champion artifact, then
to the built-in baseline when no stable artifact is available. Observations are
deduplicated by promotion, job and mode. Error budgets are evaluated only after
the configured minimum number of mode-specific observations; exceeding the
budget rejects a canary or restores the previous champion automatically.

Enable an approved checkpoint explicitly:

```bash
export STRINGTRACE_TAB_MODEL=/absolute/path/to/string-fret.pt
export STRINGTRACE_MODEL_DEVICE=cpu
```

The worker reports `transcription_model.kind = "trained"` when the checkpoint
backend is active. Without a checkpoint, it reports the current Basic Pitch
baseline and preserves the review warning.

## Current measured status

The local GuitarSet import contains 360 microphone recordings and 62,476
string-level note events. All 360 JAMS files and all 360 WAV files match the
official mirdata 1.1.0 per-file MD5 index. The performer split contains 240
training, 60 validation and 60 test tracks.

The validation and legacy benchmark performers remain isolated. Decoder
thresholds are selected on player 04 only. Player 05 was first read after the
v5 candidate and thresholds were frozen, but later gated evaluations and error
analysis mean it now serves only as a comparable legacy benchmark. It must not
be described or used as the final unbiased production test. Final promotion
requires the new, never-inspected, at-least-100-song `sealed_evaluation` set.

| Candidate | Validation TAB F1 | Test TAB F1 | Test repeated recall | Result |
| --- | ---: | ---: | ---: | --- |
| E17 distance-balanced | 0.5148 | 0.5049 | 0.5343 | Rejected |
| E18 pitch consistency | 0.5284 | 0.5076 | 0.5459 | Rejected |
| E18 pitch shift | 0.5156 | 0.5024 | 0.5488 | Rejected |
| E19 Basic Pitch hybrid | 0.5790 | 0.5922 | 0.5958 | Superseded |
| Onset-window v2 | 0.6499 | 0.6877 | 0.6589 | Superseded |
| Candidate-distribution v4 | 0.6907 | Not read | Not read | Superseded |
| Confidence-input v5 | **0.7042** | **0.7367** | **0.7187** | Gate failed |
| Group-activity v6 | 0.7033 | Not read | Not read | Rejected |
| Technique transfer v8 | 0.7048 | Not read | Not read | Rejected |
| Mixed-domain auxiliary v11 | 0.7040 | Not read | Not read | Rejected |
| Candidate calibrator | 0.7092 | Not read | Not read | Rejected |

The v5 legacy player-05 result uses Basic Pitch `onset=0.35`, `frame=0.25`,
`minimum_note_length=70 ms`, direct assignment, and a fixed direct probability
of `0.50`. Its complete test metrics are:

- Onset F1: `0.8533`.
- Pitch F1: `0.8171`.
- Tablature F1: `0.7367`.
- Repeated-tablature recall: `0.7187`.
- Exact TAB matches: `6,268`.
- Same-pitch wrong-string errors: `684`.
- Spurious onsets: `1,040`.
- Missed onsets: `1,454`.

This is a material improvement over E19 (`+0.1445` test TAB F1 and `+0.1229`
repeated-note recall), but it fails all three numeric promotion requirements:
TAB F1 is below `0.75`, improvement over E19 is below `0.15`, and repeated
recall is below `0.85`. Basic Pitch therefore remains the default backend.

The low-threshold candidate frontend is not the immediate ceiling. With oracle
string/fret labels, its validation TAB F1 is `0.9751` and repeated-note recall
is `0.9563`. The remaining gap is in onset rejection, missing-note recovery and
same-pitch string selection. Candidate-distribution training, confidence input,
joint output confidence, a group-activity head, constrained supplementation and
repeat-aware thresholds were all evaluated. Only candidate-distribution
training and confidence input improved the held-out result.

Licensed technique-position transfer was also evaluated without re-reading the
legacy player-05 benchmark. Full two-stage transfer reached validation TAB F1 `0.7048` and
repeated recall `0.6964`; mixed-domain auxiliary training reached `0.7040` and
`0.6959`. A train-only candidate calibrator improved validation onset/pitch F1
to `0.8283`/`0.7807`, but TAB F1 stopped at `0.7092`; supplementation raised
repeated recall only to `0.7250`. These branches are rejected and their
checkpoints are not retained. The compact evidence record is
`technique-position-transfer-experiments-v1.json`.

The source-mix reference now contains eight approved human-reviewed excerpts
with 246 evaluation-eligible events across all six strings. Two confirmed
events are at fret 12 or above. One 0.3546-second
inaudible passage is explicitly excluded from evaluation. The earlier
1.997-second, 18-event source-score record remains quarantined because its
independent acoustic alignment audit failed; the guitar-stem condition still
contains only its matching quarantined record. Quarantined events are retained
for diagnostics and excluded from accuracy and promotion claims.

The coverage-driven review queue contains 12 non-overlapping two-measure
excerpts and 483 candidate events. `real-reference-01` through
`real-reference-08` are approved and exported, so the 200-event data-volume
gate now passes. The current set still represents one project and one source
recording; independent-source, performer, guitar and capo diversity remain
open requirements. Two independent-song candidates are retained under the
deferred review archive and are not shown in the active review queue.

Evaluation on all eight approved excerpts confirms that the production gate
must remain closed. On the production-consistent, offset-compensated guitar
stem, the onset-position candidate reaches onset F1 `0.2314`, TAB F1 `0.1488`
and repeated-attack recall `0.0891`. The existing Worker baseline reaches onset
F1 `0.1698`, TAB F1 `0.0589` and repeated-attack recall `0.0891`; the
candidate's TAB improvement is `0.0898`, below the required `0.15`.
Validation-selected direct threshold `0.40` changes real TAB F1 only to
`0.1489`, while low-threshold supplemental candidates reduce it to `0.1471`;
neither experiment is promoted. These same-source results do not satisfy the
accuracy or independent-source diversity gates.

Repeat-aware group sampling was then evaluated using only GuitarSet training
and validation splits. It raised validation repeated-attack recall from
`0.7040` to `0.7047`, but reduced end-to-end TAB F1 from `0.7042` to `0.7035`.
The `guitarset-onset-position-repeat-v7.pt` checkpoint is retained as rejected
research evidence; the legacy player-05 benchmark was not accessed and v5 remains the
candidate.

Frame-model onset fusion was also evaluated without reading the legacy
player-05 benchmark.
The experimental evaluator takes onset groups proposed by
`guitarset-position-aware-v3-e19-pitch-conditioned.pt`, removes every group
already covered by Basic Pitch within 50 ms, and sends only the remaining
groups through the v5 onset-window model for string/fret reassignment. The
high-precision validation configuration retained 339 of 16,096 frame-model
candidate events and accepted 21 final events. Validation TAB F1 changed only
from `0.704161` to `0.704814`, while repeated-attack recall changed from
`0.703999` to `0.705693`. This is not a material gain, so the fusion is
rejected, the legacy player-05 benchmark was not accessed, and the production candidate
remains unchanged. The complete evidence is
`guitarset-onset-position-fusion-v1-validation.json`.

Candidate-corruption training now applies pitch dropout consistently to cached
Basic Pitch candidates. Earlier, `--pitch-drop-probability` affected only
reference-derived candidates and was silently bypassed in the production-like
cached-candidate training path. Positive groups retain one reference pitch when
all candidates are dropped, while negative candidate groups may remain empty.

Two validation-only robustness trials were trained from v5. The stronger v8
trial used 12 ms onset jitter, 10% candidate-pitch dropout and 10% false-pitch
injection. At the balanced direct threshold `0.50`, validation TAB F1 improved
from `0.704161` to `0.707190` and repeated-attack recall improved from
`0.703999` to `0.716706`. A threshold sweep from `0.45` through `0.70` did not
produce a materially larger joint improvement. Repeated-attack recall improved
in all five GuitarSet validation styles, but TAB F1 gains were uneven and
effectively zero for the singer-songwriter subset. A milder v9 trial was worse.
Both trials are rejected, the legacy player-05 benchmark was not accessed, and v5 remains the
production candidate. The retained research checkpoint is
`guitarset-onset-position-robust-v8.pt`; compact evidence is recorded in
`guitarset-onset-position-robustness-v1.json`.

A production-path domain benchmark now covers 60 stratified GuitarSet training
tracks and all 60 validation tracks after `htdemucs_6s` guitar separation.
The derivative spans five styles, accompaniment and solo roles, and all five
non-test performers. Every stem retains the original note labels plus source
and derived-audio hashes. The validation candidate frontend preserved 94.63%
of source pitch/onset candidates and 98.09% of source onsets. With v5, TAB F1
changed only from `0.704161` on clean audio to `0.703077` on the corresponding
stems, so separation of isolated guitar is not the main real-domain failure.

A v10 model jointly fine-tuned on source/stem views was calibrated from direct
probability `0.30` through `0.50`. No threshold beat v5 on either domain; its
best clean and stem TAB F1 values were `0.702149` and `0.700403`. v10 is
rejected without accessing the legacy player-05 benchmark. The reusable builder is
`stringtrace_ml.prepare_guitarset_stems`, and the audit is
`guitarset-demucs-domain-v1.json`. This result motivated a separate
polyphonic-mixture residual benchmark instead of more processing of already
isolated guitar recordings.

The mixture residual builder now creates a deterministic accompaniment with
drums, bass and keyboard, mixes it with stratified GuitarSet recordings at
`-3`, `0` or `+3` dB SNR, runs the production `htdemucs_6s` guitar separator
and retains only the resulting guitar stem. The current derivative contains
40 training and 20 validation stems (261,570,832 audio bytes), with source,
mixture and stem hashes recorded per track. Its combined source/stem manifest
contains 80 training and 40 validation views. This is an auditable separator
residual surrogate, not a substitute for licensed real multitrack recordings.

The unchanged v5 model reaches TAB F1 `0.676500` on the 20-track mixture-stem
validation split, compared with `0.704161` on clean audio and `0.703077` on
isolated-guitar Demucs stems. A v11 model fine-tuned on the combined
source/mixture-stem views reached only `0.675412` at the production threshold
`0.50`. Validation-only calibration selected `0.45`, where mixture TAB F1
rose by just `0.001444` to `0.677944`, while clean and isolated-stem TAB F1
fell by `0.004181` and `0.003859`. Mixture repeated-attack recall was
unchanged. v11 is rejected, its checkpoint is not retained, and the locked
test was not accessed. The reusable builder is
`stringtrace_ml.prepare_mixture_stems`; the compact audit is
`guitarset-mixture-demucs-domain-v1.json`.

The v2 residual domain expands this procedure to every non-test GuitarSet
recording: 240 training stems and 60 validation stems, or 480/120
source-plus-stem views. It uses a new deterministic seed and five SNR tiers
from `-6` through `+6` dB. The 300 derived stems occupy 1,612,373,320 bytes;
every stem and metadata record passed source, mixture, output hash, duration
and realized-SNR checks. No player-05 test recording is present in either
training manifest.

The conservatively fine-tuned v12 checkpoint improves v2 mixture-stem
validation TAB F1 from `0.664238` to `0.678890` and repeated-attack recall from
`0.657574` to `0.671806`. All five SNR strata improve. Clean validation also
changes from `0.704161` to `0.704753`, while isolated-stem validation changes
from `0.703077` to `0.705337`, so the no-regression gate permits one locked
evaluation. On the GuitarSet player-05 test split, TAB F1 changes from
`0.736718` to `0.739437`. On the eight approved real guitar-stem excerpts, TAB
F1 changes from `0.148760` to `0.158470` and repeated-attack recall from
`0.089109` to `0.099010`.

These gains are consistent but still below production thresholds. Real-stem
TAB improvement over the Worker baseline is `0.099544`, below the required
`0.15`, and the real reference still contains only one source recording. v12
is retained as a research checkpoint, v5 remains the stable trained candidate,
Basic Pitch remains the default Worker backend, and no threshold was tuned
after the additional legacy benchmark evaluation. The complete audit is
`guitarset-mixture-demucs-domain-v2.json`.

A legacy cross-source residual experiment added 48 AG-PT-set and 12
Guitar-TECHS training recordings, covering 10 source groups and 2.04 hours of
audio. Those runs predate the independently verified source ledger and do not
contain a machine-verifiable governed manifest identity, so their checkpoints
remain research-only even though AG-PT-set is now verified as CC BY 4.0. Their
deterministic mixture stems
use the same five `-6` through `+6` dB SNR tiers and `htdemucs_6s` production
separator. The derivative contains 60 stems (1,292,623,308 bytes) and 120
source/stem training views. `stringtrace-compose-training-manifest` combines
these with the frozen v2 domain while rejecting test records, duplicate track
IDs and group-level split leakage.

Naive joint fine-tuning in v13 reduced clean, isolated-stem and mixture-stem
TAB F1 by `0.000862`, `0.002123` and `0.002980` relative to v12. Diagnostics
showed that sparsely annotated Guitar-TECHS mixture stems contained 5.52
unmatched candidate groups per positive group, compared with 0.55 for complete
GuitarSet mixture annotations. The training CLI therefore supports repeated
`--positive-only-dataset` options, which remove unmatched candidates only from
explicitly named sparse auxiliary datasets and retain all GuitarSet negatives.
This removed 12,027 auxiliary negative groups in v14, but the three TAB F1
deltas remained `-0.000779`, `-0.000171` and `-0.002562`.

A zero-initialized 32-dimensional residual adapter was then added above the
frozen v12 classifier. Its initial output is exactly identical to v12 and only
17,468 adapter parameters are trainable. The v15 adapter still reduced clean,
isolated-stem and mixture-stem TAB F1 by `0.002438`, `0.003740` and `0.004302`.
This rules out shared-output adapter capacity as a sufficient fix for the
auxiliary position-distribution conflict.

The v16 auxiliary head was trained exclusively on the 5,569 matched
cross-source groups while the v12 base remained frozen. Validation-only
adapter-scale calibration found `0.05` to be the least disruptive setting.
It improved repeated-attack recall by `0.002203`, `0.001864` and `0.003219`
across clean, isolated-stem and mixture-stem validation, but TAB F1 still
changed by `-0.000084`, `-0.000628` and `-0.000006`. Larger scales traded
progressively more TAB F1 for repeated recall.

All four cross-source checkpoints are rejected without re-reading the legacy
player-05 benchmark.
The historical data domain, safe manifest composer, sparse-label sampling and
scaled adapter capability are retained for a future dedicated onset or
repeated-attack objective. v12 remains the strongest research checkpoint. Full
evidence is in
`cross-source-mixture-domain-v3.json`.

A dedicated v17 candidate-activity head now reuses the frozen v12 encoder and
predicts only whether a Basic Pitch candidate group is active and whether it
represents a repeated attack. It cannot change string/fret logits. Training
uses complete GuitarSet positives and negatives plus positive-only AG-PT-set
and Guitar-TECHS groups. The selected head reaches candidate-level activity F1
`0.9046` and repeat F1 `0.6904`.

Validation selected activity probability `0.20`, repeat probability `0.50`
and repeat-only direct threshold `0.45`. Clean, isolated-stem and mixture-stem
TAB F1 changed by `+0.000157`, `+0.000361` and `+0.000085`; repeated-attack
recall changed by `+0.007286`, `+0.007963` and `+0.010335`. This passed the
validation gate and allowed one additional legacy benchmark evaluation.
GuitarSet player-05 TAB
F1 then changed by `-0.000655`, although repeated recall improved by
`+0.008352`. The approved real guitar-stem TAB F1 improved by `+0.001958` and
repeated recall by `+0.009901`.

v17 is retained as a small research-only head bound to the v12 checkpoint, but
is not enabled in production because the locked GuitarSet TAB no-regression
gate and all absolute real-domain thresholds remain unmet. No thresholds were
changed after locked evaluation. Full evidence is in
`candidate-activity-domain-v1.json`.

The v18 activity head adds six deterministic temporal features: previous-group
gap, same-pitch gap, same-pitch repeat-window membership, previous-group pitch
overlap, group size and mean candidate confidence. Candidate-level repeat F1
improves from v17's `0.6904` to `0.8340`. Validation selected activity
probability `0.20`, repeat probability `0.44` and repeat-only direct threshold
`0.45`.

With v18, clean, isolated-stem and mixture-stem TAB F1 changes by `+0.000755`,
`+0.000073` and `+0.000124`; repeated-attack recall changes by `+0.007794`,
`+0.007794` and `+0.010166`. On the locked GuitarSet test, repeated recall
improves by `+0.009011` while TAB F1 changes by only `-0.000010`. On the
approved real guitar-stem test, TAB F1 improves by `+0.006863` and repeated
recall by `+0.009901`.

v18 supersedes v17 as the preferred research activity head but remains
disabled in production. The microscopic player-05 TAB regression still
fails the strict no-regression rule, and absolute real-domain thresholds
remain far below release requirements. No post-lock threshold tuning was
performed. Full evidence is in `candidate-activity-domain-v2.json`.

An evaluation-only cross-source position set now provides a second gate before
any further external test access. It contains 84 validation recordings and
4,780 events from seven groups: 72 AG-PT-set recordings and 12 Guitar-TECHS
recordings, all under CC BY 4.0. The corresponding 84 deterministic
mixture-plus-Demucs stems retain source, mixture, stem and manifest hashes.
The conversion rejects training splits, and both the manifest provenance and
audit mark the records as prohibited for training.

On source audio, v18 changes TAB F1 from `0.353118` to `0.353823` and repeated
recall from `0.333780` to `0.335121`. On the residual stems, however, TAB F1
changes from `0.217172` to `0.216851`, while repeated recall rises only to
`0.150134`. The stem onset F1 is `0.531731`; Guitar-TECHS is the weakest
source, with onset F1 `0.212620` and zero repeated-event recall. This confirms
that missing frontend candidates, rather than only string/fret assignment,
are the dominant residual-domain bottleneck.

Two candidate-recovery routes were evaluated without opening the external
test split. Basic Pitch supplementation at onset/frame thresholds
`0.25`/`0.20` reduced TAB F1 to `0.216238`; allowing repeat-classified
supplemental events through a `0.45` direct threshold raised repeated recall
to `0.156836` but reduced TAB F1 further to `0.210661`. A frozen-backbone
frame-onset calibration mode was then added. Both learning-rate trials failed
to exceed the initialization frame-onset F1 of `0.270484`. Its best
validation-selected fusion configuration improved all three GuitarSet
validation domains, but independent-stem TAB F1 remained `0.216916`
(`-0.000256` versus v12) and repeated recall remained `0.150134`
(`+0.001340`).

One final shared-encoder trial used only residual stems, a `1e-5` learning
rate, and non-overlapping four-second windows. It improved GuitarSet residual
frame-onset F1 from `0.258400` to `0.260291` and passed the clean,
isolated-stem and mixture-stem end-to-end validation checks. The gain did not
transfer across groups: independent-stem TAB F1 was `0.216799`
(`-0.000373` versus v12), and repeated recall again stayed at `0.150134`.
The checkpoint is rejected.

Manual residual-onset annotation is complete and isolated from all locked
evaluation data. The `residual-onset` queue contains eight approved 12-second
Guitar-TECHS P1 excerpts, 96 seconds total, spanning bend, harmonic, palm mute,
pick, pinch harmonic and vibrato recordings. Review used sample-aligned,
RMS-normalized clean audio; training uses only the unaltered residual stems.
All timing, completeness, string/fret and technique checks pass.

Human review reduced 442 recall-oriented prefilled events to 37 verified
events across six groups. The export contains eight training tracks, no test
records and no evaluation data. Eleven of the 37 reference events have no
Basic Pitch candidate at the fixed `0.35`/`0.25` thresholds, while only one of
191 candidate groups is a repeated event. This confirms that the manual set is
useful onset evidence but still sparse for candidate recovery.

`stringtrace-residual-onset-review export` refuses partial queues and writes a
manifest that references only residual-stem `training_audio`, after verifying
all manifest, review-audio, training-audio and approval hashes:

```bash
PYTHONPATH=services/worker .venv/bin/python \
  -m stringtrace_ml.residual_onset_review export \
  --review-directory apps/api/data/training/reviews/residual-onset \
  --source-manifest \
    apps/api/data/training/technique-mixture-demucs-v1/manifest-combined.jsonl \
  --output-manifest \
    apps/api/data/training/residual-onset-manual-v1/manifest.jsonl \
  --output-report \
    apps/api/data/training/reports/residual-onset-manual-v1.json
```

A v22 candidate-activity update initialized from v18 used one epoch, a `1e-5`
learning rate and manual dataset weight `8`. Validation activity F1 changed
from `0.905362` to `0.904977`, and repeat F1 changed from `0.834011` to
`0.827396`, so the trial was rejected before independent evaluation.

A v23 frame-onset update initialized from the v19 frame model trained only the
onset head for three epochs at `3e-5`, with manual window weight `16`.
Validation frame-onset F1 improved from `0.258400` to `0.265712`. With the
fixed fusion decoder, clean, isolated-stem and mixture-stem TAB F1 changed by
`+0.001640`, `+0.001154` and `+0.000891`; repeated recall changed by
`+0.009997`, `+0.010166` and `+0.012199`.

The gain did not pass the independent gate. Source TAB F1 changed by
`+0.000624`, but residual-stem TAB F1 changed by `-0.000198`. Repeated recall
improved by only `+0.001340` in both independent conditions, below the required
`+0.01`. On the manual training excerpts, fusion accepted only one additional
frame event and reduced TAB F1 from v12's `0.116505` to `0.108108`.

v22 and v23 are rejected, their checkpoints and experiment caches are removed,
and their manifests and evaluation reports are retained for reproducibility.
The AG-PT-set test split remains untouched. v12 plus v18 remain research
baselines; v5 remains the stable trained candidate while Basic Pitch remains
the default Worker backend. Another attempt requires broader residual-domain
supervision across performers and recordings, especially missing-candidate and
repeated-attack examples. Full evidence is in
`residual-onset-manual-v1.json` and
`independent-position-validation-v1.json`.

Low-threshold Basic Pitch candidates were then evaluated as a supplemental
channel without using the pending residual-onset review queue. The v24
supplemental activity head uses the existing six temporal features and the
`0.25` onset, `0.20` frame and `70 ms` minimum-length frontend. Pilot
calibration fixed supplemental activity probability `0.85` and direct
probability `0.70`; the primary v18 channel remains unchanged.

Against v18 alone, v24 changes GuitarSet mixture validation TAB F1 by
`+0.000872` and repeated TAB recall by `+0.008302`. Independent source TAB F1
changes by `+0.001339`; independent residual-stem TAB F1 changes by
`+0.000482`. These gains are valid research improvements but remain far below
the production thresholds. Only 29 of 60 representative mixture-validation
tracks reach per-track TAB F1 `0.75`, so the current stack does not yet satisfy
the product goal of accurate transcription for a majority of songs.

The v25 trial added candidate confidence extrema and dispersion, pitch span,
and duration statistics for 12 temporal features. Candidate-level validation
activity F1 improved from v24's `0.879169` to `0.883443`, but transcription did
not materially improve. Relative to v24, mixture TAB F1 changed by `+0.000031`,
independent source TAB F1 by `+0.000148`, and independent stem TAB F1 by
`0.000000`; mixture onset F1 changed by `-0.000079`. v25 is rejected and its
checkpoint is not retained. Full evidence is in
`low-candidate-temporal-v1.json`.

The v26 trial added a pitch-independent 49-pitch temporal onset head to the
existing frame model and trained only that head on GuitarSet mixture-Demucs
stems with CQT noise, frequency masking, contrast and spectral-tilt
augmentation. Its best validation frame pitch-onset F1 was `0.219130`. Pilot
calibration froze pitch onset probability `0.80`, position probability `0.70`,
minimum onset gap `46 ms` and frontend match tolerance `50 ms`.

The frozen 60-track mixture gate did not confirm the pilot gain. Relative to
v24, onset F1 changed by `-0.000074`, TAB F1 by `-0.000071`, and repeated TAB
recall by only `+0.005761`, below the `+0.01` promotion threshold. Tracks at or
above TAB F1 `0.75` increased from 29 to 30, which is still not a majority.
v26 is rejected before the clean, isolated-stem and independent gates; its
checkpoint is removed and the research bundle remains v24. Compact evidence
is in `pitch-onset-v26-validation.json`.

The v27 decoder trials targeted the remaining same-pitch wrong-string and
same-string wrong-fret errors without using pending review data. Candidate
pitch snapping produced no pilot improvement. A post-merge fretboard
continuity reranker kept onset, pitch and event counts unchanged and improved
mixture TAB F1 by `+0.002056`, independent-source TAB F1 by `+0.000921` and
independent-stem TAB F1 by `+0.001073`.

The gain was not cross-domain safe. Clean TAB F1 changed by `-0.000194`, and
independent-source repeated TAB F1 changed by `-0.000859`. Protecting repeated
groups removed the latter regression but changed isolated-stem TAB F1 by
`-0.000872`; protecting only repeated notes reduced it by `-0.001066`. v27 is
rejected, its experimental decoder is removed, and the bundle remains v24.
Compact evidence is in `position-decoder-v27-validation.json`.

The selected v12 position model, v18 primary activity head, v24 supplemental
head and frozen thresholds can be packed into one research-only artifact:

```bash
.venv/bin/stringtrace-build-onset-position-bundle \
  --position-checkpoint apps/api/data/training/checkpoints/guitarset-onset-position-mixture-v12.pt \
  --primary-activity-checkpoint apps/api/data/training/checkpoints/guitarset-candidate-activity-temporal-v18.pt \
  --supplemental-activity-checkpoint apps/api/data/training/checkpoints/guitarset-low-candidate-activity-v24.pt \
  --output apps/api/data/training/checkpoints/stringtrace-onset-position-research-v24.bundle.pt \
  --version v24-research
```

The Worker accepts this artifact only through the explicit research mode:

```bash
export STRINGTRACE_TAB_MODEL=apps/api/data/training/checkpoints/stringtrace-onset-position-research-v24.bundle.pt
export STRINGTRACE_TAB_MODEL_MODE=onset-position-research
```

The bundle is `12 MB`, has SHA-256
`219de243395c2a21cbe822e4258210fc18d45b087340477fa1b4470d69419622`,
and records the hashes of all three source checkpoints. A real-audio smoke test
returned 146 events, matching the frozen v24 report for that track. It reports
`transcription_model.kind=research`; the default Worker remains Basic Pitch.

The next annotation batch is available at
`/review?queue=residual-onset-v2`. It contains 24 balanced AG-PT-set excerpts,
six from each of four performers, for 288 seconds of audio. Candidate-aware
selection prioritizes reference events that have no same-pitch Basic Pitch
candidate at the production `0.35`/`0.25`/`70 ms` configuration, followed by
repeated attacks and weak candidates. The selected windows contain 328
reference events, including 285 missing-candidate events and 160 repeated
events. Combined with the completed P1 batch, the manual training effort now
covers five performers.

The v2 review audio uses the same sample-aligned clean/residual pair as v1.
The clean listening copies are normalized to approximately `-20 dBFS`, with a
soft `-1 dBFS` peak limit and up to `60 dB` gain for exceptionally quiet AG-PT
recordings. The residual training copies remain unmodified. To limit reviewer
noise, only supplemental v12 candidates with confidence at least `0.5` are
prefilled, yielding 428 total review events rather than 811 unfiltered events.
The v2 queue does not block unrelated model or product development. It must be
fully approved and exported only before a training run claims to use
`residual-onset-v2`, or before such a run enters an independent promotion gate.
Research on existing licensed datasets, synthetic or weakly supervised data,
training infrastructure, desktop work and community tooling may continue in
parallel.

The production candidate remains trained on the official GuitarSet microphone
archive under CC BY 4.0. Guitar-TECHS remains an approved auxiliary source.
AG-PT-set is an approved auxiliary source after independent CC BY 4.0
verification, but legacy experiments that used it still lack current governed
manifest identity and cannot be promoted. IDMT-SMT-GUITAR is evaluation-only
due to its CC BY-NC-ND 4.0 license. The optional GuitarSet hex-debleeded
archive was
not downloaded because local capacity is insufficient for safe download and
extraction. Noise2Fret now publishes its training code under MIT, but its
repository tree and release list still contain no usable pretrained weights,
so it cannot enter the local gate without a new full training run. MuScriptor
code is MIT, but its published weights are gated and licensed CC BY-NC 4.0;
they are not eligible for the product backend. External paper metrics are not
treated as local benchmark results.

Before any production promotion, audit the serialized checkpoint:

```bash
PYTHONPATH=services/worker .venv/bin/python \
  -m stringtrace_ml.checkpoint_governance \
  --checkpoint apps/api/data/training/checkpoints/candidate.pt \
  --release-channel production
```

This gate rejects embedded local paths, missing manifest identities, stale
ledger hashes, unknown/quarantined sources and sources that do not permit model
release. The existing v24 research bundle contains no absolute local paths,
but predates training-source identities and therefore remains research-only.

## Candidate position head v1

Candidate position head v1 tested a pitch-conditioned six-string classifier
on top of the frozen v12 encoder. Only `107,422` new parameters were trained.
Internal candidate position F1 improved from `0.540901` after epoch 1 to
`0.643791` after epoch 3, but this did not translate to end-to-end TAB quality.

On the frozen 60-track GuitarSet mixture gate, TAB F1 fell from `0.679886` to
`0.583764`, repeated TAB recall fell from `0.690274` to `0.639444`, and
same-pitch wrong-string errors increased from `495` to `903`. A primary-only
ablation still produced only `0.590750` TAB F1 and `941` same-pitch
wrong-string errors, so supplemental merge behavior was not the root cause.

The branch is rejected without additional epochs. Its independent binary
string objective does not jointly represent candidate rejection and string
selection. Any successor must use a candidate-level `none + six strings`
categorical head and pass the same frozen gate before broader evaluation.
Detailed evidence is in `candidate-position-head-v1-result.md`.

## Candidate position head v2

Candidate position head v2 replaced the six binary string outputs with one
seven-state categorical distribution: `none` plus strings 1 through 6.
Unplayable string classes are masked before softmax. Primary and supplemental
frontends are activity-gated independently, merged by pitch and onset, and
assigned only once. Old binary-head checkpoints and v24 bundles remain
compatible.

The frozen v12 encoder was trained for three epochs on the governed GuitarSet
mixture manifest. Only `107,679` candidate-head parameters were trainable.
Best validation categorical accuracy was `0.763089`; candidate acceptance F1
was `0.776626`, rejection F1 was `0.817319`, and active-candidate string
accuracy was `0.681596`.

The corrected frozen gate used the same 60 mixture-Demucs validation tracks as
v24 and v1. Candidate identity merging suppressed `11,316` supplemental
duplicates before position assignment, fixing v1's late-merge inflation.
However, the categorical head over-rejected valid candidates and emitted only
`7,577` events versus v24's `10,171`.

TAB F1 was `0.608861`, repeated TAB recall was `0.533548`, onset F1 was
`0.763320`, and same-pitch wrong-string errors were `538`. All values failed
their preregistered v24-relative gates. V2 is rejected without cross-domain
evaluation or additional epochs; v24 remains unchanged. Detailed evidence is
in `candidate-position-head-v2-result.md`.

Post-rejection calibration scanned categorical none-logit offsets on a
separate set of 60 original GuitarSet microphone validation tracks. The
frozen 60-track mixture-Demucs gate was not used. Bias `-0.75` was the best
end-to-end v2 point: TAB F1 improved from `0.643744` at bias `0` to
`0.662745`, and repeated TAB recall improved from `0.582006` to `0.661810`.
It still trailed the same-domain v24 baseline by `0.041923` TAB F1 and
`0.060149` repeated TAB recall, while same-pitch wrong-string errors increased
from v24's `481` to `726`.

The scan confirms that over-rejection is real but is not the root fix. No
calibrated v2 bias is promoted. A successor must improve candidate-specific
string evidence and separate rejection from string selection more cleanly.
Detailed evidence is in
`candidate-position-head-v2-none-bias-calibration.md`.

## Candidate position heads v3 and v4

V3 added candidate-local harmonic CQT trajectories and factorized activity
from conditional string prediction. Governed validation candidate string
accuracy increased to `0.723305`, but source oracle string accuracy fell from
v2's `0.867460` to `0.853302`. Its best source TAB F1 was `0.669006` with
`962` same-pitch wrong-string errors. V3 was rejected before the frozen gate.
Detailed evidence is in `candidate-position-head-v3-result.md`.

V4 isolated string discrimination by initializing the full v2 categorical
head, freezing it and training only a zero-initialized spectral string
residual. It improved governed validation oracle string accuracy from
`0.860264` to `0.867327` and source oracle string accuracy from `0.867460` to
`0.876502`. The local harmonic features therefore contain measurable
string-position signal.

The gain still did not translate end to end. Across representative source
none-logit biases, the best TAB F1 was `0.655764` at bias `-0.5`, with `710`
same-pitch wrong-string errors, `0.811654` onset F1 and `0.649949` repeated
TAB recall. All four source promotion gates failed, so the frozen
mixture-Demucs gate remained unread and v24 remained unchanged.

The current categorical group assignment compares `none` and individual
string probabilities in one joint combination search. Redistributing active
probability among strings can therefore change acceptance even when total
activity probability is preserved. A successor must make activity acceptance
independent of the conditional string distribution, then select a string only
for accepted candidates. Detailed evidence is in
`candidate-position-head-v4-result.md`.

## Hierarchical candidate activity and string selection

Hierarchical decoder v1 first tested complete decision separation without
retraining. It accepted candidates from v4's total active probability, then
used the conditional string distribution only for string assignment. Across
nine preregistered source thresholds, the best point was threshold `0.50`:
TAB F1 `0.601503`, onset F1 `0.790740`, repeated TAB recall `0.593189` and
`1,055` same-pitch wrong-string errors. All source gates failed. Detailed
evidence is in `candidate-hierarchical-decoder-v1-result.md`.

Candidate activity residual v1 then added a dedicated zero-initialized scalar
activity residual while freezing the complete v4 conditional string path.
Only `149,761` parameters were trainable. Validation candidate acceptance F1
reached `0.829825`, while validation oracle string accuracy remained exactly
`0.867327` across all epochs, confirming training isolation.

The trained activity head improved the best hierarchical source TAB F1 to
`0.652654` at threshold `0.50`, with onset F1 `0.814430`, repeated TAB recall
`0.625042` and `993` same-pitch wrong-string errors. All four source gates
still failed, so the frozen mixture-Demucs gate remained unread.

The experiment establishes that activity/string coupling can be removed
cleanly, but separation alone is not sufficient. Further threshold tuning is
not justified; a successor needs stronger temporal or performance-context
evidence and better supervised coverage of same-pitch cross-string ambiguity.
Detailed evidence is in `candidate-activity-residual-v1-result.md`.

## Temporal candidate string context v1

Temporal string v1 added 20 bidirectional, reference-free candidate trajectory
features and deterministic ambiguity/rare-pair/cross-string loss weights
above the frozen activity-v1 and v4 path. Only a zero-initialized `2,849`
parameter conditional-string residual was trained.

Epoch 2 increased governed validation oracle string accuracy from `0.867327`
to `0.867447`, a gain of only `0.000121`. On the independent 60-track
original-microphone source calibration, oracle string accuracy remained
exactly `0.876502` (`7,367 / 8,405` correct). It therefore failed the required
strict source improvement.

The model was rejected before the end-to-end threshold scan, and the frozen
mixture-Demucs gate remained unread. Hand-designed trajectory summaries and
reweighting the same GuitarSet events did not change the source decision
boundary. A successor needs an explicit sequence representation with
neighboring string hypotheses and genuinely new aligned cross-string
performances. Detailed evidence is in
`candidate-temporal-string-v1-result.md`.

## Explicit candidate sequence context v1

The successor experiment replaces the hand-designed temporal summary with an
explicit model over ordered Basic Pitch candidate groups. A source audit first
checked every verified real string/fret source without reading review queues,
test splits or frozen promotion gates.

GuitarSet is the only available source with meaningful phrase-level
same-pitch cross-string supervision: the governed mixture manifest contains
1,674 adjacent same-pitch cross-string transitions within two seconds across
440 tracks. AG-PT-set train contains none, while Guitar-TECHS train contains
only two. Both auxiliary sources remain valid for single-note and cross-domain
evaluation, but are excluded from this sequence baseline rather than being
misrepresented as new cross-string phrase data.

Candidate sequence string v1 freezes activity-v1 and all v4 local position
components. A 93,190-parameter sequence residual receives candidate pitch,
confidence, duration, the six frozen conditional string logits and the
playable-string mask. Candidate tokens are pooled into ordered group
embeddings, encoded by a one-layer bidirectional GRU and decoded back to six
conditional string residuals. The output layer is zero-initialized, invalid
positions remain masked, and the total candidate activity probability is
preserved exactly.

Training uses 32-group windows with stride 16 over 69,571 train and 17,400
validation candidate groups. No candidate is truncated; overlapping residuals
are averaged at inference. Selection uses unique, unweighted GuitarSet
validation oracle string accuracy. Source calibration and end-to-end threshold
search remain gated in that order. Full inputs, optimization settings and
promotion thresholds are frozen in
`candidate-sequence-string-v1-preregistration.md`; source evidence is in
`candidate-sequence-string-v1-data-audit.md`.

Epoch 6 increased governed validation oracle string accuracy from `0.867327`
to `0.885797`. The gain also held on the fixed 60-track original-microphone
source slice: oracle accuracy increased from `0.876502` to `0.894349`,
correcting 150 additional active-candidate string decisions. A later identity
audit found that this slice is contained in the same 120-track governed
validation membership, so it is comparability evidence rather than an
independent transfer result.

The best hierarchical source point was activity threshold `0.50`: TAB F1
`0.683021`, `785` same-pitch wrong-string errors, onset F1 `0.818519` and
repeated TAB recall `0.642494`. Only the onset gate passed. The model was
therefore rejected without a separate mixture-Demucs rerun, and v24 remains
unchanged. The later audit also found that all 60 historical mixture gate
tracks were already present in governed validation, so that dataset is no
longer classified as a sealed unread gate.

This result validates explicit sequence representation as a stronger
direction than hand-designed temporal summaries, but also confirms that
conditional string improvements alone cannot meet end-to-end activity and
repeated-note requirements. Detailed evidence is in
`candidate-sequence-string-v1-result.md`.

## Candidate sequence decoder calibration v1

A decoder-only successor froze activity-v1, sequence-v1 and all data inputs,
then scanned 30 combinations of candidate activity threshold and conditional
string top-1/top-2 probability margin. Selection used only the governed
validation report and required onset F1 and repeated TAB recall to remain at
least as high as the activity `0.50`, margin `0` baseline.

The selector retained the unchanged baseline. Its validation TAB F1 was
`0.664779`; every nonzero margin reduced TAB F1 at the same activity
threshold. Margin filtering did reduce wrong-string counts, but it removed
enough correct and repeated events that the end-to-end tradeoff worsened.

The fixed 60-track original-microphone rerun exactly reproduced sequence-v1:
TAB F1 `0.683021`, `785` same-pitch wrong-string errors, onset F1 `0.818519`
and repeated TAB recall `0.642494`. There was no decoder gain, and three
absolute production gates still failed.

The run also corrected the gate interpretation. All 60 source-calibration
tracks and all 60 historical mixture-Demucs gate tracks occur inside the same
120-track governed validation split. Those slices are not independent sealed
gates. The source result is retained only for fixed-slice comparability, the
mixture slice was not rerun, and production promotion is frozen until a
genuinely non-overlapping governed gate is established.

The margin option defaults to zero and remains diagnostic only. Sequence-v1
and v24 remain unchanged. Detailed evidence is in
`candidate-sequence-decoder-calibration-v1-result.md`.

## Candidate sequence string v2 and representation audit

String v2 tested source-balanced training and a whole-group structured
likelihood on the fixed formal-v2 training-only partition. All four trained
epochs reduced the structured loss but regressed assigned-string accuracy,
wrong-string decisions and repeated-string true positives. The experiment
stopped at its training-only gate without reading governed GuitarSet, AG-PT
validation or Guitar-TECHS P2 validation.

A following representation audit tested candidate-local onset-baseline
subtraction and gain normalization on the same fixed partition. Source
balanced accuracy decreased by only `0.004149`, while pooled string accuracy
decreased by `0.031515`; all real sources lost string accuracy. The
representation was rejected before model preregistration or training.

These results prohibit nearby retries of the string-v2 structured objective
or local source normalization. Detailed evidence is in
`candidate-sequence-string-v2-result.md` and
`candidate-source-invariant-representation-v1-result.md`.

## Guitar-TECHS P3 phrase supervision and string v3

The P3 music partition contributes 24 correlated direct-input and mic+amp
tracks from 12 performances. Its candidate cache contains 6,685 candidates
across 3,416 ordered groups. Frozen string v1 accepts 1,136 reference-active
candidates, assigns 659 correctly and 477 to the wrong string, for accuracy
`0.580106`; repeated-string correctness is `246 / 431`.

P3 contributes 250 dual-modality same-pitch cross-string transitions within
two seconds, representing 125 underlying performance transitions. It has one
performer, so no P3 track subset is used as internal validation.

Candidate sequence string v3 isolates the data change:

- initialize the complete 93,190-parameter sequence module from string v1;
- train only on 384 non-calibration GuitarSet tracks plus all 24 P3 tracks;
- exclude AG-PT-set, Guitar-TECHS P1 and synthetic records from gradients;
- retain the original per-candidate set-valued cross-entropy and all frozen
  frontend, activity, architecture and decoder settings;
- assign P3 20% of replacement-sampler probability mass with fixed weight
  `4.08955223880597`;
- select an epoch only on the unchanged 268-record formal-v2 training
  holdout, then evaluate governed GuitarSet, AG-PT and Guitar-TECHS P2 once
  in that order.

The full inputs, three-epoch optimization, source-preservation checks,
cross-source gates and output names are frozen in
`candidate-sequence-string-v3-preregistration.md`, SHA-256
`e6594381f5bc45a99afa92f29a775f1362e60d6bb4ef5c61c5863f6497f0173d`.

The dedicated fixed-contract entry point is
`stringtrace-train-candidate-sequence-v3`. It exposes no experiment
hyperparameter overrides. Run the deterministic, fail-closed input audit
without starting training:

```bash
.venv/bin/stringtrace-train-candidate-sequence-v3 \
  --training-root apps/api/data/training \
  --preregistration \
    docs/candidate-sequence-string-v3-preregistration.md \
  --audit-only
```

The audit reproduces the frozen formal-v3 counts, formal-v2 calibration
partition, gradient selection, P3 cache identity, candidate groups, sequence
windows and replacement-sampler share. It writes
`reports/candidate-sequence-string-v3-input-audit.json`.

Only after reviewing that audit, start the single fixed three-epoch job by
removing `--audit-only`:

```bash
.venv/bin/stringtrace-train-candidate-sequence-v3 \
  --training-root apps/api/data/training \
  --preregistration \
    docs/candidate-sequence-string-v3-preregistration.md
```

The v3 run later completed and failed every training-only preservation gate,
so it did not authorize governed or cross-source evaluation. Follow-up work
kept the same string-v1 initialization, data boundary, objective, decoder,
and external evaluation order while isolating the source-scale and replay
mechanisms:

- a frozen gradient audit found no stable GuitarSet/P3 conflict interval, but
  measured a `59.6x` complete-model P3/GuitarSet mean-gradient norm ratio;
- v4 reduced P3 sampler mass from `20%` to `1%`, but still failed the
  training-only preservation gate;
- v5 removed P3 and showed that replacement replay alone still drifted;
- v6 traversed every GuitarSet window exactly once per epoch and still
  drifted;
- v7 added frozen module trust regions and produced the first eligible
  checkpoint;
- v8 retained the v7 anchor and injected exactly `33 / 33 / 34` P3 windows,
  selecting epoch 1 with the strongest training-only result;
- v9 replaced those P3 injections with equal-step GuitarSet replay. Its
  selected checkpoint exactly matched v7, while the preregistered
  matched-epoch attribution remained `mixed_inconclusive`.

After v9 closed the attribution control, v8 entered the fixed external
evaluation order. It failed the first governed GuitarSet gate: TAB F1 changed
from `0.664778984` to `0.664674113`, same-pitch wrong strings increased from
`1672` to `1674`, and repeated TAB recall changed from `0.619705185` to
`0.619620468`; onset F1 remained exactly unchanged. AG-PT held-out and
Guitar-TECHS P2 therefore remained unread.

V8 is rejected for promotion and remains research-only. No runtime bundle or
default Worker model changed. Detailed contracts and evidence are in the
string v4-v9 preregistration/result documents and the two gradient-audit
reports. The final external decision is recorded in
`candidate-sequence-string-v8-promotion-result.md`.

## Residual frontend coverage v1

A fixed, aggregate-only frontend audit now decomposes every eligible reference
into missing onset group, onset-present/pitch-absent, or onset-and-pitch
covered. It reads existing caches only, rejects review/sealed paths,
quarantined references, duplicate track/audio identities, missing or malformed
caches, and writes no track-level identities.

Across 120 GuitarSet, 72 AG-PT-set and 12 Guitar-TECHS validation tracks, the
production `0.35 / 0.25 / 70 ms` frontend covers onset and pitch for 21,272 of
25,286 references (`84.13%`). Of 4,014 uncovered references, 3,068 (`76.43%`)
already have an onset group and lack only the correct pitch; 946 (`23.57%`)
lack an onset group. Formal-v3 train reproduces the same structure: 13,654
onset-present/pitch-absent references versus 3,773 with no onset group.

This evidence rejects another nearby global low-threshold retry. The next
single-variable experiment adds absent pitches only inside existing production
candidate groups, leaving onset creation and all downstream components frozen.
Its architecture, training-only stop gate, evaluation order and exact v24
preservation thresholds are frozen in
`residual-pitch-completion-v1-preregistration.md`. The detailed evidence is in
`residual-frontend-coverage-v1-audit.md`; pending residual-onset human review
is not an input and does not block this experiment.

Pitch completion v1 then completed its one permitted run on 729 gradient
tracks with 268 training-only calibration tracks. No epoch/threshold pair met
the conjunctive precision `>= 0.75` and recall `>= 0.10` gate. The best F1
point reached precision `0.243902`, recall `0.314607`, and F1 `0.274779`.
The strongest point retaining at least `0.10` recall reached only `0.386728`
precision. At threshold `0.90`, epoch 3 precision rose to `0.674419` while
recall fell to `0.043446`.

The run is rejected before governed evaluation. It wrote no checkpoint, read
no governed candidate report, and does not authorize threshold, class-weight,
epoch-count, or hidden-size retries. A successor needs materially stronger
pitch-local or pretrained multi-pitch evidence under a new preregistration.
Full evidence is in `residual-pitch-completion-v1-result.md`.

## Basic Pitch raw activation separability audit v1

The materially different follow-up inspected Basic Pitch 0.4 raw onset, note,
and contour activations directly at existing production candidate groups. It
used only the unchanged 268-track training-internal calibration partition,
kept all 1,153,219 absent-pitch negatives, and did not train a model or create
new onset groups.

The fixed extraction caches local activation peaks for MIDI 40 through 88.
The fixed audit evaluates five direct score formulas, 12 thresholds, and four
per-group pitch caps. Prepare and validate the ignored local caches with:

```bash
PYTHONPATH=services/worker .venv/bin/python -m \
  stringtrace_ml.audit_basic_pitch_raw_activation \
  --training-root apps/api/data/training \
  --preregistration \
    docs/basic-pitch-raw-activation-separability-v1-preregistration.md \
  --prepare-cache
```

Run the aggregate-only frozen grid with:

```bash
PYTHONPATH=services/worker .venv/bin/python -m \
  stringtrace_ml.audit_basic_pitch_raw_activation \
  --training-root apps/api/data/training \
  --preregistration \
    docs/basic-pitch-raw-activation-separability-v1-preregistration.md \
  --audit
```

The one formal run evaluated 24,470 existing candidate groups and 2,670
missing-pitch positives. No rule met precision `>= 0.75` and recall `>=
0.10`. Best F1 was `0.206897`; the strongest point retaining recall `>=
0.10` reached only precision `0.243902` and recall `0.138577`. Maximum
precision anywhere was `0.251923` at recall `0.098127`.

The audit is rejected without governed evaluation. Basic Pitch-derived raw
activation and nearby pitch-local CQT retries are closed. At that point, the
next investigation was required to audit materially different,
license-verified multi-pitch representations before receiving a new
preregistration. Full evidence is in
`basic-pitch-raw-activation-separability-v1-result.md`.

## Pretrained multi-pitch license and feasibility audit v1

The follow-up screened pretrained multi-pitch candidates with separate gates
for inference code, weight artifacts, training data, temporal/pitch mapping,
safe checkpoint loading, and local reproducibility. Repository licenses were
not copied onto model weights or training datasets.

Official MT3, YourMT3+, Jointist, Omnizart, Timbre-Trap, FretNet/TabCNN,
piano transcription, Harmonica, and the MR-MT3 model repository were compared
under the same contract. No artifact is approved for production distribution.
The existing `mt3.pth` is the official MT3 checkpoint, not a memory-retaining
MR-MT3 checkpoint. Its training mixture includes MAESTRO, so the internal
`mr-mt3` provider remains a research-only adapter compatibility ID.

The only candidate admitted to a further training-internal technical audit is
`slakh_f1_0.65.pth`: the MR-MT3 repository trains this MT3 baseline from
scratch on Slakh, its model repository declares MIT, and Slakh2100-redux is
published under CC BY 4.0. The frozen local artifact is `183637952` bytes with
SHA-256
`a9fc728af2b7e72aa0517c1fe2f4dddb3f01211e7a2da467277593733d6f080b`.
It loaded with `weights_only=True`, matched the model with zero missing or
unexpected keys, and produced 46 note-on events for a four-second smoke input.

That smoke run took `283.954 s` on CPU (`70.988x` slower than real time).
The same input did not finish on MPS within ten minutes. The 268-track
calibration set would exceed 250 CPU hours, so the current machine must not run
the complete audit. A frozen CUDA-only resource pilot and candidate-completion
contract are recorded in
`slakh-mt3-candidate-completion-v1-preregistration.md`. The complete license
matrix and sources are in
`pretrained-multipitch-license-and-feasibility-v1.md`.

Run the frozen 12-track resource pilot only on a CUDA executor with the
frozen Python 3.12 runtime:

```bash
python -m stringtrace_ml.audit_slakh_mt3_candidate_completion \
  --training-root apps/api/data/training \
  --preregistration \
    docs/slakh-mt3-candidate-completion-v1-preregistration.md \
  --checkpoint \
    apps/api/data/training/.model-audit-v1/models/slakh_f1_0.65.pth \
  --pilot
```

The command validates the complete frozen input boundary, safely loads the
checkpoint with `weights_only=True` and `strict=True`, selects 12 calibration
records by ascending audio SHA-256, and runs every full track twice. It writes
only aggregate duration, deterministic event digest, elapsed-time, and device
memory evidence. A non-CUDA executor exits with `cuda_required`, does not
write a pilot report, and must not fall back to CPU or MPS.

Only a `passed_resource_pilot` report permits the training-only quality audit:

```bash
python -m stringtrace_ml.audit_slakh_mt3_candidate_completion \
  --training-root apps/api/data/training \
  --preregistration \
    docs/slakh-mt3-candidate-completion-v1-preregistration.md \
  --checkpoint \
    apps/api/data/training/.model-audit-v1/models/slakh_f1_0.65.pth \
  --audit
```

The Windows CUDA run completed all 268 training-internal calibration records
with zero inference failures. It reached precision `0.009513`, recall
`0.009738`, and F1 `0.009624`, so both frozen quality gates failed. The
`slakh_f1_0.65.pth` artifact and decoder combination is closed: it is not
eligible for governed evaluation, product integration, post-hoc filtering, or
nearby retries. The complete evidence and decision are recorded in
`slakh-mt3-candidate-completion-v1-result.md`.

## Pitch completion v2 feasibility

The successor feasibility audit found no external pretrained weight with both
a production-compatible artifact license and a sufficiently traceable training
lineage. MERT v1, MERT v0 public, and music2vec weights are CC BY-NC 4.0.
SynthTab states CC BY-NC 4.0 for the dataset while its repository license says
CC BY 4.0, and its source DadaGP files are distributed for research access.
GOAT and GAPS are non-commercial; IDMT-SMT-GUITAR remains evaluation-only.

V2 therefore proposes a compact guitar-domain encoder trained from scratch,
not another external checkpoint. The input is a full-band multi-resolution
STFT window. Dense frame pitch, onset, and six-string fret heads train the
shared representation, while a cardinality-aware query head may add missing
pitches only inside existing production candidate groups. It cannot create,
remove, retime, or duplicate a base candidate.

The former v1 gradient partition provides 729 eligible records, 8.336 hours,
87,107 reference events, 81,470 candidate groups, and 10,972 completion
targets. The current draft excludes the consumed 268-track calibration
partition. Those records cannot become fresh independent validation or support
post-hoc tuning. This is not a permanent ban on training: a new preregistration
may reclassify licensed records as training-only before any v2 experiment,
provided separate selection/evaluation boundaries and exposure history are
preserved. No reclassification has been performed.

The four approved official Guitar-TECHS P1/P2 chord and scale archives have now
been acquired and verified by exact size, MD5, and local SHA-256. The real
held-contract import indexed 80 recordings and 160 audio views, retained every
raw MIDI note, and saved 80 eligible-pair alignment estimates. Content was
allocated before those estimates: 32 P1 training candidates, eight unread P2
gate candidates, and 40 quarantined opposite-performer recordings.
The 729 existing primary audio files were rehashed and matched their declared
identities. Joint audio/MIDI/symbolic identity checks found no cross-role
collisions; all new P1 data joins the existing P1 performer component.

P2 must remain unread by model-quality analysis until checkpoint and decoder
freeze. It is only a proposed
one-read recording-level validation until recording, content, and derivation
isolation passes; shared P1/P2 chord or scale content must not cross roles. Its
performer is known from historical evaluation, so an eligible boundary
authorizes research progression only and does not replace the future sealed
set.

The P1 review package contains 192 listening clips and waveform plots across
32 recordings and both audio views. Its manual CSV is blank. Automatic timing
estimates are not a manual residual audit, and those short clips cannot prove
full-recording annotation completeness.

The follow-up evidence audit verifies 17 legacy MIDI files, recovers ten
missing legacy content labels, and validates the original symbolic recipes
for all 102 synthetic records. Human performer/session fields are explicitly
not applicable for that original synthesis. All 199 mixture metadata records
match their declared generator parameters, source hashes, and actual output
hashes; 150 parent identities match eligible originals, while 49 remain
unverified in that subset. Intermediate mixtures were not retained, and 450
real or derived record rows still lack direct session evidence.

The metadata-only exposure supplement now resolves all 49 outside-subset
parent declarations to consumed-268 train metadata. All declared hashes match;
none of those parent audio files or annotations were opened by this supplement.
This preserves their exposure history without changing the current pool or
claiming fresh-validation eligibility or actual-parent-audio verification.

The subsequent authorized training-start audit rehashed all 199 original
TRAIN source audio files, including those 49 consumed-parent originals, and
every hash matched. This new audio-byte-only evidence is separate from the
earlier metadata supplement. It opens no historical test/review audio,
analyzes no consumed annotations, and changes no gradient membership.
All 80 admitted-pair correction records also satisfy the frozen deterministic
recipe, identity, event-population, and 150 ms bound checks.

The P1 gate checks frozen sample/asset identity, a separate completed CSV,
finite observed onsets within each clip, a hash-bound human attestation, and
full-audio completeness checklists. Actual results remain 192 pending onset
samples and 64 pending full audio views. Eleven new gate checks pass; no
automatic estimate was submitted as human truth. Follow-up evidence is in
`../pitch-completion-v2-gate-progress.md`.

The local P1 review workspace supports waveform onset marking, slow playback,
atomic progress saves, full-audio six-string annotation review, and explicit
CSV-hash-bound attestation export. It streams P1 ZIP members without full
extraction and exposes no P2 audio route. Eight isolated generated-fixture
checks verify persistence, export/invalidation, completeness checks, media
ranges, and the parent evidence boundary. Browser checks on actual P1 material
left every human observation blank. Run `stringtrace_ml.p1_review_server` as
described in the data workflow.

No CPU model training or GPU run has started. Manual alignment and
completeness review, session/derivation evidence, final connected-component
partition admission, and the minimum P2 target population remain incomplete.
After data admission, the CPU recipe must be frozen before determinism,
overfit, and low-cost quality checks. The actual data-stage decision is in
`pitch-completion-v2-result.md`; reproducible commands are in
`pitch-completion-v2-data-workflow.md`. The evidence matrix is in
`pitch-completion-v2-license-and-data-feasibility.md`; the not-yet-frozen
contract is in `pitch-completion-v2-preregistration-draft.md`.

CPU/GPU training is now user-authorized. Actual runtime checks verify CPU and
Apple MPS tensor allocation with 8 logical CPUs and 16 GiB memory; CUDA is
unavailable. Training remains blocked by the empty human-review records,
unadmitted session/derivation evidence, isolated P2 target population, and
unfrozen partition/CPU recipe. P2 has 1,486 range-valid reference notes over
eight underlying recordings and 16 bound views; these are not a verified
missing-pitch population. The existing `train_pitch_completion` remains the
closed v1 trainer; no v2 model has been implemented or trained. Ten new
preflight checks pass. See `training-start-preflight.json` in v2 gate evidence.
