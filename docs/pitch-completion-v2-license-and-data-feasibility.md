# Pitch completion v2 license and data feasibility

Assessment date: 2026-11-25.

Status: feasibility complete. A from-scratch guitar-domain encoder is
conditionally eligible for preregistration. No external pretrained weight is
approved, and no GPU training is authorized yet.

## 1. Decision

Pitch completion v2 should not be another MT3, Basic Pitch activation, or
pitch-local CQT retry. The eligible direction is:

1. train a compact guitar-domain encoder from scratch;
2. use only file-level, license-verified audio and aligned labels;
3. pretrain the encoder on dense pitch/onset/string supervision;
4. condition a separate multi-pitch completion head on an existing production
   onset group and its candidate-pitch mask;
5. prohibit creation, deletion, or retiming of onset groups;
6. establish a new unread validation boundary before any GPU run.

The existing 729-track gradient partition is useful but small: 8.336 hours,
87,107 labeled events, and 81,470 candidate groups. Its completion supervision
is heavily concentrated in GuitarSet. It is enough for a bounded feasibility
experiment, not enough to claim broad real-guitar generalization.

The near-term data addition that satisfies both task fit and commercial-use
policy is the approved Guitar-TECHS P1/P2 chord and scale
archives. They provide synchronized per-string MIDI and polyphonic guitar
content under CC BY 4.0. P1 is eligible for training after acquisition and
alignment checks. P2 is a proposed one-read recording-level validation
boundary, conditional on the content and lineage isolation audit.

## 2. Existing governed inventory

The frozen formal-v3 train split contains 997 records. Pitch completion v1
partitioned it into 729 gradient records and 268 training-only calibration
records. The 268 records have now influenced v1 selection, the Basic Pitch raw
activation audit, and the Slakh MT3 audit. They have permanently lost eligibility
as fresh independent validation; this does not permanently prohibit training
on licensed records.

The current v2 draft conservatively keeps the 729-record starting pool and
does not reopen the 268 records for model selection, threshold selection,
feature tuning, or error analysis. Before any v2 experiment, a new frozen
preregistration may explicitly reclassify eligible records from those 268 as
training-only, provided genuinely separate selection and evaluation boundaries
are established and prior exposure remains recorded. Such a decision must be
made before v2 metrics are observed, not after a failed gate. No records have
been reclassified by this feasibility report.

### 2.1 Eligible former-gradient records

| Source | Tracks | Hours | Events | Candidate groups | Completion targets |
| --- | ---: | ---: | ---: | ---: | ---: |
| GuitarSet | 384 | 3.2335 | 70,230 | 55,946 | 9,552 |
| AG-PT-set | 209 | 3.7514 | 10,483 | 17,632 | 366 |
| Guitar-TECHS | 34 | 1.2378 | 4,762 | 6,423 | 1,034 |
| Project synthetic | 102 | 0.1133 | 1,632 | 1,469 | 20 |
| Total | 729 | 8.3360 | 87,107 | 81,470 | 10,972 |

The 10,972 targets occur in 8,703 positive groups. Missing-pitch cardinality
is:

| Missing pitches in group | Positive groups |
| ---: | ---: |
| 1 | 6,913 |
| 2 | 1,408 |
| 3 | 298 |
| 4 | 72 |
| 5 | 11 |
| 6 | 1 |

This distribution supports an explicit `0..6` missing-cardinality objective.
It also shows why a flat 49-bin classifier is poorly matched to the problem:
72,767 gradient groups have no completion target.

### 2.2 Source suitability

**GuitarSet 1.1.0** is the main polyphonic phrase source. Its official Zenodo
record applies CC BY 4.0 to the dataset files and publishes the hashes of the
annotation and microphone archives. It provides time-aligned pitch contours,
string/fret positions, chords, and beats. The current local 360-record import
has already passed the official per-file checksum audit.

**AG-PT-set** is CC BY 4.0 and contains 15 hours 55 minutes of monophonic
technique recordings, of which 10 hours 4 minutes and 32,592 notes are labeled.
It is useful for guitar timbre, onset, and single-note pitch representation,
but it cannot supply realistic polyphonic completion by itself.

**Guitar-TECHS** is CC BY 4.0 and provides synchronized per-string MIDI across
three players, multiple guitars, direct input, amplifier microphone, and
egocentric/exocentric microphones. The official release warns that signals may
have up to 100 ms temporal misalignment, so every imported archive needs a
persisted alignment correction and residual audit.

The historical project import covers P1/P2 technique material and P3 music
only. The new chord/scale acquisition and held-contract import have now
completed separately: four verified archives, 80 recordings, 160 audio views,
and 80 eligible-pair automatic alignment estimates. Manual residual,
completeness, and final partition admission remain incomplete.

**Project synthetic data** is commercially eligible only when every symbolic
input has an `original`, `public-domain`, or verified
`licensed-derivative` rights basis. It is useful for invariant and pipeline
tests, but its current 0.1133 hours do not justify a domain claim.

## 3. New data admission

The following official Guitar-TECHS archives are the only approved acquisition
target for the first v2 gate:

| Archive | Role | Bytes | Published MD5 |
| --- | --- | ---: | --- |
| `P1_chords.zip` | content-allocated training candidates | 981,741,162 | `be9ef8bbdceb1912d565254e607a6d94` |
| `P1_scales.zip` | content-allocated training candidates | 453,349,723 | `9c0b98e8fb42a522df727ea8bf545e4f` |
| `P2_chords.zip` | content-allocated unread gate candidates | 1,150,819,056 | `eb6f74dd19162237189281688ad7ad2e` |
| `P2_scales.zip` | content-allocated unread gate candidates | 471,254,783 | `96664853872f51e5f8aa4447313b7cf5` |

Before use, the acquisition implementation must:

- download only the four named files from the official Zenodo record;
- validate exact size and published MD5 before extraction;
- record local SHA-256 for every archive and extracted asset;
- parse per-string MIDI without merging simultaneous notes;
- preserve performer, recording, modality, and derived-audio lineage;
- estimate one deterministic audio/MIDI offset per recording, retain the raw
  timestamps, and persist the correction separately;
- keep every P2 chord/scale asset unread by model-development reports;
- reject cross-partition content, audio, MIDI, or lineage duplicates;
- produce aggregate-only manifests and audit reports.

P2 recording/content independence is not yet verified. Its performer has
appeared in historical project evaluation, and P1/P2 may share chord or scale
content. If the overlap audit finds shared content, the split must keep that
content in one role; if this leaves insufficient data, the proposed boundary
fails. Passing an eligible P2 gate authorizes only the next research stage. It
is not an unseen-performer claim or a replacement for the planned
100-plus-recording sealed production evaluation.

The official ZIP directories now confirm that all 28 chord and 12 scale
exercise identities are shared. The data recipe reserves six chord and two
scale exercises for P2 and the remaining 32 for P1, before model metrics.
Each opposite-performer counterpart is quarantined. This content allocation
remains subject to exact asset and symbolic-content collision checks,
annotation completeness review, and the 200-target population gate.

The existing 729-record component audit also joins all 384 GuitarSet records
into one performer/work component and all 209 AG-PT records into one exercise
component. The fixed seed's tentative 21-component internal holdout contains
AG-PT and 20 synthetic records; GuitarSet remains entirely in gradients.
This is an aggregate feasibility proposal only. The single GuitarSet
component can remain entirely in gradients; that fact alone is not a failure.
Missing session and lineage evidence still prevents final split admission.
The joint audit must also attach all new P1 views to the old P1 performer
component. Old annotations frequently omit pitch, so symbolic comparison
derives it from tuning and physical fret before comparing with raw MIDI.

The training-side alignment review generator produces a frozen CSV, listening
clips, and waveform plots for both P1 modalities and early/middle/late onset
groups. The CSV contains no fabricated reviewer or observed onset. P2 quality
remains outside this package. Automatic offsets and prepared review material
cannot satisfy the manual residual or full-recording completeness gate.

The actual run prepared 192 P1 listening clips and waveform plots, with a
blank reviewer ledger. The 729 existing primary audio files were independently
rehashed and all matched their declarations. Cross-pool declared audio/MIDI
identities and canonical symbolic sequences have zero cross-role collisions.
The joint development candidate graph contains 761 rows and 106 components;
it still fails admission for incomplete lineage evidence. Source-ancestor
audio and historical MIDI hash declarations have not all been rehashed.
See `pitch-completion-v2-result.md` for the aggregate decision and gate status.

## 4. Rejected and quarantined candidates

| Candidate | Evidence | Decision |
| --- | --- | --- |
| SynthTab | README says dataset CC BY-NC 4.0; repository `LICENSE` says CC BY 4.0; source material comes from research-only DadaGP; known repeated-note render bug affects about 3.5% of playing time | reject for production training |
| DadaGP | Code is MIT, but the repository asks users to request the dataset for research purposes; the Zenodo CC BY record is the conference paper, not the song files | reject |
| GOAT | Dataset record is restricted, CC BY-NC 4.0, and explicitly refuses commercial use, including internal testing | reject |
| GAPS | Terms restrict use to non-commercial research and prohibit redistribution without permission | reject |
| IDMT-SMT-GUITAR V2 | Official provider states evaluation-only CC BY-NC-ND 4.0 | evaluation only |
| GIHME | Paper is open, but the linked dataset repository contains only a placeholder and no downloadable, artifact-licensed corpus | unavailable |
| MERT v1, MERT v0 public, music2vec | Published model cards mark the weights CC BY-NC 4.0 | reject |
| Slakh-only MT3 | License trace was sufficient for research, but the frozen decoder audit reached precision `0.009513` and recall `0.009738` | technically closed |

Code licenses, paper licenses, repository metadata, dataset licenses, and
weight licenses are separate. None may be inferred from another.

## 5. Architecture feasibility

The proposed representation is materially different from the closed routes:

- input is a full-band, 2.56-second multi-resolution STFT tensor, not a
  pitch-local CQT patch or Basic Pitch activation;
- a compact frequency-preserving convolutional encoder is trained from
  scratch on the admitted guitar data;
- dense auxiliary heads predict frame pitch, onset, and string/fret state so
  the encoder learns from all 87,107 labeled events, not only completion
  failures;
- an onset-group query head receives the local encoded sequence, the existing
  49-bin candidate mask, and 49 learned pitch queries;
- a separate `0..6` cardinality head models whether the group is incomplete
  and how many pitches are missing;
- supplemental outputs remain masked to MIDI 40 through 88 and existing onset
  groups.

No external pretrained model, Basic Pitch internal activation, MT3 event
stream, v12 spectral encoder, or v1 completion checkpoint is an input.

## 6. Validation boundary

V2 requires four non-overlapping roles:

1. **V2 training**: eligible records derived from the former 729-track gradient
   set plus audited P1 chord/scale records.
2. **V2 internal selection**: a deterministic connected-component holdout
   carved from eligible former-gradient records before implementation. Because
   these records trained earlier models, repartitioning does not erase prior
   exposure or make them a fresh independent benchmark.
3. **V2 proposed recording validation**: unread P2 chord/scale records,
   frozen before model training and opened once after checkpoint and decoder
   selection, only if recording, content, and derivation isolation passes.
4. **Production sealed evaluation**: the planned 100-plus new real recordings,
   never used for v2 design, selection, or debugging.

Historical governed GuitarSet, AG-PT-set, Guitar-TECHS, and player-05 reports
remain regression/comparability evidence only. They are not independent model
selection sets.

## 7. Authorization state

The feasibility gate passes for documentation and acquisition work; the four
archive identities, held-contract importer, and deterministic correction
generation are complete. The 21-case data regression suite passes.
Before a GPU run, all of the following remain mandatory:

- four Guitar-TECHS archive identities verified;
- chord/scale importer implemented and tested;
- raw and effective timing corrections audited;
- train/internal/P2 boundaries frozen with content hashes;
- P2 contains at least 200 eligible missing-pitch targets;
- v2 preregistration changed from `draft` to `frozen`;
- CPU schema, leakage, determinism, overfit, and low-cost quality gates pass.

Until then, `pitch-completion-v2` is a design candidate, not a trained model or
an accuracy improvement.

## Sources

1. GuitarSet 1.1.0 dataset and file-level CC BY 4.0:
   https://zenodo.org/records/3371780
2. AG-PT-set dataset and file-level CC BY 4.0:
   https://zenodo.org/records/10159492
3. Guitar-TECHS dataset, archive hashes, synchronized MIDI, and CC BY 4.0:
   https://zenodo.org/records/14963133
4. Guitar-TECHS content and recording setup:
   https://guitar-techs.github.io/
5. SynthTab repository, download terms, known render bug, and dataset
   CC BY-NC statement: https://github.com/yongyizang/SynthTab
6. SynthTab repository license file:
   https://github.com/yongyizang/SynthTab/blob/main/LICENSE
7. DadaGP repository and research-purpose access statement:
   https://github.com/dada-bots/dadaGP
8. DadaGP code license:
   https://github.com/dada-bots/dadaGP/blob/master/LICENSE
9. GOAT restricted dataset and CC BY-NC terms:
   https://zenodo.org/records/15690894
10. GAPS dataset terms:
    https://aim-qmul.github.io/GAPS/
11. IDMT-SMT-GUITAR official evaluation-only terms:
    https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html
12. GIHME placeholder repository:
    https://github.com/numediart/GIHME
13. MERT v1 model card:
    https://huggingface.co/m-a-p/MERT-v1-95M
14. MERT v0 public model card:
    https://huggingface.co/m-a-p/MERT-v0-public
15. music2vec model card:
    https://huggingface.co/m-a-p/music2vec-v1
