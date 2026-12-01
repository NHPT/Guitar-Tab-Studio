# Residual pitch completion v1 preregistration

Status: frozen before implementation and training. One implementation and one
training run are permitted. This remains research-only and cannot change the
default Basic Pitch backend.

## Hypothesis

The frozen frontend already finds an onset group for `96.26%` of the 25,286
governed validation references. Among the 4,014 uncovered references, 3,068
have a matched onset group and lack only the correct pitch. Formal-v3 train
contains 13,654 examples of the same failure mode.

Pitch completion v1 tests one isolated change:

> Can a supervised multi-pitch head add missing pitches only at existing
> production candidate groups, while preserving the frozen end-to-end onset,
> TAB, and repeated-note baselines?

It does not attempt to recover the 946 validation references with no onset
group. A later onset experiment requires separate evidence and
preregistration.

## Frozen evidence and inputs

| Input | SHA-256 |
|---|---|
| Frontend coverage audit result | `bcc80461d781f9adee89afc300933b57564991ef73767294514a53afc1031b15` |
| Formal-v3 train coverage audit | `a0f9c738e4ea49778ba2d7a26e2ec2596a4af411ff45b4907872550bd7eb52b0` |
| `governed-v1/formal-training-manifest-v3.jsonl` | `cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d` |
| Formal-v3 train candidate-cache set | `9c7bf7dfbeb85146c8bf2c2dcd5a15772d2c62f1ea00b1665dd6a264e85e47c2` |
| GuitarSet validation manifest | `7646fcb2e321b48e85c8e4b4f0c2ed278cc05f0b7267cc97c4daa2e673443e2d` |
| AG-PT validation manifest | `83abea78a2786131bdf3776def93d80c4141cb825afadf44a7908c925d67d708` |
| Guitar-TECHS validation manifest | `6f796466be2cae19783c177b4a821389a1f1fee3a7d1346e98dd1c4761540a4b` |
| Governed validation candidate-cache set | `f26a83731921d864daab252f85e76f651c2e7469657fc6212e814954f98d6151` |
| Position checkpoint v12 | `3e1e3507627b15c7ec1863022e6ae2ad8da5717a73cab7b6352d90e0d108c5dd` |
| Primary activity checkpoint v18 | `2ee80b85a228a7f675f464adec82097b48437087ad4c70778653aa07c566be58` |
| Supplemental activity checkpoint v24 | `931946fcf507f089f556b8e4c469ae4c41240c9dd3262b988815ce9e37f886e7` |
| Source ledger | `de5b817d884422a15bb918b094caafbef856f4b612fb67cbbd9328ef90d2610a` |

The fixed formal-v2 calibration partition remains 20% with seed `20261122`
and selected-key SHA-256
`c45b0af54438e183b5e39bd97e79185a74be2170d35ca1f91e47ef490feeaf0f`.
It is used for epoch and threshold selection only. All remaining formal-v3
train records are gradient data. Review queues, test splits, sealed assets,
and validation manifests are prohibited during training and model selection.

## Frozen candidate and target construction

The base candidate frontend remains Basic Pitch onset `0.35`, frame `0.25`,
minimum note length `70 ms`. Candidates form groups within `45 ms`; reference
groups match the nearest candidate group within `50 ms`.

For each candidate group:

1. extract the existing 3-channel CQT/positive-flux/signed-delta patch with
   two frames before and 12 frames after the group onset;
2. encode the current candidate pitches as a 49-bin mask for MIDI 40 through
   88;
3. convert references with annotation-specific tuning plus absolute fret;
4. target only reference pitches assigned to this onset group and absent from
   the current candidate mask;
5. use an all-zero target for unmatched candidate groups;
6. mask already-present candidate pitches from both loss and supplemental
   output.

Targets are set-valued by pitch. Multiple strings sharing one pitch require
one supplemental pitch candidate; downstream position assignment remains
responsible for playable string/fret selection.

Supplemental events inherit the existing group's first onset. Their duration
is the median duration of candidates in that group and their confidence is the
completion probability. No event may create a new onset group, remove or
retime a Basic Pitch candidate, or emit outside MIDI 40 through 88.

## Frozen model

The v12 `spectral_encoder` and `spectral_projection` are loaded and frozen.
The trainable 50,609-parameter head is:

1. candidate mask projection `49 -> 64`, followed by SiLU;
2. concatenation with the frozen 256-dimensional spectral embedding;
3. linear `320 -> 128`, SiLU, dropout `0.10`;
4. linear `128 -> 49` completion logits.

No recurrent layer, source embedding, string/fret label, source-specific head,
onset head, adapter, or pretrained pitch-completion checkpoint is allowed.

## Fixed loss and optimization

Each absent pitch bin uses binary cross-entropy. Its positive weight is
computed once from gradient data as
`min(64, max(1, negative_count / positive_count))`; a bin with no positives
has weight `1` and cannot be emitted. The calibration partition does not
contribute gradients or class weights.

| Parameter | Value |
|---|---:|
| Epochs | 3 |
| Batch size | 256 candidate groups |
| Optimizer | AdamW |
| Learning rate | `0.0001` |
| Weight decay | `0.0001` |
| Scheduler | cosine, minimum `0.000005` |
| Gradient norm cap | `5.0` |
| Seed | `20261123` |
| Device | CPU |

There is one run. No learning-rate, loss-weight, architecture, epoch-count,
source-weight, augmentation, or sampling retry is permitted.

## Calibration and training-only stop gate

For each epoch, evaluate completion thresholds
`0.50, 0.60, 0.70, 0.80, 0.90` on the frozen training-only calibration
partition. Added-pitch precision counts a prediction as correct only when its
pitch belongs to a reference assigned to that group. Missing-pitch recall uses
only absent reference pitches at matched onset groups.

An epoch/threshold pair is eligible only if:

1. added-pitch precision is at least `0.75`;
2. missing-pitch recall is at least `0.10`;
3. no base candidate is removed, changed, or duplicated;
4. no supplemental onset lies outside an existing base group;
5. all input identities, target counts, class weights, model parameters, and
   candidate counts match the input audit.

Select the eligible pair with highest completion F1, then higher precision,
then higher recall, then higher threshold, then earlier epoch. If none is
eligible, reject the experiment without reading governed validation results.

## Fixed evaluation order and gates

The selected checkpoint and threshold are frozen before evaluation. The
position v12, activity v18, supplemental v24, assignment, and decoder settings
remain unchanged. Source-specific thresholds are prohibited.

### 1. Governed GuitarSet

The 120-track frontend audit must recover at least 294 of the 2,937
onset-present/pitch-absent references with added-pitch precision at least
`0.75`. Missing-onset count must remain exactly 884.

The fixed 60-track end-to-end report has baseline:

| Metric | Baseline |
|---|---:|
| Pitch F1 | `0.7283587935761848` |
| TAB F1 | `0.6798864081472777` |
| Onset F1 | `0.8045436741088915` |
| Repeated TAB recall | `0.6902744832260250` |

Pitch F1 must strictly improve. TAB F1, onset F1, and repeated TAB recall must
not decrease. Failure stops evaluation.

### 2. AG-PT-set validation

The frontend audit must recover at least 10 of 98 missing-pitch references
with added-pitch precision at least `0.75`. Missing-onset count must remain 15.

| Metric | Baseline |
|---|---:|
| Pitch F1 | `0.8302433371958283` |
| TAB F1 | `0.37166859791425255` |
| Onset F1 | `0.8435689455388180` |
| Repeated TAB recall | `0.33783783783783783` |

Pitch F1 must strictly improve. TAB F1, onset F1, and repeated TAB recall must
not decrease. Failure stops evaluation.

### 3. Guitar-TECHS validation

The frontend audit must recover at least four of 33 missing-pitch references
with added-pitch precision at least `0.75`. Missing-onset count must remain 47.

| Metric | Baseline |
|---|---:|
| Pitch F1 | `0.6516092603049124` |
| TAB F1 | `0.28797289666854886` |
| Onset F1 | `0.6640316205533597` |
| Repeated TAB recall | `0.16666666666666666` |

Pitch F1 must strictly improve. TAB F1, onset F1, and repeated TAB recall must
not decrease. The six repeated references are a preservation check, not
enough evidence for a source-specific repeated-note claim.

Passing all three gates authorizes only a broader research assessment.
Production still requires sealed evaluation, TAB F1 at least `0.75`, repeated
recall at least `0.85`, and all release-governance conditions.

The frozen baseline report hashes are:

| Report | SHA-256 |
|---|---|
| GuitarSet v24 | `d38f900f31aa407951065bb2a4c0105288ccf09b30de70c02055acc5981ddee6` |
| AG-PT v24 | `0c6278377b16e876c6fed40190fb059c946c61890c95fd1712be615f051002f2` |
| Guitar-TECHS v24 | `38dac7222e0318c081181e82e04cf2ea829accdc885f8209592e826f23db8e5a` |

## Fixed outputs

- input audit: `reports/residual-pitch-completion-v1-input-audit.json`;
- checkpoint: `checkpoints/residual-pitch-completion-v1.pt`;
- training log: `reports/residual-pitch-completion-v1-training.jsonl`;
- GuitarSet report: `reports/residual-pitch-completion-v1-guitarset.json`;
- AG-PT report: `reports/residual-pitch-completion-v1-agpt.json`;
- Guitar-TECHS report:
  `reports/residual-pitch-completion-v1-guitar-techs.json`;
- final decision: `docs/residual-pitch-completion-v1-result.md`.
