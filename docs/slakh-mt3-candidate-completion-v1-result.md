# Slakh-only MT3 candidate completion v1 result

Status: rejected at the training-only quality gate. The frozen artifact and
decoder combination is closed. No governed evaluation or production
integration is authorized.

## Frozen run identity

| Evidence | SHA-256 |
|---|---|
| Preregistration | `d2d10876e215375c73d6500e802a4d7d8c5947dc44f885cee5b9968b277dccf2` |
| Formal-v3 manifest | `cb7cc83e0a887f3413a58fc0bbd8e4258db17a94936d8472f6cb3952afc6504d` |
| Calibration partition | `c45b0af54438e183b5e39bd97e79185a74be2170d35ca1f91e47ef490feeaf0f` |
| Calibration audio set | `7eaf700f22e7a3149a6188ecb0fd083b0bd965bb9272d0c679b5ee64f66baddd` |
| Candidate-cache set | `639ca5604afca48239ab0d6ad6c734603ccd500c517e8ff4bf8a68bd7912aa20` |
| Candidate-cache mapping | `129895f71d9fedfeb4c34f646f2b182993d7d3058dcb339cb132f5a3cce7a53d` |
| Slakh-only checkpoint | `a9fc728af2b7e72aa0517c1fe2f4dddb3f01211e7a2da467277593733d6f080b` |
| Passed pilot report | `e2f994dcd247f710039063faa68f75fedfeac40dbc4a585e42268422a1a118b8` |
| Quality audit report | `14dea77be5140f772322b676f00dbd4bc6a2aab3f0bdc9bd7e459bff84d801e4` |
| Quality audit log | `f04aef8a4e1f0ee89b12f6f846217e2061bd356b0d6b4c0d90d0eafe3d97cf18` |
| Result archive | `61fa2365d4b9e18f28a18cdf868920ddf489c4f8c897f3fb7b9210d4fed499d5` |

The result archive passed its external SHA-256, ZIP CRC, and all eight internal
file checksums. Both pilot and audit exit codes are zero.

## Execution integrity

The CUDA resource pilot passed all five gates. Its repeated event digests were
deterministic, projected runtime was `3.997408` GPU hours, and measured device
headroom was `92.3335%`.

The quality audit completed all 268 unique calibration records:

- 268 successful record completions and zero inference failures;
- one recoverable CUDA context error before record 238;
- the atomic checkpoint remained at record 237, and a fresh process resumed
  without a duplicate or missing completion;
- 17 model loads under the bounded worker lifecycle, including the fresh
  worker used for recovery;
- 17 identical Torchaudio zero-Mel-filter warnings, one per model process;
- no traceback in the final audit log.

Inference consumed `23,733.172640` seconds (`6.592548` hours). Model loading
consumed another `115.060829` seconds. Peak allocated and reserved CUDA memory
were `505,612,288` and `700,448,768` bytes.

## Training-only result

The frozen gate required precision at least `0.75` and recall at least `0.10`.

| Metric | Result | Gate | Decision |
|---|---:|---:|---|
| Precision | `0.009513` | `>= 0.75` | fail |
| Recall | `0.009738` | `>= 0.10` | fail |
| F1 | `0.009624` | diagnostic | fail |
| Inference failures | `0` | `0` | pass |

Aggregate classification counts:

| Count | Value |
|---|---:|
| Candidate groups | 24,470 |
| Candidate events | 43,147 |
| Positive items | 2,670 |
| Negative items | 1,153,219 |
| Predicted items | 2,733 |
| True positives | 26 |
| False positives | 2,707 |
| False negatives | 2,644 |

The decoder produced 305,810 notes, but 230,668 were outside the existing
candidate-group onset tolerance. Only 26 of 2,733 eligible completion
proposals were correct. The report also recorded 3,022,841 invalid decoded
events, indicating that this frozen checkpoint and decoder produce a very
large amount of unusable event output under the audited contract.

## Decision

The result is not marginal: precision is about 79 times below the required
minimum, and recall is about 10 times below the required minimum. Neither
post-hoc filtering nor a nearby parameter change can turn this run into an
eligible result under the preregistration.

This experiment is closed:

- do not promote or integrate `slakh_f1_0.65.pth`;
- do not run governed or sealed evaluation for this route;
- do not retry timing shifts, program filters, thresholds, rank caps,
  fine-tuning, alternative decoders, or nearby checkpoints on these labels;
- no further GPU execution is required for this artifact and decoder;
- retain the aggregate report and log as negative evidence.

A successor must be a materially different, independently preregistered
architecture with license-verified training data. It must not be presented as
a continuation or tuning pass of this failed v1 route.
