# Slakh-only MT3 candidate completion v1 preregistration

Status: frozen before quality evaluation.

Runtime revision: `fast-r2`. The initial Python 3.12 resource-only execution
was stopped before completion because throughput was inadequate. No quality
labels or quality metrics were joined or observed. This revision supersedes
that incomplete runtime attempt.

## Question

Can the license-traceable Slakh-only MT3 baseline recover missing reference
pitches inside existing production onset groups with sufficient precision,
without changing onset creation or any downstream component?

This experiment is a candidate-completion audit, not a general transcription
benchmark and not a model promotion run.

## Frozen artifact

- Repository: `gudgud1014/MR-MT3`
- File: `slakh_f1_0.65.pth`
- Size: `183637952` bytes
- SHA-256:
  `a9fc728af2b7e72aa0517c1fe2f4dddb3f01211e7a2da467277593733d6f080b`
- Architecture: MT3 baseline trained from scratch
- Training recipe: `config_slakh_f1_0.65`, `MT3Net`, `Slakh`
- Code declaration: MIT
- Model repository declaration: MIT
- Training dataset declaration: Slakh2100-redux, CC BY 4.0

This artifact must not be called an MR-MT3 memory-retaining checkpoint.
`mt3.pth` and every `continual/` checkpoint are explicitly excluded.

## Runtime contract

- Python: 3.12
- `mt3-infer`: 0.2.0
- `torch`: 2.7.1
- `torchaudio`: 2.7.1
- `torchvision`: 0.22.1
- `transformers`: 5.13.1
- Input: mono, 16 kHz
- Loader: `torch.load(..., weights_only=True)`
- Adapter: `mt3_infer.adapters.mr_mt3.MRMT3Adapter`
- Device: CUDA only for the formal run
- Inference segment batch size: `16`
- Inference precision: FP16 automatic mixed precision
- Decoder KV cache: enabled
- TF32: enabled for remaining float32 matrix operations
- cuDNN benchmark: enabled
- PyTorch deterministic algorithms: disabled
- Empirical determinism: repeated pilot event digests must be identical
- Operating system: not frozen; Windows or Linux CUDA is allowed

Loading must fail closed if the checkpoint requires unrestricted pickle
deserialization, has non-Tensor state entries, or produces missing or
unexpected model keys.

## Protected data boundary

The quality audit may read only the unchanged 268-track formal-v3
training-internal calibration partition and the production candidate caches
already used by the Basic Pitch raw activation audit.

It must reject:

- governed validation or candidate reports;
- any test split;
- sealed evaluation assets;
- review queues or pending human annotations;
- quarantined records;
- duplicate track or audio identities;
- missing, malformed, or identity-mismatched candidate caches.

No track identifier, audio path, filename, or per-track metric may be written
to the aggregate report.

## Frozen frontend and matching

The production frontend remains unchanged:

- onset threshold: `0.35`
- frame threshold: `0.25`
- minimum note length: `70 ms`
- existing candidate-group tolerance: `45 ms`
- reference match tolerance: `50 ms`
- evaluated MIDI range: `40–88`

MT3 output must not create a new onset group. A predicted note is eligible only
when its onset maps to one existing production group within `45 ms`. A pitch
already present in that group is ignored. Duplicate predictions for the same
group and MIDI pitch collapse to one item.

The primary view accepts all non-drum pitched notes in range because the
Slakh-only baseline can leak instrument identities. Program labels may be
reported as aggregate diagnostics, but no program allowlist, timing shift,
velocity threshold, source-specific rule, or alternative decoder may be chosen
after observing labels.

## Labels and metrics

Every absent in-range pitch in every existing candidate group is an evaluation
item:

- positive: a reference event with the same MIDI pitch matches the group
  within `50 ms`;
- negative: the pitch is absent from the matched reference events.

The report must include aggregate:

- tracks, candidate groups, positive items, and negative items;
- predicted items, true positives, false positives, and false negatives;
- precision, recall, and F1;
- predicted-item count by MIDI pitch;
- decoded program-family counts;
- inference failures and elapsed time.

No threshold grid or rank-cap grid exists because the decoded MT3 event is a
binary proposal under this contract.

## Resource pilot

Before quality labels are joined, run full-track inference on 12 calibration
records selected by ascending SHA-256 of the protected audio identity.
The pilot may inspect only duration, inference completion, deterministic event
digest, peak device memory, and elapsed time.

The full audit is allowed only when:

- all 12 tracks complete without fallback;
- repeated inference produces identical event digests;
- no unrestricted checkpoint load is required;
- projected 268-track runtime is at most 8 GPU hours;
- projected peak memory fits the assigned executor with at least 20% headroom.

The pilot is not a quality sample and must not calculate precision or recall.
Failure closes this runtime configuration; it does not authorize CPU or MPS
fallback.

## Quality gate

The route passes the training-only audit only when both hold:

- precision `>= 0.75`
- recall `>= 0.10`

Passing authorizes a new governed-evaluation preregistration only. It does not
authorize model promotion, product integration, commercial distribution, or
changing the default Worker backend.

Failure closes this artifact and decoder combination. It does not authorize
timing shifts, program filters, thresholding, fine-tuning, alternative
checkpoint selection, or a nearby retry on governed data.
