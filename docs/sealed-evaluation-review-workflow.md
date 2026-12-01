# Sealed evaluation review workflow

Status: implemented. The workflow is fail-closed and stores all review state
inside the ignored sealed-evaluation data directory. Source code, schemas and
tests are tracked; private selections, media, references, predictions and
per-item review records are not.

## Entry point

Open `/admin/sealed-evaluation` with an authenticated management account.

The workspace has three independent queues:

- Layer A: 100 real-audio items with independently reviewed onset/pitch
  references;
- Layer B: 100 public-score position lattices;
- Layer C: at least 20 recordings with observed physical string/fret truth.

Every write uses an expected revision. A stale browser cannot overwrite a
newer review. Approved or rejected items are immutable until explicitly
reopened.

## Layer checks

### Layer A

All five checks are required:

1. item-level rights evidence;
2. real-guitar content and usable regions;
3. work, recording and lineage identity;
4. independent onset/pitch reference;
5. prior-data isolation.

The reviewer must bind a reference file under `references/layer-a/`.

```json
{
  "schema_version": 1,
  "kind": "sealed-evaluation-layer-a-reference",
  "blind_id": "blind-a-...",
  "events": [
    {
      "onset": 0.125,
      "offset": 0.42,
      "pitch": 64
    }
  ]
}
```

Events must be onset-sorted. MIDI pitch is 0-127. Repeated attacks remain
separate events.

### Layer B

The reviewer checks rights, score identity/edition, tuning/capo,
transposition, the playable-position lattice and every unplayable exception.
If a score has machine-generated events with no valid standard-tuning
position, approval requires an explicit exception-resolution note.

The lattice remains set-valued. Approval never claims that one position was
the performer's observed fingering.

### Layer C

Layer C uses a mandatory three-actor state machine:

1. a primary reviewer completes the checks and submits;
2. a different reviewer performs independent verification;
3. a third actor with adjudication permission approves the final reference.

The reference file is stored under `references/layer-c/`.

```json
{
  "schema_version": 1,
  "kind": "sealed-evaluation-layer-c-reference",
  "blind_id": "blind-c-...",
  "events": [
    {
      "onset": 0.125,
      "offset": 0.42,
      "string": 1,
      "fret": 0,
      "pitch": 64
    }
  ]
}
```

`fret` is the absolute physical fret. Capo remains separate metadata.

## Approved-reference manifest

Every review transition atomically regenerates
`reviewed-references-v1.private.json`. Each approved entry binds:

- review file path and SHA-256;
- canonical review-content SHA-256;
- reference file path, SHA-256 and event count where applicable;
- the committed private-plan, acquisition and lattice hashes.

The manifest is complete only at 100 Layer A, 100 Layer B and at least 20
Layer C approvals. Completion alone does not admit data or pass the model
gate.

## Prediction manifest

`services/sealed_gate/layered_evaluator.py` accepts one private prediction
manifest.

```json
{
  "schema_version": 1,
  "kind": "sealed-evaluation-layered-predictions",
  "model_version": "candidate-v1",
  "items": [
    {
      "blind_id": "blind-a-...",
      "layer": "a",
      "events": [
        {
          "onset": 0.13,
          "pitch": 64
        }
      ]
    },
    {
      "blind_id": "blind-b-...",
      "layer": "b",
      "events": [
        {
          "event_id": "<member_id>:<event_index>",
          "pitch": 64,
          "string": 1,
          "fret": 0
        }
      ]
    },
    {
      "blind_id": "blind-c-...",
      "layer": "c",
      "events": [
        {
          "onset": 0.13,
          "pitch": 64,
          "string": 1,
          "fret": 0
        }
      ]
    }
  ]
}
```

Predictions for identities absent from the approved-reference manifest are
rejected. Layer B event IDs are deterministically derived from the committed
MIDI member hash and zero-based event index.

## Metrics and gate

The evaluator reports aggregate metrics only:

| Layer | Metrics | Gate |
|---|---|---|
| A | onset F1, pitch F1, repeated-note recall | 0.80 / 0.80 / 0.85 |
| B | set-valued position F1, event coverage | 0.75 / 0.95 |
| C | exact TAB F1, repeated-note recall | 0.75 / 0.85 |

Onset matching uses a 50 ms evaluation tolerance. Human reference precision
still targets 20 ms or better.

Run:

```bash
PYTHONPATH="services/worker:services/sealed_gate" .venv/bin/python \
  services/sealed_gate/layered_evaluator.py \
  --reviews \
  apps/api/data/training/sealed-evaluation-v1/reviewed-references-v1.private.json \
  --predictions \
  apps/api/data/training/sealed-evaluation-v1/layered-predictions-v1.private.json \
  --output \
  apps/api/data/training/sealed-evaluation-v1/layered-evaluation-v1.report.json \
  --commitment \
  apps/api/data/training/sealed-evaluation-v1/layered-evaluation-v1.commitment.json \
  --require-complete \
  --require-pass
```

The report and public commitment contain aggregate counts and metrics. They do
not contain blind IDs or per-item failures. `admitted_recordings` remains zero
unless all coverage and metric checks pass.
