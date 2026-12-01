import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import test from 'node:test'
import {
  adjudicateSealedPhysicalReview,
  approveSealedReview,
  getSealedReview,
  listSealedReviews,
  reopenSealedReview,
  saveSealedReviewDraft,
  sealedEvaluationMediaPath,
  sealedEvaluationStatus,
  submitSealedPhysicalReview,
  verifySealedPhysicalReview,
} from './sealed-evaluation.js'

const IDS = {
  a: `blind-a-${'a'.repeat(24)}`,
  b: `blind-b-${'b'.repeat(24)}`,
  c: `blind-c-${'c'.repeat(24)}`,
} as const

function sha256(path: string): string {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

function source(blindId: string) {
  return {
    blind_id: blindId,
    source_url: 'https://example.test/source',
    rights_evidence_url: 'https://example.test/license',
    declared_license: 'CC BY 4.0',
    compliance_obligations: ['attribution'],
    duration_seconds: 60,
    reference_status: 'pending',
  }
}

function withSealedRoot(
  run: (root: string) => void | Promise<void>,
): Promise<void> {
  const root = mkdtempSync(resolve(tmpdir(), 'gts-sealed-review-'))
  const assets = resolve(root, 'assets', 'layer-a')
  mkdirSync(assets, { recursive: true })
  const audio = resolve(assets, `${IDS.a}.wav`)
  writeFileSync(audio, Buffer.from('audio'))
  const planPath = resolve(root, 'blind-intake-v3.private.json')
  writeFileSync(
    planPath,
    JSON.stringify({
      layers: {
        layer_a: [source(IDS.a)],
        layer_b: [source(IDS.b)],
        layer_c_queue: [source(IDS.c)],
      },
    }),
  )
  const acquisitionPath = resolve(root, 'blind-acquisition-v3.json')
  writeFileSync(
    acquisitionPath,
    JSON.stringify({
      complete: true,
      admitted_recordings: 0,
      private_plan: { sha256: sha256(planPath) },
      layer_a: {
        records: [
          {
            blind_id: IDS.a,
            path: `${IDS.a}.wav`,
            sha256: sha256(audio),
            bytes: 5,
            media: {
              duration_seconds: 60,
              sample_rate: 48_000,
              channels: 1,
              format: 'WAV',
              subtype: 'PCM_16',
            },
          },
        ],
      },
      layer_b: {
        records: [
          {
            blind_id: IDS.b,
            path: `${IDS.b}.mid`,
            sha256: 'd'.repeat(64),
            bytes: 100,
          },
        ],
      },
    }),
  )
  writeFileSync(
    resolve(root, 'blind-position-lattice-v1.private.json'),
    JSON.stringify({
      complete: true,
      reviewed_scores: 0,
      acquisition: { sha256: sha256(acquisitionPath) },
      scores: [
        {
          blind_id: IDS.b,
          source_asset_sha256: 'd'.repeat(64),
          tuning: [64, 59, 55, 50, 45, 40],
          capo: 0,
          maximum_physical_fret: 24,
          members: [
            {
              member_id: 'e'.repeat(64),
              event_count: 12,
              unplayable_event_count: 1,
            },
          ],
        },
      ],
    }),
  )

  return Promise.resolve(run(root)).finally(() => rmSync(root, { recursive: true }))
}

function writeReference(
  root: string,
  layer: 'a' | 'c',
  blindId: string,
): string {
  const relative = `references/layer-${layer}/${blindId}.json`
  const path = resolve(root, relative)
  mkdirSync(resolve(root, `references/layer-${layer}`), { recursive: true })
  writeFileSync(
    path,
    JSON.stringify({
      schema_version: 1,
      kind:
        layer === 'a'
          ? 'sealed-evaluation-layer-a-reference'
          : 'sealed-evaluation-layer-c-reference',
      blind_id: blindId,
      events:
        layer === 'a'
          ? [{ onset: 0.1, offset: 0.4, pitch: 64 }]
          : [{ onset: 0.1, offset: 0.4, string: 1, fret: 0 }],
    }),
  )
  return relative
}

test('loads isolated layer queues and verifies media hashes', async () => {
  await withSealedRoot((root) => {
    const status = sealedEvaluationStatus(root)
    assert.equal(status.layers.length, 3)
    assert.equal(status.reviewReady, false)
    assert.equal(listSealedReviews('a', root)[0].status, 'pending')
    assert.equal(
      sealedEvaluationMediaPath('a', IDS.a, root),
      resolve(root, 'assets', 'layer-a', `${IDS.a}.wav`),
    )
    assert.throws(
      () => sealedEvaluationMediaPath('b', IDS.b, root),
      /没有本地媒体/,
    )
  })
})

test('approves Layer A only with all checks and a bound reference', async () => {
  await withSealedRoot((root) => {
    const referencePath = writeReference(root, 'a', IDS.a)
    const checks = Object.fromEntries(
      getSealedReview('a', IDS.a, root).requiredChecks.map((check) => [
        check.id,
        true,
      ]),
    )
    const approved = approveSealedReview(
      'a',
      IDS.a,
      {
        expectedRevision: 0,
        checks,
        notes: 'rights and identity verified',
        referencePath,
      },
      'reviewer-a',
      root,
    )
    assert.equal(approved.review.status, 'approved')
    assert.equal(approved.review.reference_events, 1)
    const manifest = JSON.parse(
      readFileSync(resolve(root, 'reviewed-references-v1.private.json'), 'utf8'),
    )
    assert.equal(manifest.counts.layer_a, 1)
    assert.equal(manifest.layers.layer_a[0].blind_id, IDS.a)
    assert.throws(
      () =>
        saveSealedReviewDraft(
          'a',
          IDS.a,
          { expectedRevision: 1 },
          root,
        ),
      /不可修改/,
    )
  })
})

test('requires an exception resolution for unplayable Layer B events', async () => {
  await withSealedRoot((root) => {
    const checks = Object.fromEntries(
      getSealedReview('b', IDS.b, root).requiredChecks.map((check) => [
        check.id,
        true,
      ]),
    )
    assert.throws(
      () =>
        approveSealedReview(
          'b',
          IDS.b,
          { expectedRevision: 0, checks },
          'reviewer-a',
          root,
        ),
      /处理说明/,
    )
    const approved = approveSealedReview(
      'b',
      IDS.b,
      {
        expectedRevision: 0,
        checks,
        exceptionResolution: 'event excluded as outside standard tuning range',
      },
      'reviewer-a',
      root,
    )
    assert.equal(approved.review.status, 'approved')
    assert.equal(approved.summary.eventCount, 12)
    assert.equal(approved.summary.exceptionCount, 1)
  })
})

test('enforces three distinct actors for Layer C approval', async () => {
  await withSealedRoot((root) => {
    const referencePath = writeReference(root, 'c', IDS.c)
    const checks = Object.fromEntries(
      getSealedReview('c', IDS.c, root).requiredChecks.map((check) => [
        check.id,
        !check.locked,
      ]),
    )
    const submitted = submitSealedPhysicalReview(
      IDS.c,
      {
        expectedRevision: 0,
        checks,
        referencePath,
      },
      'reviewer-a',
      root,
    )
    assert.equal(submitted.review.status, 'submitted')
    assert.throws(
      () =>
        verifySealedPhysicalReview(
          IDS.c,
          submitted.review.revision,
          'reviewer-a',
          root,
        ),
      /不同审核者/,
    )
    const verified = verifySealedPhysicalReview(
      IDS.c,
      submitted.review.revision,
      'reviewer-b',
      root,
    )
    assert.equal(verified.review.status, 'verified')
    assert.throws(
      () =>
        adjudicateSealedPhysicalReview(
          IDS.c,
          verified.review.revision,
          'reviewer-b',
          root,
        ),
      /第三个审核者/,
    )
    const approved = adjudicateSealedPhysicalReview(
      IDS.c,
      verified.review.revision,
      'adjudicator',
      root,
    )
    assert.equal(approved.review.status, 'approved')
    const reopened = reopenSealedReview(
      'c',
      IDS.c,
      approved.review.revision,
      'evidence corrected',
      'adjudicator',
      root,
    )
    assert.equal(reopened.review.status, 'draft')
    assert.equal(reopened.review.checks.secondary_review, false)
    assert.equal(reopened.review.checks.adjudication, false)
  })
})
