import { expect, test } from '@playwright/test'

const ids = {
  a: `blind-a-${'a'.repeat(24)}`,
  b: `blind-b-${'b'.repeat(24)}`,
  c: `blind-c-${'c'.repeat(24)}`,
} as const

const owner = {
  id: 'owner-1',
  username: 'owner',
  displayName: 'Owner',
  role: 'owner',
  active: true,
  createdAt: '2026-11-23T00:00:00.000Z',
}

function summary(layer: keyof typeof ids) {
  return {
    blindId: ids[layer],
    layer,
    status: 'pending',
    revision: 0,
    completedChecks: 0,
    requiredChecks: layer === 'c' ? 8 : 5,
    eventCount: layer === 'b' ? 12 : 0,
    exceptionCount: 0,
    updatedAt: null,
  }
}

function reviewDocument(layer: keyof typeof ids) {
  const item = summary(layer)
  return {
    summary: item,
    review: {
      schema_version: 1,
      kind: 'sealed-evaluation-reference-review',
      blind_id: ids[layer],
      layer,
      revision: 0,
      status: 'pending',
      checks: { rights: false },
      notes: '',
      exception_resolution: '',
      reference_path: null,
      reference_sha256: null,
      reference_events: 0,
      rejection_reason: null,
      primary_review: null,
      secondary_review: null,
      approval: null,
      updated_at: null,
    },
    source: {
      sourceUrl: 'https://example.test/source',
      rightsEvidenceUrl: 'https://example.test/rights',
      declaredLicense: 'CC BY 4.0',
      complianceObligations: ['attribution'],
      durationSeconds: 30,
      mediaUrl: null,
      assetBytes: 1024,
      audio: null,
      tuning: layer === 'b' ? [64, 59, 55, 50, 45, 40] : null,
      capo: layer === 'b' ? 0 : null,
      maximumPhysicalFret: layer === 'b' ? 24 : null,
      members: layer === 'b' ? 1 : 0,
      events: layer === 'b' ? 12 : 0,
      unplayableEvents: 0,
    },
    requiredChecks: [
      { id: 'rights', label: '权利证据已核验', locked: false },
    ],
  }
}

test('switches sealed layers without requesting the previous layer identity', async ({
  page,
}) => {
  const detailRequests: Array<{ layer: string; blindId: string }> = []

  await page.route('**/api/admin/auth/session', (route) =>
    route.fulfill({
      json: { configured: true, authenticated: true, user: owner },
    }),
  )
  await page.route('**/api/admin/sealed-evaluation**', async (route) => {
    const url = new URL(route.request().url())
    if (url.pathname === '/api/admin/sealed-evaluation') {
      await route.fulfill({
        json: {
          available: true,
          artifacts: {
            planSha256: 'a'.repeat(64),
            acquisitionSha256: 'b'.repeat(64),
            latticeSha256: 'c'.repeat(64),
          },
          layers: [
            {
              id: 'a',
              label: '真实录音',
              total: 1,
              approved: 0,
              rejected: 0,
              inProgress: 0,
              pending: 1,
              required: 1,
              ready: false,
            },
            {
              id: 'b',
              label: '位置格点',
              total: 1,
              approved: 0,
              rejected: 0,
              inProgress: 0,
              pending: 1,
              required: 1,
              ready: false,
            },
            {
              id: 'c',
              label: '物理指法',
              total: 1,
              approved: 0,
              rejected: 0,
              inProgress: 0,
              pending: 1,
              required: 1,
              ready: false,
            },
          ],
          reviewReady: false,
          evaluation: null,
          admittedRecordings: 0,
        },
      })
      return
    }

    if (url.pathname === '/api/admin/sealed-evaluation/reviews') {
      const layer = url.searchParams.get('layer') as keyof typeof ids
      await new Promise((resolve) => setTimeout(resolve, 50))
      await route.fulfill({ json: { reviews: [summary(layer)] } })
      return
    }

    const match = url.pathname.match(
      /^\/api\/admin\/sealed-evaluation\/reviews\/([abc])\/([^/]+)$/,
    )
    if (!match) {
      await route.fallback()
      return
    }
    const layer = match[1] as keyof typeof ids
    const blindId = decodeURIComponent(match[2])
    detailRequests.push({ layer, blindId })
    await route.fulfill({ json: reviewDocument(layer) })
  })

  await page.goto('/admin/sealed-evaluation')
  await expect(page.getByRole('heading', { name: '盲测审核' })).toBeVisible()
  await expect(page.getByText('Layer A · 真实录音')).toBeVisible()
  await expect
    .poll(() =>
      detailRequests.some(
        (request) => request.layer === 'a' && request.blindId === ids.a,
      ),
    )
    .toBe(true)

  const layerButtons = page.locator('.sealed-review-overview button')
  await layerButtons.nth(1).click()
  await expect(page.getByText('Layer B · 位置格点')).toBeVisible()
  await expect
    .poll(() =>
      detailRequests.some(
        (request) => request.layer === 'b' && request.blindId === ids.b,
      ),
    )
    .toBe(true)
  await layerButtons.nth(2).click()
  await expect(page.getByText('Layer C · 物理指法')).toBeVisible()
  await expect
    .poll(() =>
      detailRequests.some(
        (request) => request.layer === 'c' && request.blindId === ids.c,
      ),
    )
    .toBe(true)

  expect(detailRequests.length).toBeGreaterThanOrEqual(3)
  for (const request of detailRequests) {
    expect(request.blindId).toBe(ids[request.layer as keyof typeof ids])
  }
})
