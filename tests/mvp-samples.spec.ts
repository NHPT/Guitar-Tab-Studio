import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

interface ValidationEvent {
  onset: number
  offset: number
  string: 1 | 2 | 3 | 4 | 5 | 6
  fret: number
  technique: string
  confidence: number
}

interface ValidationRecord {
  track_id: string
  audio: string
  duration: number
  events: ValidationEvent[]
  provenance: {
    dataset: string
    license: string
    audio_sha256: string
  }
}

const repositoryRoot = process.cwd()
const manifestRoot = resolve(
  repositoryRoot,
  'apps/api/data/training/technique-mixture-demucs-v1',
)
const manifestPath = resolve(manifestRoot, 'manifest.jsonl')

function validationRecords(): ValidationRecord[] {
  const records = readFileSync(manifestPath, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line) as ValidationRecord)
  return ['AG-PT-set', 'Guitar-TECHS'].flatMap((dataset) =>
    records
      .filter(
        (record) =>
          record.provenance.dataset === dataset &&
          record.provenance.license === 'CC-BY-4.0' &&
          record.events.length > 0,
      )
      .slice(0, 6),
  )
}

function sampleProject(record: ValidationRecord, index: number) {
  const notes = record.events.slice(0, 4).map((event, noteIndex) => ({
    id: `mvp-${index}-note-${noteIndex}`,
    string: event.string,
    fret: event.fret,
    at: event.onset,
    notationAt: event.onset,
    duration: Math.max(0.08, event.offset - event.onset),
    technique: event.technique,
    confidence: event.confidence,
    positionConfidence: event.confidence,
    positionSource: 'source-score',
    techniqueConfidence: event.confidence,
    techniqueSource: 'source-score',
  }))
  const duration = Math.max(
    record.duration,
    ...notes.map((note) => note.at + note.duration),
  )
  return {
    schemaVersion: 1,
    id: `mvp-licensed-sample-${index + 1}`,
    title: `MVP 样本 ${String(index + 1).padStart(2, '0')}`,
    artist: record.provenance.dataset,
    source: {
      kind: 'upload',
      label: `${record.provenance.dataset} · CC BY 4.0`,
      filename: record.audio.split('/').at(-1),
    },
    bpm: 100,
    key: 'Unknown',
    duration,
    createdAt: '2026-12-08T00:00:00.000Z',
    analysisMode: 'inference',
    transcriptionModel: {
      name: 'mvp-validation-fixture',
      version: '1',
      kind: 'baseline',
    },
    tracks: [
      {
        id: `mvp-${index}-guitar`,
        name: '曲谱合成',
        role: 'guitar',
        color: '#0F766E',
        url: null,
        waveform: Array.from({ length: 64 }, (_, point) =>
          0.12 + ((point * 7 + index * 3) % 19) / 25,
        ),
        level: 0.8,
        available: true,
      },
    ],
    tab: {
      tuning: ['E4', 'B3', 'G3', 'D3', 'A2', 'E2'],
      capo: 0,
      timeSignature: [4, 4],
      measures: [
        {
          number: 1,
          start: 0,
          duration,
          chord: 'N.C.',
          beats: notes.map((note) => ({
            at: note.at,
            duration: note.duration,
            notes: [note],
          })),
        },
      ],
    },
    warnings: ['MVP validation fixture; manual review required.'],
  }
}

async function installPrintProbe(page: Page) {
  await page.addInitScript(() => {
    Object.defineProperty(window, 'print', {
      configurable: true,
      value: () => {
        const trackedWindow = window as typeof window & {
          __gtsPrintInvocations?: number
        }
        trackedWindow.__gtsPrintInvocations =
          (trackedWindow.__gtsPrintInvocations ?? 0) + 1
      },
    })
  })
}

test('completes the draft workflow for 12 licensed audio samples', async ({
  page,
}, testInfo) => {
  test.skip(testInfo.project.name !== 'desktop', 'desktop MVP sample matrix')
  test.setTimeout(120_000)
  const records = validationRecords()
  expect(records).toHaveLength(12)

  let activeProject = sampleProject(records[0], 0)
  let revisions: Array<Record<string, unknown>> = []

  for (const record of records) {
    const audioPath = resolve(manifestRoot, record.audio)
    expect(
      createHash('sha256')
        .update(readFileSync(audioPath))
        .digest('hex'),
    ).toBe(record.provenance.audio_sha256)
    expect(record.provenance.license).toBe('CC-BY-4.0')
  }

  await installPrintProbe(page)
  await page.route('**/api/projects/demo', (route) =>
    route.fulfill({ json: activeProject }),
  )
  await page.route('**/api/projects/*/revisions', async (route) => {
    if (route.request().method() === 'GET') {
      await route.fulfill({ json: { revisions } })
      return
    }
    const request = route.request().postDataJSON() as {
      project: typeof activeProject
      label: string
      kind: string
    }
    activeProject = request.project
    const revision = {
      schemaVersion: 1,
      id: `revision-${activeProject.id}-${revisions.length + 1}`,
      projectId: activeProject.id,
      createdAt: '2026-12-08T00:00:00.000Z',
      label: request.label,
      kind: request.kind,
      project: activeProject,
    }
    revisions = [revision, ...revisions]
    await route.fulfill({ status: 201, json: revision })
  })
  for (const [index, record] of records.entries()) {
    activeProject = sampleProject(record, index)
    revisions = []
    await page.goto('/')
    await expect(
      page.getByRole('heading', { name: activeProject.title }),
    ).toBeVisible()
    await expect(page.getByText('实验性初稿', { exact: true })).toBeVisible()

    await page.locator('.tab-glyph').first().click()
    const fret = page.getByLabel('品位', { exact: true })
    await fret.fill(String((Number(await fret.inputValue()) + 1) % 25))
    await expect(page.getByText('有未保存的谱面修改')).toBeVisible()
    await page.getByRole('button', { name: '保存修订' }).click()
    await expect(page.getByText('修订已保存')).toBeVisible()
    await expect(
      page.getByText('已含人工修订，仍未通过独立准确性验证', {
        exact: false,
      }),
    ).toBeVisible()

    await page.getByLabel('预备小节数').selectOption('0')
    await page.getByRole('button', { name: '播放', exact: true }).click()
    await expect(page.getByRole('button', { name: '暂停' })).toBeVisible()
    await expect
      .poll(() => page.locator('.time-readout').textContent())
      .not.toContain('0:00 /')
    await page.getByRole('button', { name: '暂停' }).click()

    await page.getByRole('button', { name: '打印或导出 PDF' }).click()
    await expect
      .poll(() =>
        page.evaluate(
          () =>
            (window as typeof window & { __gtsPrintInvocations?: number })
              .__gtsPrintInvocations ?? 0,
        ),
      )
      .toBe(1)
  }
})
