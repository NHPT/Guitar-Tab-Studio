import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
} from 'node:fs'
import { dirname, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const repositoryRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const sourceRoot = resolve(
  repositoryRoot,
  process.env.GTS_PLAYWRIGHT_FIXTURE_ROOT ?? 'apps/api/data',
)
const runtimeRoot = resolve(
  repositoryRoot,
  'apps/api/.cache/playwright-api-runtime',
)
const projectIds = [
  '1abfa729-5c72-4784-a5c1-ebd18b6301a0',
  '228e3288-429f-49c6-924e-fda060e366be',
  '6aa34f79-343c-48b9-b8d8-76029f6e3f8c',
  '6f579959-aebf-4d01-96c0-80de5a1eb8b7',
  'a1028519-3b28-4160-bbdb-d0f94871b2ee',
  'c2442ea5-5a8c-4e64-94b4-509b20fb3b8c',
]
const builtinMediaRoot = resolve(repositoryRoot, 'apps/api/assets')
const fallbackMediaByRole = {
  vocals: resolve(builtinMediaRoot, 'internationale-vocals.m4a'),
  guitar: resolve(builtinMediaRoot, 'internationale-guitar.m4a'),
  bass: resolve(builtinMediaRoot, 'internationale-bass.m4a'),
  drums: resolve(builtinMediaRoot, 'internationale-drums.m4a'),
  piano: resolve(builtinMediaRoot, 'internationale-piano.m4a'),
  other: resolve(builtinMediaRoot, 'internationale-other.m4a'),
}

rmSync(runtimeRoot, { force: true, recursive: true })

const runtimeProjectRoot = resolve(runtimeRoot, 'state/projects')
const runtimeJobRoot = resolve(runtimeRoot, 'jobs')
mkdirSync(runtimeProjectRoot, { recursive: true })
mkdirSync(runtimeJobRoot, { recursive: true })

const jobMedia = new Map()
let preparedProjectCount = 0
for (const projectId of projectIds) {
  const source = resolve(sourceRoot, 'state/projects', `${projectId}.json`)
  if (!existsSync(source)) continue
  const project = JSON.parse(readFileSync(source, 'utf8'))
  if (project.id !== projectId) {
    throw new Error(`Playwright project fixture ID mismatch: ${projectId}`)
  }
  copyFileSync(source, resolve(runtimeProjectRoot, `${projectId}.json`))
  preparedProjectCount += 1
  for (const track of project.tracks ?? []) {
    const match = track.url?.match(
      /^\/media\/jobs\/([^/]+)\/media\/([^?]+)(?:\?.*)?$/u,
    )
    if (!match) continue
    const [, jobId, filename] = match
    const filenames = jobMedia.get(jobId) ?? new Set()
    filenames.add(filename)
    jobMedia.set(jobId, filenames)
  }
}

for (const [jobId, filenames] of [...jobMedia.entries()].sort()) {
  const source = resolve(sourceRoot, 'jobs', jobId)
  const target = resolve(runtimeJobRoot, jobId)
  if (existsSync(source)) {
    symlinkSync(relative(dirname(target), source), target, 'dir')
    continue
  }

  const mediaRoot = resolve(target, 'media')
  mkdirSync(mediaRoot, { recursive: true })
  for (const filename of [...filenames].sort()) {
    const role = Object.keys(fallbackMediaByRole).find((candidate) =>
      filename.startsWith(candidate),
    ) ?? 'other'
    const fallback = fallbackMediaByRole[role]
    symlinkSync(relative(mediaRoot, fallback), resolve(mediaRoot, filename))
  }
}

console.log(
  `Prepared ${preparedProjectCount} Playwright projects and ${jobMedia.size} media jobs.`,
)
