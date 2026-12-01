import { createHash, randomUUID } from 'node:crypto'
import {
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  writeFileSync,
} from 'node:fs'
import { basename, dirname, relative, resolve } from 'node:path'
import { runtimeDataRoot } from './runtime.js'

const SCHEMA_VERSION = 1
const REVIEW_KIND = 'sealed-evaluation-reference-review'
const REVIEW_MANIFEST_KIND = 'sealed-evaluation-reviewed-references'
const BLIND_ID_PATTERN = /^blind-([abc])-[0-9a-f]{24}$/
const REVIEWER_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/
const SHA256_PATTERN = /^[0-9a-f]{64}$/
const ARTIFACTS = {
  plan: 'blind-intake-v3.private.json',
  acquisition: 'blind-acquisition-v3.json',
  lattice: 'blind-position-lattice-v1.private.json',
  reviewManifest: 'reviewed-references-v1.private.json',
  evaluationReport: 'layered-evaluation-v1.report.json',
} as const

export type SealedEvaluationLayer = 'a' | 'b' | 'c'
export type SealedReviewStatus =
  | 'pending'
  | 'draft'
  | 'submitted'
  | 'verified'
  | 'approved'
  | 'rejected'

interface IntakeRecord {
  blind_id: string
  source_url: string
  rights_evidence_url: string
  declared_license: string
  compliance_obligations: string[]
  duration_seconds?: number
  reference_status: string
}

interface AcquisitionRecord {
  blind_id: string
  path: string
  sha256: string
  bytes: number
  media?: {
    duration_seconds: number
    sample_rate: number
    channels: number
    format: string
    subtype: string
  }
}

interface LatticeScore {
  blind_id: string
  source_asset_sha256: string
  tuning: number[]
  capo: number
  maximum_physical_fret: number
  members: Array<{
    member_id: string
    event_count: number
    unplayable_event_count: number
  }>
}

interface SealedArtifacts {
  planPath: string
  acquisitionPath: string
  latticePath: string
  planSha256: string
  acquisitionSha256: string
  latticeSha256: string
  plan: {
    layers: {
      layer_a: IntakeRecord[]
      layer_b: IntakeRecord[]
      layer_c_queue: IntakeRecord[]
    }
  }
  acquisition: {
    complete: boolean
    layer_a: { records: AcquisitionRecord[] }
    layer_b: { records: AcquisitionRecord[] }
    admitted_recordings: number
    private_plan: { sha256: string }
  }
  lattice: {
    complete: boolean
    scores: LatticeScore[]
    reviewed_scores: number
    acquisition: { sha256: string }
  }
}

export interface SealedReviewChecks {
  [key: string]: boolean
}

interface ReviewActor {
  reviewer_alias: string
  reviewed_at: string
  content_sha256: string
}

interface ReviewHistoryEntry {
  status: SealedReviewStatus
  actor_alias: string
  at: string
  reason: string
  content_sha256: string
}

export interface SealedReferenceReview {
  schema_version: 1
  kind: typeof REVIEW_KIND
  blind_id: string
  layer: SealedEvaluationLayer
  revision: number
  status: SealedReviewStatus
  checks: SealedReviewChecks
  notes: string
  exception_resolution: string
  reference_path: string | null
  reference_sha256: string | null
  reference_events: number
  rejection_reason: string | null
  primary_review: ReviewActor | null
  secondary_review: ReviewActor | null
  approval: ReviewActor | null
  updated_at: string | null
  history: ReviewHistoryEntry[]
}

export interface SealedReviewSummary {
  blindId: string
  layer: SealedEvaluationLayer
  status: SealedReviewStatus
  revision: number
  completedChecks: number
  requiredChecks: number
  eventCount: number
  exceptionCount: number
  updatedAt: string | null
}

export interface SealedReviewDocument {
  summary: SealedReviewSummary
  review: SealedReferenceReview
  source: {
    sourceUrl: string
    rightsEvidenceUrl: string
    declaredLicense: string
    complianceObligations: string[]
    durationSeconds: number | null
    mediaUrl: string | null
    assetBytes: number | null
    audio: AcquisitionRecord['media'] | null
    tuning: number[] | null
    capo: number | null
    maximumPhysicalFret: number | null
    members: number
    events: number
    unplayableEvents: number
  }
  requiredChecks: Array<{
    id: string
    label: string
    locked: boolean
  }>
}

export interface SealedReviewDraft {
  expectedRevision?: unknown
  checks?: unknown
  notes?: unknown
  exceptionResolution?: unknown
  referencePath?: unknown
}

export class SealedEvaluationError extends Error {
  constructor(
    message: string,
    readonly statusCode = 400,
  ) {
    super(message)
  }
}

const CHECKS: Record<
  SealedEvaluationLayer,
  Array<{ id: string; label: string; locked?: boolean }>
> = {
  a: [
    { id: 'rights', label: '逐项权利证据已核验' },
    { id: 'content', label: '真实吉他内容与可用区间已核验' },
    { id: 'identity', label: '作品、录音与谱系身份已核验' },
    { id: 'reference', label: '起音与音高参考已独立复核' },
    { id: 'isolation', label: '先验数据隔离检查已通过' },
  ],
  b: [
    { id: 'rights', label: '乐谱权利证据已核验' },
    { id: 'score_identity', label: '作品、版本与编配身份已核验' },
    { id: 'tuning_capo', label: '调弦、变调夹与移调已核验' },
    { id: 'lattice', label: '可演奏位置集合已复核' },
    { id: 'exceptions', label: '不可演奏事件已处理' },
  ],
  c: [
    { id: 'rights', label: '表演与录音权利已核验' },
    { id: 'content', label: '证据画面与音频同步已核验' },
    { id: 'identity', label: '作品、录音与谱系身份已核验' },
    { id: 'physical_evidence', label: '真实弦品证据清晰可判定' },
    { id: 'annotation', label: '绝对物理品位标注已完成' },
    { id: 'secondary_review', label: '独立二审已完成', locked: true },
    { id: 'adjudication', label: '争议裁决已完成', locked: true },
    { id: 'isolation', label: '先验数据隔离检查已通过' },
  ],
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function canonicalJson(value: unknown): string {
  if (
    value === null ||
    typeof value === 'boolean' ||
    typeof value === 'string'
  ) {
    return JSON.stringify(value)
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new SealedEvaluationError('审核内容包含无效数字')
    }
    return JSON.stringify(value)
  }
  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(',')}]`
  }
  if (isRecord(value)) {
    return `{${Object.keys(value)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${canonicalJson(value[key])}`)
      .join(',')}}`
  }
  throw new SealedEvaluationError('审核内容包含不支持的值')
}

function sha256File(path: string): string {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

function contentDigest(review: SealedReferenceReview): string {
  const {
    revision: _revision,
    status: _status,
    updated_at: _updatedAt,
    history: _history,
    primary_review: _primaryReview,
    secondary_review: _secondaryReview,
    approval: _approval,
    ...content
  } = review
  return createHash('sha256')
    .update(canonicalJson(content), 'utf8')
    .digest('hex')
}

function readJson(path: string, label: string): Record<string, unknown> {
  if (!existsSync(path) || lstatSync(path).isSymbolicLink()) {
    throw new SealedEvaluationError(`${label}不存在`, 503)
  }
  try {
    const value = JSON.parse(readFileSync(path, 'utf8')) as unknown
    if (!isRecord(value)) throw new Error('not an object')
    return value
  } catch {
    throw new SealedEvaluationError(`${label}无法读取`, 503)
  }
}

function artifactPath(root: string, name: string): string {
  const path = resolve(root, name)
  if (dirname(path) !== resolve(root)) {
    throw new SealedEvaluationError('封存制品路径无效', 500)
  }
  return path
}

function loadArtifacts(root: string): SealedArtifacts {
  const planPath = artifactPath(root, ARTIFACTS.plan)
  const acquisitionPath = artifactPath(root, ARTIFACTS.acquisition)
  const latticePath = artifactPath(root, ARTIFACTS.lattice)
  const plan = readJson(planPath, '盲选清单') as SealedArtifacts['plan']
  const acquisition = readJson(
    acquisitionPath,
    '采集清单',
  ) as SealedArtifacts['acquisition']
  const lattice = readJson(latticePath, '位置格点') as SealedArtifacts['lattice']
  const planSha256 = sha256File(planPath)
  const acquisitionSha256 = sha256File(acquisitionPath)
  const latticeSha256 = sha256File(latticePath)
  if (
    !isRecord(plan.layers) ||
    !Array.isArray(plan.layers.layer_a) ||
    !Array.isArray(plan.layers.layer_b) ||
    !Array.isArray(plan.layers.layer_c_queue)
  ) {
    throw new SealedEvaluationError('盲选清单格式无效', 503)
  }
  if (
    !acquisition.complete ||
    acquisition.private_plan?.sha256 !== planSha256 ||
    !Array.isArray(acquisition.layer_a?.records) ||
    !Array.isArray(acquisition.layer_b?.records)
  ) {
    throw new SealedEvaluationError('采集清单未完成或哈希链无效', 503)
  }
  if (
    !lattice.complete ||
    lattice.acquisition?.sha256 !== acquisitionSha256 ||
    !Array.isArray(lattice.scores)
  ) {
    throw new SealedEvaluationError('位置格点未完成或哈希链无效', 503)
  }
  return {
    planPath,
    acquisitionPath,
    latticePath,
    planSha256,
    acquisitionSha256,
    latticeSha256,
    plan,
    acquisition,
    lattice,
  }
}

export function defaultSealedEvaluationRoot(): string {
  return resolve(runtimeDataRoot(), 'training', 'sealed-evaluation-v1')
}

function normalizeLayer(value: unknown): SealedEvaluationLayer {
  if (value === 'a' || value === 'b' || value === 'c') return value
  throw new SealedEvaluationError('审核层无效')
}

function normalizeBlindId(
  value: unknown,
  layer: SealedEvaluationLayer,
): string {
  const blindId = typeof value === 'string' ? value : ''
  const match = BLIND_ID_PATTERN.exec(blindId)
  if (!match || match[1] !== layer) {
    throw new SealedEvaluationError('盲测条目标识无效')
  }
  return blindId
}

function sourceRecords(
  layer: SealedEvaluationLayer,
  artifacts: SealedArtifacts,
): IntakeRecord[] {
  if (layer === 'a') return artifacts.plan.layers.layer_a
  if (layer === 'b') return artifacts.plan.layers.layer_b
  return artifacts.plan.layers.layer_c_queue
}

function sourceRecord(
  layer: SealedEvaluationLayer,
  blindId: string,
  artifacts: SealedArtifacts,
): IntakeRecord {
  const record = sourceRecords(layer, artifacts).find(
    (candidate) => candidate.blind_id === blindId,
  )
  if (!record) throw new SealedEvaluationError('盲测条目不存在', 404)
  return record
}

function reviewDirectory(
  root: string,
  layer: SealedEvaluationLayer,
): string {
  return resolve(root, 'reviews', `layer-${layer}`)
}

function reviewPath(
  root: string,
  layer: SealedEvaluationLayer,
  blindId: string,
): string {
  const directory = reviewDirectory(root, layer)
  const path = resolve(directory, `${blindId}.json`)
  if (dirname(path) !== directory) {
    throw new SealedEvaluationError('审核记录路径无效')
  }
  return path
}

function emptyChecks(layer: SealedEvaluationLayer): SealedReviewChecks {
  return Object.fromEntries(CHECKS[layer].map((check) => [check.id, false]))
}

function emptyReview(
  layer: SealedEvaluationLayer,
  blindId: string,
): SealedReferenceReview {
  return {
    schema_version: SCHEMA_VERSION,
    kind: REVIEW_KIND,
    blind_id: blindId,
    layer,
    revision: 0,
    status: 'pending',
    checks: emptyChecks(layer),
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
    history: [],
  }
}

function validateActor(value: unknown): string {
  const actor = typeof value === 'string' ? value.trim() : ''
  if (!REVIEWER_PATTERN.test(actor)) {
    throw new SealedEvaluationError('审核者标识无效')
  }
  return actor
}

function validateReview(
  value: unknown,
  layer: SealedEvaluationLayer,
  blindId: string,
): SealedReferenceReview {
  if (
    !isRecord(value) ||
    value.schema_version !== SCHEMA_VERSION ||
    value.kind !== REVIEW_KIND ||
    value.layer !== layer ||
    value.blind_id !== blindId
  ) {
    throw new SealedEvaluationError('审核记录格式无效', 500)
  }
  if (
    !Number.isInteger(value.revision) ||
    (value.revision as number) < 0 ||
    ![
      'pending',
      'draft',
      'submitted',
      'verified',
      'approved',
      'rejected',
    ].includes(String(value.status))
  ) {
    throw new SealedEvaluationError('审核记录状态无效', 500)
  }
  if (!isRecord(value.checks)) {
    throw new SealedEvaluationError('审核检查项无效', 500)
  }
  const checks = value.checks
  const expectedChecks = CHECKS[layer].map((check) => check.id)
  if (
    Object.keys(checks).sort().join(',') !==
      [...expectedChecks].sort().join(',') ||
    expectedChecks.some((key) => typeof checks[key] !== 'boolean')
  ) {
    throw new SealedEvaluationError('审核检查项无效', 500)
  }
  if (
    typeof value.notes !== 'string' ||
    typeof value.exception_resolution !== 'string' ||
    !Array.isArray(value.history)
  ) {
    throw new SealedEvaluationError('审核记录内容无效', 500)
  }
  return value as unknown as SealedReferenceReview
}

function readReview(
  root: string,
  layer: SealedEvaluationLayer,
  blindId: string,
): SealedReferenceReview {
  const path = reviewPath(root, layer, blindId)
  if (!existsSync(path)) return emptyReview(layer, blindId)
  if (lstatSync(path).isSymbolicLink()) {
    throw new SealedEvaluationError('审核记录不能是符号链接', 500)
  }
  try {
    return validateReview(
      JSON.parse(readFileSync(path, 'utf8')),
      layer,
      blindId,
    )
  } catch (error) {
    if (error instanceof SealedEvaluationError) throw error
    throw new SealedEvaluationError('审核记录无法读取', 500)
  }
}

function writeReview(
  root: string,
  review: SealedReferenceReview,
): void {
  const directory = reviewDirectory(root, review.layer)
  mkdirSync(directory, { recursive: true, mode: 0o700 })
  const path = reviewPath(root, review.layer, review.blind_id)
  const temporary = resolve(
    directory,
    `.${review.blind_id}.${process.pid}.${randomUUID()}.tmp`,
  )
  writeFileSync(temporary, `${JSON.stringify(review, null, 2)}\n`, {
    encoding: 'utf8',
    mode: 0o600,
  })
  renameSync(temporary, path)
}

function normalizeChecks(
  value: unknown,
  layer: SealedEvaluationLayer,
  current: SealedReviewChecks,
): SealedReviewChecks {
  if (value === undefined) return { ...current }
  if (!isRecord(value)) {
    throw new SealedEvaluationError('审核检查项无效')
  }
  const checks = emptyChecks(layer)
  for (const check of CHECKS[layer]) {
    if (check.locked) {
      checks[check.id] = current[check.id]
      continue
    }
    if (typeof value[check.id] !== 'boolean') {
      throw new SealedEvaluationError(`检查项 ${check.id} 必须是布尔值`)
    }
    checks[check.id] = value[check.id] as boolean
  }
  return checks
}

function normalizeText(
  value: unknown,
  current: string,
  label: string,
): string {
  if (value === undefined) return current
  if (typeof value !== 'string' || value.length > 4000) {
    throw new SealedEvaluationError(`${label}不能超过 4000 个字符`)
  }
  return value.trim()
}

function referencePath(
  root: string,
  layer: SealedEvaluationLayer,
  value: unknown,
  current: string | null,
): string | null {
  if (value === undefined) return current
  if (value === null || value === '') return null
  if (typeof value !== 'string' || value.length > 256) {
    throw new SealedEvaluationError('参考文件路径无效')
  }
  const normalized = value.replaceAll('\\', '/').replace(/^\.\/+/, '')
  if (
    normalized.startsWith('/') ||
    normalized.includes('../') ||
    !normalized.startsWith(`references/layer-${layer}/`) ||
    basename(normalized) !== normalized.split('/').at(-1)
  ) {
    throw new SealedEvaluationError(
      `参考文件必须位于 references/layer-${layer}`,
    )
  }
  return normalized
}

function validateReferenceArtifact(
  root: string,
  layer: SealedEvaluationLayer,
  blindId: string,
  reference: string | null,
): { sha256: string | null; events: number } {
  if (!reference) return { sha256: null, events: 0 }
  const path = resolve(root, reference)
  if (!existsSync(path) || lstatSync(path).isSymbolicLink()) {
    throw new SealedEvaluationError('参考文件不存在')
  }
  const realRoot = realpathSync(root)
  const realPath = realpathSync(path)
  const relativePath = relative(realRoot, realPath)
  if (
    relativePath.startsWith('..') ||
    relativePath === '' ||
    relativePath.startsWith('/')
  ) {
    throw new SealedEvaluationError('参考文件越出封存目录')
  }
  const document = readJson(path, '参考文件')
  const expectedKind =
    layer === 'a'
      ? 'sealed-evaluation-layer-a-reference'
      : 'sealed-evaluation-layer-c-reference'
  if (
    (layer !== 'a' && layer !== 'c') ||
    document.schema_version !== SCHEMA_VERSION ||
    document.kind !== expectedKind ||
    document.blind_id !== blindId ||
    !Array.isArray(document.events) ||
    document.events.length === 0 ||
    document.events.length > 500_000
  ) {
    throw new SealedEvaluationError('参考文件格式或条目标识无效')
  }
  let previousOnset = -1
  for (const [index, value] of document.events.entries()) {
    if (!isRecord(value)) {
      throw new SealedEvaluationError(`参考文件第 ${index + 1} 个事件无效`)
    }
    const onset = value.onset
    if (
      typeof onset !== 'number' ||
      !Number.isFinite(onset) ||
      onset < previousOnset ||
      onset < 0
    ) {
      throw new SealedEvaluationError(`参考文件第 ${index + 1} 个起音无效`)
    }
    previousOnset = onset
    if (layer === 'a') {
      if (
        !Number.isInteger(value.pitch) ||
        (value.pitch as number) < 0 ||
        (value.pitch as number) > 127
      ) {
        throw new SealedEvaluationError(`参考文件第 ${index + 1} 个音高无效`)
      }
    } else if (
      !Number.isInteger(value.string) ||
      (value.string as number) < 1 ||
      (value.string as number) > 6 ||
      !Number.isInteger(value.fret) ||
      (value.fret as number) < 0 ||
      (value.fret as number) > 24 ||
      typeof value.offset !== 'number' ||
      !Number.isFinite(value.offset) ||
      value.offset <= onset
    ) {
      throw new SealedEvaluationError(`参考文件第 ${index + 1} 个弦品事件无效`)
    }
  }
  return {
    sha256: sha256File(path),
    events: document.events.length,
  }
}

function sourceDetail(
  layer: SealedEvaluationLayer,
  blindId: string,
  artifacts: SealedArtifacts,
): SealedReviewDocument['source'] {
  const source = sourceRecord(layer, blindId, artifacts)
  const acquisition =
    layer === 'a'
      ? artifacts.acquisition.layer_a.records.find(
          (record) => record.blind_id === blindId,
        )
      : layer === 'b'
        ? artifacts.acquisition.layer_b.records.find(
            (record) => record.blind_id === blindId,
          )
        : undefined
  const lattice =
    layer === 'b'
      ? artifacts.lattice.scores.find((score) => score.blind_id === blindId)
      : undefined
  const events =
    lattice?.members.reduce((total, member) => total + member.event_count, 0) ??
    0
  const unplayableEvents =
    lattice?.members.reduce(
      (total, member) => total + member.unplayable_event_count,
      0,
    ) ?? 0
  return {
    sourceUrl: source.source_url,
    rightsEvidenceUrl: source.rights_evidence_url,
    declaredLicense: source.declared_license,
    complianceObligations: [...source.compliance_obligations],
    durationSeconds: source.duration_seconds ?? null,
    mediaUrl:
      layer === 'a'
        ? `/api/admin/sealed-evaluation/media/a/${encodeURIComponent(blindId)}`
        : null,
    assetBytes: acquisition?.bytes ?? null,
    audio: acquisition?.media ?? null,
    tuning: lattice?.tuning ?? null,
    capo: lattice?.capo ?? null,
    maximumPhysicalFret: lattice?.maximum_physical_fret ?? null,
    members: lattice?.members.length ?? 0,
    events,
    unplayableEvents,
  }
}

function reviewSummary(
  review: SealedReferenceReview,
  detail: SealedReviewDocument['source'],
): SealedReviewSummary {
  return {
    blindId: review.blind_id,
    layer: review.layer,
    status: review.status,
    revision: review.revision,
    completedChecks: Object.values(review.checks).filter(Boolean).length,
    requiredChecks: Object.keys(review.checks).length,
    eventCount:
      review.layer === 'b' ? detail.events : review.reference_events,
    exceptionCount:
      review.layer === 'b' ? detail.unplayableEvents : 0,
    updatedAt: review.updated_at,
  }
}

function writeReviewedManifest(
  root: string,
  artifacts: SealedArtifacts,
): void {
  const layers = Object.fromEntries(
    (['a', 'b', 'c'] as const).map((layer) => [
      `layer_${layer}`,
      sourceRecords(layer, artifacts)
        .map((source) => readReview(root, layer, source.blind_id))
        .filter((review) => review.status === 'approved')
        .map((review) => {
          const path = reviewPath(root, layer, review.blind_id)
          return {
            blind_id: review.blind_id,
            review_path: relative(root, path).replaceAll('\\', '/'),
            review_file_sha256: sha256File(path),
            review_content_sha256: contentDigest(review),
            reference_path: review.reference_path,
            reference_sha256: review.reference_sha256,
            reference_events: review.reference_events,
          }
        })
        .sort((left, right) => left.blind_id.localeCompare(right.blind_id)),
    ]),
  ) as Record<string, Array<Record<string, unknown>>>
  const counts = {
    layer_a: layers.layer_a.length,
    layer_b: layers.layer_b.length,
    layer_c: layers.layer_c.length,
  }
  const manifest = {
    schema_version: SCHEMA_VERSION,
    kind: REVIEW_MANIFEST_KIND,
    sources: {
      private_plan: {
        name: ARTIFACTS.plan,
        sha256: artifacts.planSha256,
      },
      acquisition: {
        name: ARTIFACTS.acquisition,
        sha256: artifacts.acquisitionSha256,
      },
      lattice: {
        name: ARTIFACTS.lattice,
        sha256: artifacts.latticeSha256,
      },
    },
    layers,
    counts,
    complete:
      counts.layer_a === 100 &&
      counts.layer_b === 100 &&
      counts.layer_c >= 20,
    generated_at: new Date().toISOString(),
  }
  const output = artifactPath(root, ARTIFACTS.reviewManifest)
  const temporary = resolve(
    root,
    `.${ARTIFACTS.reviewManifest}.${process.pid}.${randomUUID()}.tmp`,
  )
  writeFileSync(temporary, `${canonicalJson(manifest)}\n`, {
    encoding: 'utf8',
    mode: 0o600,
  })
  renameSync(temporary, output)
}

function applyDraft(
  review: SealedReferenceReview,
  input: SealedReviewDraft,
  root: string,
): SealedReferenceReview {
  if (
    review.status === 'approved' ||
    review.status === 'rejected' ||
    review.status === 'submitted' ||
    review.status === 'verified'
  ) {
    throw new SealedEvaluationError('当前审核状态不可修改，请先重新打开', 409)
  }
  const expectedRevision = Number(input.expectedRevision)
  if (
    !Number.isInteger(expectedRevision) ||
    expectedRevision !== review.revision
  ) {
    throw new SealedEvaluationError('审核记录已被其他操作更新，请刷新后重试', 409)
  }
  const nextReference = referencePath(
    root,
    review.layer,
    input.referencePath,
    review.reference_path,
  )
  const reference = validateReferenceArtifact(
    root,
    review.layer,
    review.blind_id,
    nextReference,
  )
  return {
    ...review,
    revision: review.revision + 1,
    status: 'draft',
    checks: normalizeChecks(input.checks, review.layer, review.checks),
    notes: normalizeText(input.notes, review.notes, '审核说明'),
    exception_resolution: normalizeText(
      input.exceptionResolution,
      review.exception_resolution,
      '异常处理说明',
    ),
    reference_path: nextReference,
    reference_sha256: reference.sha256,
    reference_events: reference.events,
    rejection_reason: null,
    updated_at: new Date().toISOString(),
  }
}

function missingChecks(
  review: SealedReferenceReview,
  phase: 'primary' | 'final',
): string[] {
  return CHECKS[review.layer]
    .filter((check) => !check.locked || phase === 'final')
    .filter((check) => !review.checks[check.id])
    .map((check) => check.label)
}

function ensureApprovable(
  review: SealedReferenceReview,
  detail: SealedReviewDocument['source'],
  phase: 'primary' | 'final',
): void {
  const missing = missingChecks(review, phase)
  if (missing.length > 0) {
    throw new SealedEvaluationError(`批准前必须完成：${missing.join('、')}`)
  }
  if (
    (review.layer === 'a' || review.layer === 'c') &&
    (!review.reference_path ||
      !review.reference_sha256 ||
      review.reference_events === 0)
  ) {
    throw new SealedEvaluationError('批准前必须绑定有效参考文件')
  }
  if (
    review.layer === 'b' &&
    detail.unplayableEvents > 0 &&
    !review.exception_resolution
  ) {
    throw new SealedEvaluationError('存在不可演奏事件，必须填写处理说明')
  }
}

function approval(
  review: SealedReferenceReview,
  actor: string,
): ReviewActor {
  return {
    reviewer_alias: actor,
    reviewed_at: new Date().toISOString(),
    content_sha256: contentDigest(review),
  }
}

function appendHistory(
  review: SealedReferenceReview,
  actor: string,
  reason: string,
): ReviewHistoryEntry[] {
  return [
    ...review.history,
    {
      status: review.status,
      actor_alias: actor,
      at: new Date().toISOString(),
      reason,
      content_sha256: contentDigest(review),
    },
  ]
}

export function listSealedReviews(
  layerValue: unknown,
  root = defaultSealedEvaluationRoot(),
): SealedReviewSummary[] {
  const layer = normalizeLayer(layerValue)
  const artifacts = loadArtifacts(root)
  return sourceRecords(layer, artifacts)
    .map((source) => {
      const review = readReview(root, layer, source.blind_id)
      return reviewSummary(
        review,
        sourceDetail(layer, source.blind_id, artifacts),
      )
    })
    .sort(
      (left, right) =>
        left.status.localeCompare(right.status) ||
        left.blindId.localeCompare(right.blindId),
    )
}

export function getSealedReview(
  layerValue: unknown,
  blindIdValue: unknown,
  root = defaultSealedEvaluationRoot(),
): SealedReviewDocument {
  const layer = normalizeLayer(layerValue)
  const blindId = normalizeBlindId(blindIdValue, layer)
  const artifacts = loadArtifacts(root)
  sourceRecord(layer, blindId, artifacts)
  const review = readReview(root, layer, blindId)
  const detail = sourceDetail(layer, blindId, artifacts)
  return {
    summary: reviewSummary(review, detail),
    review,
    source: detail,
    requiredChecks: CHECKS[layer].map((check) => ({
      id: check.id,
      label: check.label,
      locked: Boolean(check.locked),
    })),
  }
}

export function saveSealedReviewDraft(
  layerValue: unknown,
  blindIdValue: unknown,
  input: SealedReviewDraft,
  root = defaultSealedEvaluationRoot(),
): SealedReviewDocument {
  const layer = normalizeLayer(layerValue)
  const blindId = normalizeBlindId(blindIdValue, layer)
  const artifacts = loadArtifacts(root)
  sourceRecord(layer, blindId, artifacts)
  const next = applyDraft(readReview(root, layer, blindId), input, root)
  writeReview(root, next)
  writeReviewedManifest(root, artifacts)
  return getSealedReview(layer, blindId, root)
}

export function approveSealedReview(
  layerValue: unknown,
  blindIdValue: unknown,
  input: SealedReviewDraft,
  actorValue: unknown,
  root = defaultSealedEvaluationRoot(),
): SealedReviewDocument {
  const layer = normalizeLayer(layerValue)
  if (layer === 'c') {
    throw new SealedEvaluationError('Layer C 必须经过首审、二审和裁决', 409)
  }
  const blindId = normalizeBlindId(blindIdValue, layer)
  const actor = validateActor(actorValue)
  const artifacts = loadArtifacts(root)
  const next = applyDraft(readReview(root, layer, blindId), input, root)
  ensureApprovable(next, sourceDetail(layer, blindId, artifacts), 'final')
  next.status = 'approved'
  const actorApproval = approval(next, actor)
  next.primary_review = actorApproval
  next.approval = actorApproval
  writeReview(root, next)
  writeReviewedManifest(root, artifacts)
  return getSealedReview(layer, blindId, root)
}

export function submitSealedPhysicalReview(
  blindIdValue: unknown,
  input: SealedReviewDraft,
  actorValue: unknown,
  root = defaultSealedEvaluationRoot(),
): SealedReviewDocument {
  const blindId = normalizeBlindId(blindIdValue, 'c')
  const actor = validateActor(actorValue)
  const artifacts = loadArtifacts(root)
  const next = applyDraft(readReview(root, 'c', blindId), input, root)
  ensureApprovable(next, sourceDetail('c', blindId, artifacts), 'primary')
  next.status = 'submitted'
  next.primary_review = approval(next, actor)
  writeReview(root, next)
  writeReviewedManifest(root, artifacts)
  return getSealedReview('c', blindId, root)
}

export function verifySealedPhysicalReview(
  blindIdValue: unknown,
  expectedRevisionValue: unknown,
  actorValue: unknown,
  root = defaultSealedEvaluationRoot(),
): SealedReviewDocument {
  const blindId = normalizeBlindId(blindIdValue, 'c')
  const actor = validateActor(actorValue)
  const artifacts = loadArtifacts(root)
  const review = readReview(root, 'c', blindId)
  if (
    review.status !== 'submitted' ||
    !review.primary_review ||
    Number(expectedRevisionValue) !== review.revision
  ) {
    throw new SealedEvaluationError('Layer C 二审状态或版本无效', 409)
  }
  if (review.primary_review.reviewer_alias === actor) {
    throw new SealedEvaluationError('Layer C 二审必须由不同审核者完成', 409)
  }
  review.revision += 1
  review.status = 'verified'
  review.checks.secondary_review = true
  review.secondary_review = approval(review, actor)
  review.updated_at = new Date().toISOString()
  writeReview(root, review)
  writeReviewedManifest(root, artifacts)
  return getSealedReview('c', blindId, root)
}

export function adjudicateSealedPhysicalReview(
  blindIdValue: unknown,
  expectedRevisionValue: unknown,
  actorValue: unknown,
  root = defaultSealedEvaluationRoot(),
): SealedReviewDocument {
  const blindId = normalizeBlindId(blindIdValue, 'c')
  const actor = validateActor(actorValue)
  const artifacts = loadArtifacts(root)
  const review = readReview(root, 'c', blindId)
  if (
    review.status !== 'verified' ||
    !review.primary_review ||
    !review.secondary_review ||
    Number(expectedRevisionValue) !== review.revision
  ) {
    throw new SealedEvaluationError('Layer C 裁决状态或版本无效', 409)
  }
  if (
    actor === review.primary_review.reviewer_alias ||
    actor === review.secondary_review.reviewer_alias
  ) {
    throw new SealedEvaluationError('Layer C 裁决必须由第三个审核者完成', 409)
  }
  review.revision += 1
  review.status = 'approved'
  review.checks.adjudication = true
  review.approval = approval(review, actor)
  review.updated_at = new Date().toISOString()
  ensureApprovable(review, sourceDetail('c', blindId, artifacts), 'final')
  writeReview(root, review)
  writeReviewedManifest(root, artifacts)
  return getSealedReview('c', blindId, root)
}

export function rejectSealedReview(
  layerValue: unknown,
  blindIdValue: unknown,
  expectedRevisionValue: unknown,
  reasonValue: unknown,
  actorValue: unknown,
  root = defaultSealedEvaluationRoot(),
): SealedReviewDocument {
  const layer = normalizeLayer(layerValue)
  const blindId = normalizeBlindId(blindIdValue, layer)
  const actor = validateActor(actorValue)
  const reason = typeof reasonValue === 'string' ? reasonValue.trim() : ''
  if (!reason || reason.length > 1000) {
    throw new SealedEvaluationError('拒绝原因必须为 1-1000 个字符')
  }
  const artifacts = loadArtifacts(root)
  const review = readReview(root, layer, blindId)
  if (
    review.status === 'approved' ||
    Number(expectedRevisionValue) !== review.revision
  ) {
    throw new SealedEvaluationError('审核状态或版本不允许拒绝', 409)
  }
  review.history = appendHistory(review, actor, reason)
  review.revision += 1
  review.status = 'rejected'
  review.rejection_reason = reason
  review.approval = null
  review.updated_at = new Date().toISOString()
  writeReview(root, review)
  writeReviewedManifest(root, artifacts)
  return getSealedReview(layer, blindId, root)
}

export function reopenSealedReview(
  layerValue: unknown,
  blindIdValue: unknown,
  expectedRevisionValue: unknown,
  reasonValue: unknown,
  actorValue: unknown,
  root = defaultSealedEvaluationRoot(),
): SealedReviewDocument {
  const layer = normalizeLayer(layerValue)
  const blindId = normalizeBlindId(blindIdValue, layer)
  const actor = validateActor(actorValue)
  const reason =
    typeof reasonValue === 'string' && reasonValue.trim()
      ? reasonValue.trim().slice(0, 1000)
      : '重新复核'
  const artifacts = loadArtifacts(root)
  const review = readReview(root, layer, blindId)
  if (
    !['approved', 'rejected', 'submitted', 'verified'].includes(
      review.status,
    ) ||
    Number(expectedRevisionValue) !== review.revision
  ) {
    throw new SealedEvaluationError('审核状态或版本不允许重新打开', 409)
  }
  review.history = appendHistory(review, actor, reason)
  review.revision += 1
  review.status = 'draft'
  review.rejection_reason = null
  review.primary_review = null
  review.secondary_review = null
  review.approval = null
  if (layer === 'c') {
    review.checks.secondary_review = false
    review.checks.adjudication = false
  }
  review.updated_at = new Date().toISOString()
  writeReview(root, review)
  writeReviewedManifest(root, artifacts)
  return getSealedReview(layer, blindId, root)
}

export function sealedEvaluationMediaPath(
  layerValue: unknown,
  blindIdValue: unknown,
  root = defaultSealedEvaluationRoot(),
): string {
  const layer = normalizeLayer(layerValue)
  if (layer !== 'a') {
    throw new SealedEvaluationError('当前审核层没有本地媒体', 404)
  }
  const blindId = normalizeBlindId(blindIdValue, layer)
  const artifacts = loadArtifacts(root)
  const record = artifacts.acquisition.layer_a.records.find(
    (candidate) => candidate.blind_id === blindId,
  )
  if (!record) throw new SealedEvaluationError('审核媒体不存在', 404)
  const directory = resolve(root, 'assets', 'layer-a')
  const path = resolve(directory, record.path)
  if (
    dirname(path) !== directory ||
    !existsSync(path) ||
    lstatSync(path).isSymbolicLink() ||
    sha256File(path) !== record.sha256
  ) {
    throw new SealedEvaluationError('审核媒体缺失或哈希不匹配', 503)
  }
  return path
}

export function sealedEvaluationStatus(
  root = defaultSealedEvaluationRoot(),
): {
  available: true
  artifacts: {
    planSha256: string
    acquisitionSha256: string
    latticeSha256: string
  }
  layers: Array<{
    id: SealedEvaluationLayer
    label: string
    total: number
    approved: number
    rejected: number
    inProgress: number
    pending: number
    required: number
    ready: boolean
  }>
  reviewReady: boolean
  evaluation: Record<string, unknown> | null
  admittedRecordings: number
} {
  const artifacts = loadArtifacts(root)
  const requirements: Record<SealedEvaluationLayer, number> = {
    a: 100,
    b: 100,
    c: 20,
  }
  const labels: Record<SealedEvaluationLayer, string> = {
    a: '真实录音',
    b: '位置格点',
    c: '物理指法',
  }
  const layers = (['a', 'b', 'c'] as const).map((layer) => {
    const reviews = sourceRecords(layer, artifacts).map((source) =>
      readReview(root, layer, source.blind_id),
    )
    const approved = reviews.filter(
      (review) => review.status === 'approved',
    ).length
    const rejected = reviews.filter(
      (review) => review.status === 'rejected',
    ).length
    const pending = reviews.filter(
      (review) => review.status === 'pending',
    ).length
    return {
      id: layer,
      label: labels[layer],
      total: reviews.length,
      approved,
      rejected,
      inProgress: reviews.length - approved - rejected - pending,
      pending,
      required: requirements[layer],
      ready: approved >= requirements[layer],
    }
  })
  const reportPath = artifactPath(root, ARTIFACTS.evaluationReport)
  let evaluation: Record<string, unknown> | null = null
  if (existsSync(reportPath) && !lstatSync(reportPath).isSymbolicLink()) {
    evaluation = readJson(reportPath, '分层评测报告')
  }
  const reviewReady = layers.every((layer) => layer.ready)
  const gatePassed = evaluation?.gate
    ? (evaluation.gate as Record<string, unknown>).passed === true
    : false
  return {
    available: true,
    artifacts: {
      planSha256: artifacts.planSha256,
      acquisitionSha256: artifacts.acquisitionSha256,
      latticeSha256: artifacts.latticeSha256,
    },
    layers,
    reviewReady,
    evaluation,
    admittedRecordings:
      reviewReady && gatePassed
        ? (layers.find((layer) => layer.id === 'c')?.approved ?? 0)
        : 0,
  }
}
