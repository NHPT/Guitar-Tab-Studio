import {
  Check,
  ChevronRight,
  CircleAlert,
  ExternalLink,
  FileCheck2,
  LoaderCircle,
  LockKeyhole,
  RotateCcw,
  Save,
  ShieldCheck,
  X,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  adjudicateSealedPhysicalReview,
  apiAssetUrl,
  approveSealedReview,
  fetchSealedEvaluationStatus,
  fetchSealedReview,
  fetchSealedReviews,
  rejectSealedReview,
  reopenSealedReferenceReview,
  saveSealedReview,
  submitSealedPhysicalReview,
  verifySealedPhysicalReview,
} from './api'
import type {
  AdminUser,
  SealedEvaluationLayer,
  SealedEvaluationStatus,
  SealedReviewDocument,
  SealedReviewDraft,
  SealedReviewStatus,
  SealedReviewSummary,
} from './types'
import './SealedEvaluationWorkspace.css'

const layerCopy: Record<
  SealedEvaluationLayer,
  { label: string; short: string; description: string }
> = {
  a: {
    label: 'Layer A · 真实录音',
    short: 'A',
    description: '核验权利、内容与身份，并绑定独立起音/音高参考。',
  },
  b: {
    label: 'Layer B · 位置格点',
    short: 'B',
    description: '复核乐谱版本、调弦与所有可演奏弦品集合。',
  },
  c: {
    label: 'Layer C · 物理指法',
    short: 'C',
    description: '首审、独立二审和第三方裁决真实弦品证据。',
  },
}

const statusLabel: Record<SealedReviewStatus, string> = {
  pending: '待审核',
  draft: '草稿',
  submitted: '待二审',
  verified: '待裁决',
  approved: '已批准',
  rejected: '已拒绝',
}

type QueueFilter = 'all' | 'pending' | 'active' | 'approved' | 'rejected'

function matchesFilter(
  status: SealedReviewStatus,
  filter: QueueFilter,
): boolean {
  if (filter === 'all') return true
  if (filter === 'pending') return status === 'pending'
  if (filter === 'active') {
    return ['draft', 'submitted', 'verified'].includes(status)
  }
  return status === filter
}

function shortIdentity(value: string): string {
  return value.slice(-8)
}

function formatBytes(value: number | null): string {
  if (value === null) return '—'
  if (value >= 1024 * 1024) return `${(value / 1024 / 1024).toFixed(1)} MB`
  return `${(value / 1024).toFixed(1)} KB`
}

export default function SealedEvaluationWorkspace({
  user,
}: {
  user: AdminUser
}) {
  const [layer, setLayer] = useState<SealedEvaluationLayer>('a')
  const [status, setStatus] = useState<SealedEvaluationStatus | null>(null)
  const [queue, setQueue] = useState<SealedReviewSummary[]>([])
  const [selectedId, setSelectedId] = useState('')
  const [document, setDocument] = useState<SealedReviewDocument | null>(null)
  const [filter, setFilter] = useState<QueueFilter>('all')
  const [checks, setChecks] = useState<Record<string, boolean>>({})
  const [notes, setNotes] = useState('')
  const [exceptionResolution, setExceptionResolution] = useState('')
  const [referencePath, setReferencePath] = useState('')
  const [decisionReason, setDecisionReason] = useState('')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const syncDocument = useCallback((value: SealedReviewDocument) => {
    setDocument(value)
    setChecks({ ...value.review.checks })
    setNotes(value.review.notes)
    setExceptionResolution(value.review.exception_resolution)
    setReferencePath(value.review.reference_path ?? '')
    setDecisionReason(value.review.rejection_reason ?? '')
  }, [])

  const refreshStatus = useCallback(async () => {
    setStatus(await fetchSealedEvaluationStatus())
  }, [])

  const refreshQueue = useCallback(
    async (preferredId?: string) => {
      const values = await fetchSealedReviews(layer)
      setQueue(values)
      const nextId =
        preferredId && values.some((item) => item.blindId === preferredId)
          ? preferredId
          : values[0]?.blindId ?? ''
      setSelectedId(nextId)
      if (!nextId) setDocument(null)
      return nextId
    },
    [layer],
  )

  useEffect(() => {
    let active = true
    Promise.all([fetchSealedEvaluationStatus(), fetchSealedReviews(layer)])
      .then(([nextStatus, reviews]) => {
        if (!active) return
        setStatus(nextStatus)
        setQueue(reviews)
        setSelectedId(reviews[0]?.blindId ?? '')
      })
      .catch((reason: unknown) => {
        if (active) {
          setError(reason instanceof Error ? reason.message : '盲测队列加载失败')
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [layer])

  useEffect(() => {
    if (!selectedId) return
    let active = true
    fetchSealedReview(layer, selectedId)
      .then((value) => {
        if (active) syncDocument(value)
      })
      .catch((reason: unknown) => {
        if (active) {
          setError(reason instanceof Error ? reason.message : '审核条目加载失败')
        }
      })
    return () => {
      active = false
    }
  }, [layer, selectedId, syncDocument])

  const filteredQueue = useMemo(
    () => queue.filter((item) => matchesFilter(item.status, filter)),
    [filter, queue],
  )
  const canReview = user.role === 'owner' || user.role === 'reviewer'
  const canAdjudicate = user.role === 'owner' || user.role === 'adjudicator'
  const editable =
    canReview &&
    (document?.review.status === 'pending' ||
      document?.review.status === 'draft')
  const baseChecksComplete = document
    ? document.requiredChecks
        .filter((check) => !check.locked)
        .every((check) => checks[check.id])
    : false
  const referenceReady =
    layer === 'b' || Boolean(referencePath.trim())
  const exceptionReady =
    layer !== 'b' ||
    (document?.source.unplayableEvents ?? 0) === 0 ||
    Boolean(exceptionResolution.trim())
  const canPrimaryAction =
    Boolean(document) &&
    (document?.review.status === 'verified'
      ? canAdjudicate
      : canReview &&
        (editable
          ? baseChecksComplete && referenceReady && exceptionReady
          : document?.review.status === 'submitted'))

  const draft = (): SealedReviewDraft => ({
    expectedRevision: document?.review.revision ?? 0,
    checks,
    notes,
    exceptionResolution,
    referencePath: referencePath.trim() || null,
  })

  const runAction = async (
    action: () => Promise<SealedReviewDocument>,
    message: string,
  ) => {
    if (!document || busy) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const updated = await action()
      syncDocument(updated)
      await Promise.all([
        refreshStatus(),
        refreshQueue(updated.review.blind_id),
      ])
      setNotice(message)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '审核操作失败')
    } finally {
      setBusy(false)
    }
  }

  const primaryAction = () => {
    if (!document) return
    if (layer === 'a' || layer === 'b') {
      void runAction(
        () => approveSealedReview(layer, document.review.blind_id, draft()),
        '审核已批准并写入参考清单',
      )
      return
    }
    if (document.review.status === 'submitted') {
      void runAction(
        () =>
          verifySealedPhysicalReview(
            document.review.blind_id,
            document.review.revision,
          ),
        '独立二审已完成',
      )
      return
    }
    if (document.review.status === 'verified') {
      void runAction(
        () =>
          adjudicateSealedPhysicalReview(
            document.review.blind_id,
            document.review.revision,
          ),
        '物理指法裁决已批准',
      )
      return
    }
    void runAction(
      () => submitSealedPhysicalReview(document.review.blind_id, draft()),
      '首审已提交，等待独立二审',
    )
  }

  if (loading && !status) {
    return (
      <div className="sealed-review-loading">
        <LoaderCircle className="spin" />
        正在核验封存制品
      </div>
    )
  }

  return (
    <div className="sealed-review-page">
      <header className="admin-page-heading sealed-review-heading">
        <div>
          <span>SEALED EVALUATION</span>
          <h1>盲测审核</h1>
        </div>
        <strong className={status?.reviewReady ? 'is-ready' : ''}>
          {status?.reviewReady ? '参考已就绪' : '审核未完成'}
        </strong>
      </header>

      <section className="sealed-review-overview">
        {status?.layers.map((item) => (
          <button
            className={layer === item.id ? 'is-current' : ''}
            type="button"
            key={item.id}
            onClick={() => {
              setLoading(true)
              setError('')
              setLayer(item.id)
              setQueue([])
              setSelectedId('')
              setFilter('all')
              setDocument(null)
              setNotice('')
            }}
          >
            <i>{layerCopy[item.id].short}</i>
            <span>{item.label}</span>
            <strong>
              {item.approved} / {item.required}
            </strong>
            <small>{item.ready ? '就绪' : `${item.pending} 待审核`}</small>
          </button>
        ))}
        <div>
          <ShieldCheck aria-hidden="true" />
          <span>分层门禁</span>
          <strong>
            {status?.evaluation?.gate?.passed
              ? '通过'
              : status?.evaluation
                ? '未通过'
                : '等待报告'}
          </strong>
          <small>
            {status?.evaluation?.model_version ?? '尚未运行 evaluator'}
          </small>
        </div>
      </section>

      <header className="sealed-review-context">
        <div>
          <strong>{layerCopy[layer].label}</strong>
          <span>{layerCopy[layer].description}</span>
        </div>
        <code>
          {status?.artifacts.planSha256.slice(0, 12) ?? '------------'}
        </code>
      </header>

      {error ? (
        <div className="sealed-review-message is-error" role="alert">
          <CircleAlert aria-hidden="true" />
          {error}
          <button type="button" onClick={() => setError('')}>
            <X aria-hidden="true" />
          </button>
        </div>
      ) : null}
      {notice ? (
        <div className="sealed-review-message is-success">
          <Check aria-hidden="true" />
          {notice}
        </div>
      ) : null}

      <div className="sealed-review-workspace">
        <aside className="sealed-review-queue">
          <header>
            <strong>审核队列</strong>
            <span>{queue.length}</span>
          </header>
          <div className="sealed-review-filters">
            {(
              [
                ['all', '全部'],
                ['pending', '待审'],
                ['active', '进行中'],
                ['approved', '批准'],
                ['rejected', '拒绝'],
              ] as const
            ).map(([value, label]) => (
              <button
                className={filter === value ? 'is-current' : ''}
                type="button"
                key={value}
                onClick={() => setFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="sealed-review-list">
            {filteredQueue.map((item) => (
              <button
                className={selectedId === item.blindId ? 'is-current' : ''}
                type="button"
                key={item.blindId}
                onClick={() => {
                  setError('')
                  setSelectedId(item.blindId)
                  setNotice('')
                }}
              >
                <i className={`is-${item.status}`} />
                <span>
                  <strong>#{shortIdentity(item.blindId)}</strong>
                  <small>{statusLabel[item.status]}</small>
                </span>
                <code>
                  {item.completedChecks}/{item.requiredChecks}
                </code>
                <ChevronRight aria-hidden="true" />
              </button>
            ))}
            {filteredQueue.length === 0 ? <p>当前筛选没有条目</p> : null}
          </div>
        </aside>

        <main className="sealed-review-evidence">
          {!document ? (
            <div className="sealed-review-empty">选择一个审核条目</div>
          ) : (
            <>
              <header>
                <div>
                  <span>BLIND ITEM</span>
                  <strong>#{shortIdentity(document.review.blind_id)}</strong>
                </div>
                <i className={`is-${document.review.status}`}>
                  {statusLabel[document.review.status]}
                </i>
              </header>

              {document.source.mediaUrl ? (
                <section className="sealed-review-audio">
                  <span>受控试听</span>
                  <audio
                    controls
                    preload="metadata"
                    src={apiAssetUrl(document.source.mediaUrl)}
                  />
                </section>
              ) : null}

              <section className="sealed-review-source">
                <header>
                  <FileCheck2 aria-hidden="true" />
                  <strong>来源与权利</strong>
                </header>
                <dl>
                  <div>
                    <dt>许可</dt>
                    <dd>{document.source.declaredLicense}</dd>
                  </div>
                  <div>
                    <dt>义务</dt>
                    <dd>
                      {document.source.complianceObligations.join(' · ') ||
                        '无附加义务'}
                    </dd>
                  </div>
                  <div>
                    <dt>资产</dt>
                    <dd>{formatBytes(document.source.assetBytes)}</dd>
                  </div>
                  <div>
                    <dt>时长</dt>
                    <dd>
                      {document.source.durationSeconds === null
                        ? '—'
                        : `${document.source.durationSeconds.toFixed(2)}s`}
                    </dd>
                  </div>
                </dl>
                <nav>
                  <a
                    href={document.source.sourceUrl}
                    target="_blank"
                    rel="noreferrer"
                  >
                    来源页面
                    <ExternalLink aria-hidden="true" />
                  </a>
                  <a
                    href={document.source.rightsEvidenceUrl}
                    target="_blank"
                    rel="noreferrer"
                  >
                    权利证据
                    <ExternalLink aria-hidden="true" />
                  </a>
                </nav>
              </section>

              {layer === 'b' ? (
                <section className="sealed-review-lattice">
                  <header>
                    <span>格点摘要</span>
                    <strong>{document.source.events} 个事件</strong>
                  </header>
                  <dl>
                    <div>
                      <dt>MIDI 成员</dt>
                      <dd>{document.source.members}</dd>
                    </div>
                    <div>
                      <dt>调弦</dt>
                      <dd>{document.source.tuning?.join(' / ') ?? '—'}</dd>
                    </div>
                    <div>
                      <dt>Capo</dt>
                      <dd>{document.source.capo ?? '—'}</dd>
                    </div>
                    <div className="is-warning">
                      <dt>不可演奏</dt>
                      <dd>{document.source.unplayableEvents}</dd>
                    </div>
                  </dl>
                </section>
              ) : null}

              <section className="sealed-review-provenance">
                <span>审核链</span>
                <ol>
                  <li className={document.review.primary_review ? 'is-done' : ''}>
                    <i>1</i>
                    <div>
                      <strong>首审</strong>
                      <small>
                        {document.review.primary_review?.reviewer_alias ??
                          '未完成'}
                      </small>
                    </div>
                  </li>
                  <li
                    className={document.review.secondary_review ? 'is-done' : ''}
                  >
                    <i>2</i>
                    <div>
                      <strong>独立二审</strong>
                      <small>
                        {layer === 'c'
                          ? (document.review.secondary_review?.reviewer_alias ??
                            '未完成')
                          : '不要求'}
                      </small>
                    </div>
                  </li>
                  <li className={document.review.approval ? 'is-done' : ''}>
                    <i>3</i>
                    <div>
                      <strong>批准 / 裁决</strong>
                      <small>
                        {document.review.approval?.reviewer_alias ?? '未完成'}
                      </small>
                    </div>
                  </li>
                </ol>
              </section>
            </>
          )}
        </main>

        <aside className="sealed-review-inspector">
          {!document ? null : (
            <>
              <header>
                <strong>审核清单</strong>
                <span>rev {document.review.revision}</span>
              </header>
              <div className="sealed-review-checks">
                {document.requiredChecks.map((check) => (
                  <label
                    className={check.locked ? 'is-locked' : ''}
                    key={check.id}
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(checks[check.id])}
                      disabled={!editable || check.locked}
                      onChange={(event) =>
                        setChecks((current) => ({
                          ...current,
                          [check.id]: event.target.checked,
                        }))
                      }
                    />
                    <span>{check.label}</span>
                    {check.locked ? (
                      <LockKeyhole aria-hidden="true" />
                    ) : null}
                  </label>
                ))}
              </div>

              {layer !== 'b' ? (
                <label className="sealed-review-field">
                  <span>参考文件</span>
                  <input
                    value={referencePath}
                    disabled={!editable}
                    placeholder={`references/layer-${layer}/...json`}
                    onChange={(event) => setReferencePath(event.target.value)}
                  />
                  <small>
                    {document.review.reference_sha256
                      ? `${document.review.reference_events} 个事件 · ${document.review.reference_sha256.slice(0, 12)}`
                      : '必须位于封存目录内并与 blind ID 一致'}
                  </small>
                </label>
              ) : null}

              {layer === 'b' && document.source.unplayableEvents > 0 ? (
                <label className="sealed-review-field">
                  <span>异常处理说明</span>
                  <textarea
                    value={exceptionResolution}
                    disabled={!editable}
                    onChange={(event) =>
                      setExceptionResolution(event.target.value)
                    }
                  />
                </label>
              ) : null}

              <label className="sealed-review-field">
                <span>审核说明</span>
                <textarea
                  value={notes}
                  disabled={!editable}
                  onChange={(event) => setNotes(event.target.value)}
                />
              </label>

              <div className="sealed-review-actions">
                {editable ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void runAction(
                        () =>
                          saveSealedReview(
                            layer,
                            document.review.blind_id,
                            draft(),
                          ),
                        '草稿已保存',
                      )
                    }
                  >
                    {busy ? (
                      <LoaderCircle className="spin" />
                    ) : (
                      <Save aria-hidden="true" />
                    )}
                    保存草稿
                  </button>
                ) : null}
                {document.review.status !== 'approved' &&
                document.review.status !== 'rejected' ? (
                  <button
                    className="is-primary"
                    type="button"
                    disabled={
                      busy ||
                      !canPrimaryAction ||
                      (layer === 'c' &&
                        document.review.status === 'verified' &&
                        !['owner', 'adjudicator'].includes(user.role))
                    }
                    onClick={primaryAction}
                  >
                    <ShieldCheck aria-hidden="true" />
                    {layer !== 'c'
                      ? '批准参考'
                      : document.review.status === 'submitted'
                        ? '完成独立二审'
                        : document.review.status === 'verified'
                          ? '裁决并批准'
                          : '提交首审'}
                  </button>
                ) : null}
              </div>

              {canReview &&
              document.review.status !== 'approved' &&
              document.review.status !== 'rejected' ? (
                <div className="sealed-review-decision">
                  <label>
                    <span>拒绝原因</span>
                    <textarea
                      value={decisionReason}
                      onChange={(event) =>
                        setDecisionReason(event.target.value)
                      }
                    />
                  </label>
                  <button
                    type="button"
                    disabled={busy || !decisionReason.trim()}
                    onClick={() =>
                      void runAction(
                        () =>
                          rejectSealedReview(
                            layer,
                            document.review.blind_id,
                            document.review.revision,
                            decisionReason,
                          ),
                        '条目已拒绝',
                      )
                    }
                  >
                    <X aria-hidden="true" />
                    拒绝条目
                  </button>
                </div>
              ) : canReview ? (
                <div className="sealed-review-decision">
                  <label>
                    <span>重新打开原因</span>
                    <textarea
                      value={decisionReason}
                      onChange={(event) =>
                        setDecisionReason(event.target.value)
                      }
                    />
                  </label>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void runAction(
                        () =>
                          reopenSealedReferenceReview(
                            layer,
                            document.review.blind_id,
                            document.review.revision,
                            decisionReason,
                          ),
                        '条目已重新打开',
                      )
                    }
                  >
                    <RotateCcw aria-hidden="true" />
                    重新打开
                  </button>
                </div>
              ) : null}
            </>
          )}
        </aside>
      </div>
    </div>
  )
}
