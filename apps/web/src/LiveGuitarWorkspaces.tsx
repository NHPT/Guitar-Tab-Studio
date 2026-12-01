import {
  midiFrequency,
  TUNER_INSTRUMENTS,
  tunerInstrument,
  tunerReadingForNearestTarget,
  tunerReadingForTarget,
  type TunerInstrumentId,
} from '@gts/core'
import {
  Activity,
  ArrowLeft,
  Gauge,
  Guitar,
  Mic,
  Play,
  Radio,
  Square,
  Trash2,
  Volume2,
} from 'lucide-react'
import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
} from 'react'
import type { LiveGuitarController } from './useLiveGuitar'

interface WorkspaceProps {
  controller: LiveGuitarController
  onBack: () => void
  t: (source: string) => string
}

interface TunerTracePoint {
  cents: number
  strength: number
  voiced: boolean
}

const tunerTraceLength = 180
const tunerConfirmationHoldMs = 1_000

function playTunerConfirmation(context: AudioContext): void {
  const now = context.currentTime
  const output = context.createGain()
  output.gain.setValueAtTime(0.0001, now)
  output.gain.exponentialRampToValueAtTime(0.05, now + 0.012)
  output.gain.exponentialRampToValueAtTime(0.0001, now + 0.38)
  output.connect(context.destination)

  const tones = [
    { frequency: 1046.5, startsAt: now, stopsAt: now + 0.2 },
    { frequency: 1567.98, startsAt: now + 0.09, stopsAt: now + 0.38 },
  ]
  tones.forEach((tone, index) => {
    const oscillator = context.createOscillator()
    oscillator.type = 'sine'
    oscillator.frequency.setValueAtTime(tone.frequency, tone.startsAt)
    oscillator.connect(output)
    oscillator.start(tone.startsAt)
    oscillator.stop(tone.stopsAt)
    if (index === tones.length - 1) {
      oscillator.addEventListener('ended', () => output.disconnect(), {
        once: true,
      })
    }
  })
}

function normalizedInputLevel(level: number): number {
  if (!Number.isFinite(level) || level <= 0) return 0
  return Math.max(
    0,
    Math.min(1, (20 * Math.log10(level) + 72) / 54),
  )
}

function TunerTraceCanvas({
  active,
  cents,
  strength,
  voiced,
  inTune,
}: {
  active: boolean
  cents: number
  strength: number
  voiced: boolean
  inTune: boolean
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const pointsRef = useRef<TunerTracePoint[]>([])
  const latestRef = useRef<TunerTracePoint & { inTune: boolean }>({
    cents: 0,
    strength: 0,
    voiced: false,
    inTune: false,
  })

  useEffect(() => {
    latestRef.current = { cents, strength, voiced, inTune }
  }, [cents, inTune, strength, voiced])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const context = canvas.getContext('2d')
    if (!context) return
    let animationFrame = 0
    let lastSampleAt = 0

    const draw = () => {
      const bounds = canvas.getBoundingClientRect()
      const width = Math.max(1, Math.round(bounds.width))
      const height = Math.max(1, Math.round(bounds.height))
      const scale = Math.max(1, window.devicePixelRatio || 1)
      const pixelWidth = Math.round(width * scale)
      const pixelHeight = Math.round(height * scale)
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth
        canvas.height = pixelHeight
      }
      context.setTransform(scale, 0, 0, scale, 0, 0)
      context.clearRect(0, 0, width, height)
      const styles = getComputedStyle(canvas)
      const border = styles.getPropertyValue('--border-strong').trim()
      const accent = styles.getPropertyValue('--accent-fill').trim()
      const success = styles.getPropertyValue('--success').trim()
      const muted = styles.getPropertyValue('--text-muted').trim()

      context.beginPath()
      context.moveTo(0, height / 2)
      context.lineTo(width, height / 2)
      context.strokeStyle = border
      context.globalAlpha = 0.55
      context.lineWidth = 1
      context.stroke()

      const points = pointsRef.current
      const startSlot = tunerTraceLength - points.length
      let drawing = false
      context.beginPath()
      points.forEach((point, index) => {
        if (!point.voiced) {
          drawing = false
          return
        }
        const slot = startSlot + index
        const x = (slot / (tunerTraceLength - 1)) * width
        const y =
          height / 2 -
          (Math.max(-50, Math.min(50, point.cents)) / 100) * height
        if (drawing) context.lineTo(x, y)
        else context.moveTo(x, y)
        drawing = true
      })
      context.globalAlpha = 0.9
      context.strokeStyle = latestRef.current.inTune ? success : accent
      context.lineWidth = 1.75
      context.lineJoin = 'round'
      context.lineCap = 'round'
      context.stroke()

      const latest = points.at(-1)
      if (latest?.voiced) {
        const y =
          height / 2 -
          (Math.max(-50, Math.min(50, latest.cents)) / 100) * height
        context.beginPath()
        context.arc(
          width - 2.5,
          y,
          2 + latest.strength * 2,
          0,
          Math.PI * 2,
        )
        context.fillStyle = latestRef.current.inTune ? success : accent
        context.globalAlpha = 1
        context.fill()
      } else if (points.length > 0) {
        context.fillStyle = muted
      }

      canvas.dataset.pointCount = String(points.length)
      canvas.dataset.voicedCount = String(
        points.filter((point) => point.voiced).length,
      )
      canvas.dataset.lastCents = latest?.voiced
        ? latest.cents.toFixed(1)
        : ''
    }

    const resizeObserver = new ResizeObserver(draw)
    resizeObserver.observe(canvas)
    if (!active) {
      pointsRef.current = []
      draw()
      return () => resizeObserver.disconnect()
    }

    const update = (now: number) => {
      if (now - lastSampleAt >= 50) {
        lastSampleAt = now
        pointsRef.current = [
          ...pointsRef.current,
          latestRef.current,
        ].slice(-tunerTraceLength)
        draw()
      }
      animationFrame = requestAnimationFrame(update)
    }
    animationFrame = requestAnimationFrame(update)
    return () => {
      cancelAnimationFrame(animationFrame)
      resizeObserver.disconnect()
    }
  }, [active])

  return (
    <canvas
      ref={canvasRef}
      className="tuner-trace-canvas"
      data-point-count="0"
      data-voiced-count="0"
      data-last-cents=""
      aria-hidden="true"
    />
  )
}

function InputToggle({
  active,
  activeLabel,
  idleLabel,
  onClick,
}: {
  active: boolean
  activeLabel: string
  idleLabel: string
  onClick: () => void
}) {
  return (
    <button
      className={`live-input-toggle${active ? ' is-active' : ''}`}
      type="button"
      aria-label={active ? activeLabel : idleLabel}
      aria-pressed={active}
      onClick={onClick}
    >
      {active ? <Square aria-hidden="true" /> : <Play aria-hidden="true" />}
      <span>{active ? activeLabel : idleLabel}</span>
    </button>
  )
}

export function TunerWorkspace({
  controller,
  onBack,
  t,
}: WorkspaceProps) {
  const [targetMidi, setTargetMidi] = useState<number | null>(null)
  const [confirmationCount, setConfirmationCount] = useState(0)
  const [confirmedCueTarget, setConfirmedCueTarget] = useState<string | null>(
    null,
  )
  const confirmationContextRef = useRef<AudioContext | null>(null)
  const inTuneSinceRef = useRef(0)
  const inTuneTargetRef = useRef<string | null>(null)
  const confirmedTargetRef = useRef<string | null>(null)
  const active =
    controller.status === 'listening' && controller.mode === 'tuner'
  const instrument = tunerInstrument(controller.tunerInstrument)
  const target = instrument.strings.find(
    (candidate) => candidate.midi === targetMidi,
  )
  const automaticReading = controller.reading
    ? tunerReadingForNearestTarget(
        controller.reading,
        instrument.strings.map((string) => string.midi),
      )
    : null
  const reading =
    controller.reading && targetMidi !== null
      ? tunerReadingForTarget(controller.reading, targetMidi)
      : automaticReading ?? controller.reading
  const cents = reading?.cents ?? 0
  const signalStrength = normalizedInputLevel(controller.level)
  const inTune = Boolean(reading && Math.abs(cents) <= 3)
  const cueTarget = reading
    ? `${instrument.id}:${targetMidi ?? reading.midi}`
    : null
  const confirmed =
    active &&
    inTune &&
    cueTarget !== null &&
    confirmedCueTarget === cueTarget
  const stateLabel = !active
    ? t('调音器已停止')
    : !reading
      ? t('等待音频输入')
      : inTune
        ? confirmed
          ? t('已调准')
          : t('保持稳定')
        : cents < 0
          ? t('偏低')
          : t('偏高')
  const noteLabel = reading
    ? `${reading.note}${reading.octave}`
    : target?.note ?? '--'
  const meterStyle = {
    '--tuner-position': `${50 + Math.max(-50, Math.min(50, cents))}%`,
    '--tuner-signal-height': `${54 + signalStrength * 12}px`,
  } as CSSProperties

  const prepareConfirmationAudio = () => {
    const context =
      confirmationContextRef.current?.state === 'closed'
        ? new AudioContext({ latencyHint: 'interactive' })
        : confirmationContextRef.current ??
          new AudioContext({ latencyHint: 'interactive' })
    confirmationContextRef.current = context
    if (context.state !== 'running') {
      void context.resume().catch(() => undefined)
    }
  }

  useEffect(() => {
    const cueReady =
      active &&
      cueTarget !== null &&
      reading !== null &&
      reading.confidence >= 0.78 &&
      signalStrength >= 0.04 &&
      Math.abs(cents) <= 3
    if (!cueReady) {
      inTuneSinceRef.current = 0
      inTuneTargetRef.current = cueTarget
      if (!reading || Math.abs(cents) > 5) {
        confirmedTargetRef.current = null
        const resetFrame = requestAnimationFrame(() => {
          setConfirmedCueTarget(null)
        })
        return () => cancelAnimationFrame(resetFrame)
      }
      return
    }
    if (inTuneTargetRef.current !== cueTarget) {
      inTuneTargetRef.current = cueTarget
      inTuneSinceRef.current = performance.now()
      confirmedTargetRef.current = null
      return
    }
    if (inTuneSinceRef.current === 0) {
      inTuneSinceRef.current = performance.now()
      return
    }
    if (
      confirmedTargetRef.current === cueTarget ||
      performance.now() - inTuneSinceRef.current < tunerConfirmationHoldMs
    ) {
      return
    }
    confirmedTargetRef.current = cueTarget
    const context =
      confirmationContextRef.current?.state === 'closed'
        ? new AudioContext({ latencyHint: 'interactive' })
        : confirmationContextRef.current ??
          new AudioContext({ latencyHint: 'interactive' })
    confirmationContextRef.current = context
    void context
      .resume()
      .then(() => {
        playTunerConfirmation(context)
        setConfirmedCueTarget(cueTarget)
        setConfirmationCount((count) => count + 1)
      })
      .catch(() => {
        confirmedTargetRef.current = null
        setConfirmedCueTarget(null)
      })
  }, [
    active,
    cents,
    cueTarget,
    reading,
    signalStrength,
  ])

  useEffect(
    () => () => {
      if (confirmationContextRef.current) {
        void confirmationContextRef.current.close()
        confirmationContextRef.current = null
      }
    },
    [],
  )

  const selectInstrument = (instrumentId: TunerInstrumentId) => {
    setTargetMidi(null)
    setConfirmedCueTarget(null)
    controller.setTunerInstrument(instrumentId)
  }

  return (
    <section className="live-tool tuner-workspace" aria-labelledby="tuner-title">
      <header>
        <button
          className="practice-back-button"
          type="button"
          aria-label={t('返回分析')}
          title={t('返回分析')}
          onClick={onBack}
        >
          <ArrowLeft aria-hidden="true" />
        </button>
        <div>
          <span className="eyebrow">{t('音频输入')}</span>
          <h2 id="tuner-title">{t('调音器')}</h2>
        </div>
        <InputToggle
          active={active}
          activeLabel={t('停止调音')}
          idleLabel={t('开始调音')}
          onClick={() => {
            if (active) {
              controller.stop()
              return
            }
            confirmedTargetRef.current = null
            setConfirmedCueTarget(null)
            prepareConfirmationAudio()
            void controller.start('tuner')
          }}
        />
      </header>

      <div
        className={`tuner-stage${inTune ? ' is-in-tune' : ''}${
          confirmed ? ' is-confirmed' : ''
        }${signalStrength > 0 ? ' has-signal' : ''}`}
        data-confirmations={confirmationCount}
        data-confirmed={confirmed}
        style={meterStyle}
      >
        <div
          className="tuner-instrument-tabs"
          role="tablist"
          aria-label={t('选择调音乐器')}
        >
          {TUNER_INSTRUMENTS.map((candidate) => {
            const selected = candidate.id === instrument.id
            return (
              <button
                className={selected ? 'is-active' : ''}
                type="button"
                role="tab"
                aria-selected={selected}
                tabIndex={selected ? 0 : -1}
                onClick={() => selectInstrument(candidate.id)}
                key={candidate.id}
              >
                {t(candidate.label)}
              </button>
            )
          })}
        </div>

        <div className="tuner-readout">
          <span>
            {target
              ? `${target.string}${t('弦')} · ${target.note}`
              : t('自动识别')}
          </span>
          <div className="tuner-note">
            <strong className={!reading && !target ? 'is-empty' : ''}>
              {noteLabel}
            </strong>
            <small>
              {reading ? `${reading.frequency.toFixed(2)} Hz` : '-- Hz'}
            </small>
          </div>
          <b aria-live="polite">
            {confirmed ? <Volume2 aria-hidden="true" /> : null}
            {stateLabel}
          </b>
        </div>

        <div className="tuner-meter">
          <div className="tuner-meter-labels" aria-hidden="true">
            <span>{t('偏低')}</span>
            <strong>
              {reading
                ? `${cents >= 0 ? '+' : ''}${cents.toFixed(1)} cent`
                : '0.0 cent'}
            </strong>
            <span>{t('偏高')}</span>
          </div>
          <div
            className="tuner-scale"
            aria-label={t('音分偏差')}
            aria-valuemin={-50}
            aria-valuemax={50}
            aria-valuenow={Number(cents.toFixed(1))}
            role="meter"
          >
            <div aria-hidden="true">
              {Array.from({ length: 21 }, (_, index) => {
                const value = index * 5 - 50
                return (
                  <i
                    className={
                      value === 0
                        ? 'is-center'
                        : value % 25 === 0
                          ? 'is-major'
                          : ''
                    }
                    key={value}
                  />
                )
              })}
            </div>
            <span className="tuner-lock-zone" aria-hidden="true" />
            <b aria-hidden="true" />
          </div>
          <div className="tuner-scale-values" aria-hidden="true">
            <span>-50</span>
            <span>-25</span>
            <span>0</span>
            <span>+25</span>
            <span>+50</span>
          </div>
        </div>

        <div
          className="tuner-trace"
          aria-label={t('声音轨迹')}
          data-active={active}
        >
          <div className="tuner-trace-heading">
            <span>{t('声音轨迹')}</span>
            <b>
              {controller.level > 0
                ? `${Math.max(-72, 20 * Math.log10(controller.level)).toFixed(1)} dB`
                : '-- dB'}
            </b>
          </div>
          <TunerTraceCanvas
            active={active}
            cents={cents}
            strength={signalStrength}
            voiced={reading !== null}
            inTune={inTune}
          />
        </div>

        <div className="tuner-telemetry">
          <span>
            <Gauge aria-hidden="true" />
            A4 440 Hz
          </span>
          <span>
            <Activity aria-hidden="true" />
            {reading ? `${Math.round(reading.confidence * 100)}%` : '--'}
          </span>
          <div className="input-level">
            <Mic aria-hidden="true" />
            <i>
              <b
                style={{
                  width: `${signalStrength * 100}%`,
                }}
              />
            </i>
          </div>
        </div>

        <div className="tuner-targets">
          <div>
            <strong>{t('目标弦')}</strong>
            <small>
              {t(instrument.label)} · {t('标准调弦')}
            </small>
          </div>
          <div className="tuner-strings" aria-label={t('标准调弦')}>
            <button
              className={targetMidi === null ? 'is-active' : ''}
              type="button"
              aria-pressed={targetMidi === null}
              onClick={() => setTargetMidi(null)}
            >
              <span>AUTO</span>
              <small>{t('自动')}</small>
            </button>
            {instrument.strings.map((candidate) => {
              const detected =
                reading &&
                reading.midi === candidate.midi &&
                targetMidi === null
              const selected = targetMidi === candidate.midi
              return (
                <button
                  className={selected || detected ? 'is-active' : ''}
                  type="button"
                  aria-label={`${candidate.string}${t('弦')} ${candidate.note}`}
                  aria-pressed={selected}
                  key={candidate.midi}
                  onClick={() => setTargetMidi(candidate.midi)}
                >
                  <span>{candidate.note}</span>
                  <small>{midiFrequency(candidate.midi).toFixed(1)}</small>
                </button>
              )
            })}
          </div>
        </div>
      </div>
      {controller.error ? (
        <p className="live-input-error" role="alert">
          {controller.error}
        </p>
      ) : null}
    </section>
  )
}

export function LiveTranscriptionWorkspace({
  controller,
  onBack,
  t,
}: WorkspaceProps) {
  const active =
    controller.status === 'listening' &&
    controller.mode === 'transcription'
  const notes = controller.notes.slice(-16)
  const current = notes.at(-1)
  return (
    <section
      className="live-tool live-transcription-workspace"
      aria-labelledby="live-transcription-title"
    >
      <header>
        <button
          className="practice-back-button"
          type="button"
          aria-label={t('返回分析')}
          title={t('返回分析')}
          onClick={onBack}
        >
          <ArrowLeft aria-hidden="true" />
        </button>
        <div>
          <span className="eyebrow">{t('音频输入')}</span>
          <h2 id="live-transcription-title">{t('实时记谱')}</h2>
        </div>
        <div className="live-tool-actions">
          <button
            className="icon-button"
            type="button"
            aria-label={t('清空实时曲谱')}
            title={t('清空实时曲谱')}
            disabled={controller.notes.length === 0}
            onClick={controller.clear}
          >
            <Trash2 aria-hidden="true" />
          </button>
          <InputToggle
            active={active}
            activeLabel={t('停止实时记谱')}
            idleLabel={t('开始实时记谱')}
            onClick={() =>
              active
                ? controller.stop()
                : void controller.start('transcription')
            }
          />
        </div>
      </header>

      <div className="live-transcription-status">
        <span>
          <Radio aria-hidden="true" />
          {active ? t('正在监听') : t('等待音频输入')}
        </span>
        <strong>{current ? `${current.note}${current.octave}` : '--'}</strong>
        <small>
          {controller.notes.length} {t('个音符')}
        </small>
        <span>
          <Volume2 aria-hidden="true" />
          {Math.round(Math.min(1, controller.level * 10) * 100)}%
        </span>
      </div>

      <div className="live-tab" aria-label={t('实时六线谱')}>
        {([1, 2, 3, 4, 5, 6] as const).map((string) => (
          <div key={string}>
            <span>{string}</span>
            <i>
              {Array.from({ length: 16 }, (_, index) => {
                const note = notes[index]
                return (
                  <b
                    className={note?.string === string ? 'has-note' : ''}
                    key={index}
                  >
                    {note?.string === string ? note.fret : ''}
                  </b>
                )
              })}
            </i>
          </div>
        ))}
      </div>

      <footer className="live-note-strip">
        <Guitar aria-hidden="true" />
        <div>
          {notes.map((note) => (
            <span key={note.id}>
              <strong>{note.note}{note.octave}</strong>
              <small>{note.string}{t('弦')} {note.fret}{t('品')}</small>
            </span>
          ))}
        </div>
      </footer>
      {controller.error ? (
        <p className="live-input-error" role="alert">
          {controller.error}
        </p>
      ) : null}
    </section>
  )
}
