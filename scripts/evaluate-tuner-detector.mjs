import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  detectFundamentalFrequency,
  detectTunerFrequency,
  midiFrequency,
  TunerSignalTracker,
  tunerReading,
} from '../packages/core/dist/index.js'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const labelsPath = path.join(
  root,
  'apps/api/data/training/governed-v1/guitar-techs-position-validation.jsonl',
)
const targetMidis = [40, 45, 50, 55, 59, 64]
const midiByString = new Map([
  [1, 64],
  [2, 59],
  [3, 55],
  [4, 50],
  [5, 45],
  [6, 40],
])
const analyserSize = 8192
const frameSeconds = 0.05
const preRollSeconds = 0.25
const evaluationSeconds = 2

function quantile(values, ratio) {
  if (values.length === 0) return Number.NaN
  const sorted = [...values].sort((left, right) => left - right)
  const index = Math.min(
    sorted.length - 1,
    Math.max(0, Math.ceil(sorted.length * ratio) - 1),
  )
  return sorted[index]
}

function median(values) {
  if (values.length === 0) return Number.NaN
  const sorted = [...values].sort((left, right) => left - right)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 0
    ? (sorted[middle - 1] + sorted[middle]) / 2
    : sorted[middle]
}

function percentage(value) {
  return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '--'
}

function milliseconds(value) {
  return Number.isFinite(value) ? `${Math.round(value * 1000)}ms` : '--'
}

function cents(value) {
  return Number.isFinite(value) ? `${value.toFixed(1)}c` : '--'
}

function frameLevel(samples) {
  let mean = 0
  for (const sample of samples) mean += sample
  mean /= samples.length
  let energy = 0
  for (const sample of samples) energy += (sample - mean) ** 2
  return Math.sqrt(energy / samples.length)
}

class WavReader {
  constructor(filename) {
    this.filename = filename
    this.fd = fs.openSync(filename, 'r')
    const header = Buffer.alloc(12)
    fs.readSync(this.fd, header, 0, header.length, 0)
    if (
      header.toString('ascii', 0, 4) !== 'RIFF' ||
      header.toString('ascii', 8, 12) !== 'WAVE'
    ) {
      throw new Error(`Unsupported WAV container: ${filename}`)
    }

    let position = 12
    let format
    let data
    const chunkHeader = Buffer.alloc(8)
    while (!format || !data) {
      const bytesRead = fs.readSync(
        this.fd,
        chunkHeader,
        0,
        chunkHeader.length,
        position,
      )
      if (bytesRead !== chunkHeader.length) break
      const chunkId = chunkHeader.toString('ascii', 0, 4)
      const chunkSize = chunkHeader.readUInt32LE(4)
      const chunkData = position + 8
      if (chunkId === 'fmt ') {
        const bytes = Buffer.alloc(chunkSize)
        fs.readSync(this.fd, bytes, 0, chunkSize, chunkData)
        format = {
          audioFormat: bytes.readUInt16LE(0),
          channels: bytes.readUInt16LE(2),
          sampleRate: bytes.readUInt32LE(4),
          blockAlign: bytes.readUInt16LE(12),
          bitsPerSample: bytes.readUInt16LE(14),
        }
      } else if (chunkId === 'data') {
        data = { offset: chunkData, size: chunkSize }
      }
      position = chunkData + chunkSize + (chunkSize % 2)
    }
    if (!format || !data) {
      throw new Error(`Incomplete WAV file: ${filename}`)
    }
    if (![1, 3].includes(format.audioFormat)) {
      throw new Error(
        `Unsupported WAV encoding ${format.audioFormat}: ${filename}`,
      )
    }
    this.format = format
    this.data = data
    this.frameCount = Math.floor(data.size / format.blockAlign)
  }

  close() {
    fs.closeSync(this.fd)
  }

  sampleAt(buffer, offset) {
    const { audioFormat, bitsPerSample } = this.format
    if (audioFormat === 3 && bitsPerSample === 32) {
      return buffer.readFloatLE(offset)
    }
    if (bitsPerSample === 8) {
      return (buffer.readUInt8(offset) - 128) / 128
    }
    if (bitsPerSample === 16) {
      return buffer.readInt16LE(offset) / 32768
    }
    if (bitsPerSample === 24) {
      const unsigned =
        buffer[offset] |
        (buffer[offset + 1] << 8) |
        (buffer[offset + 2] << 16)
      const signed =
        unsigned & 0x800000 ? unsigned - 0x1000000 : unsigned
      return signed / 8388608
    }
    if (bitsPerSample === 32) {
      return buffer.readInt32LE(offset) / 2147483648
    }
    throw new Error(
      `Unsupported ${bitsPerSample}-bit WAV: ${this.filename}`,
    )
  }

  readMonoWindow(endSeconds, length) {
    const output = new Float32Array(length)
    const endFrame = Math.round(endSeconds * this.format.sampleRate)
    const requestedStart = endFrame - length
    const firstFrame = Math.max(0, requestedStart)
    const lastFrame = Math.min(this.frameCount, endFrame)
    const framesToRead = Math.max(0, lastFrame - firstFrame)
    if (framesToRead === 0) return output

    const bytes = Buffer.alloc(framesToRead * this.format.blockAlign)
    fs.readSync(
      this.fd,
      bytes,
      0,
      bytes.length,
      this.data.offset + firstFrame * this.format.blockAlign,
    )
    const outputOffset = firstFrame - requestedStart
    const bytesPerSample = this.format.bitsPerSample / 8
    for (let frame = 0; frame < framesToRead; frame += 1) {
      let sum = 0
      for (let channel = 0; channel < this.format.channels; channel += 1) {
        sum += this.sampleAt(
          bytes,
          frame * this.format.blockAlign + channel * bytesPerSample,
        )
      }
      output[outputOffset + frame] = sum / this.format.channels
    }
    return output
  }
}

function legacyDetector(samples, sampleRate) {
  const frequencies = targetMidis.map(midiFrequency)
  const rangeMargin = 2 ** (480 / 1200)
  return detectFundamentalFrequency(
    samples,
    sampleRate,
    Math.min(...frequencies) / rangeMargin,
    Math.max(...frequencies) * rangeMargin,
    frequencies,
    0.00018,
    420,
  )
}

function evaluateEvent(reader, event, detector, gain) {
  const targetMidi = midiByString.get(event.string)
  if (targetMidi === undefined) {
    throw new Error(`Unknown guitar string ${event.string}`)
  }
  const tracker = new TunerSignalTracker()
  const start = Math.max(0, event.onset - preRollSeconds)
  const end = Math.min(event.offset, event.onset + evaluationSeconds)
  const frames = []
  let previousMidi
  let flips = 0

  for (
    let at = start + frameSeconds;
    at <= end + frameSeconds / 2;
    at += frameSeconds
  ) {
    const samples = reader.readMonoWindow(at, analyserSize)
    if (gain !== 1) {
      for (let index = 0; index < samples.length; index += 1) {
        samples[index] *= gain
      }
    }
    const detection = detector(samples, reader.format.sampleRate)
    const rawReading = detection ? tunerReading(detection) : null
    const tracked = tracker.update(rawReading, frameLevel(samples), at)
    if (at + 1e-6 < event.onset + frameSeconds) continue
    if (
      tracked.reading &&
      previousMidi !== undefined &&
      tracked.reading.midi !== previousMidi
    ) {
      flips += 1
    }
    if (tracked.reading) previousMidi = tracked.reading.midi
    frames.push({
      at,
      rawMidi: rawReading?.midi,
      midi: tracked.reading?.midi,
      cents: tracked.reading?.cents,
    })
  }

  const correct = frames.filter((frame) => frame.midi === targetMidi)
  const voiced = frames.filter((frame) => frame.midi !== undefined)
  const rawVoiced = frames.filter((frame) => frame.rawMidi !== undefined)
  const firstCorrect = correct[0]
  const correctCents = correct
    .map((frame) => frame.cents)
    .filter(Number.isFinite)
  const centerCents = median(correctCents)
  const jitter = correctCents.map((value) => Math.abs(value - centerCents))
  const firstCorrectIndex = firstCorrect ? frames.indexOf(firstCorrect) : -1
  const postAcquireFrames =
    firstCorrectIndex >= 0 ? frames.slice(firstCorrectIndex) : []
  const dropouts = postAcquireFrames.filter(
    (frame) => frame.midi === undefined,
  ).length

  return {
    targetMidi,
    acquisition: firstCorrect
      ? Math.max(0, firstCorrect.at - event.onset)
      : Number.NaN,
    targetCoverage: correct.length / Math.max(1, frames.length),
    voicedAccuracy: correct.length / Math.max(1, voiced.length),
    rawAccuracy:
      rawVoiced.filter((frame) => frame.rawMidi === targetMidi).length /
      Math.max(1, rawVoiced.length),
    dropoutRate:
      dropouts / Math.max(1, postAcquireFrames.length),
    jitter,
    flips,
    missed: !firstCorrect,
  }
}

function aggregate(rows) {
  const acquisitions = rows
    .map((row) => row.acquisition)
    .filter(Number.isFinite)
  const jitters = rows.flatMap((row) => row.jitter)
  return {
    events: rows.length,
    missed: rows.filter((row) => row.missed).length,
    acquisitionMedian: median(acquisitions),
    acquisitionP95: quantile(acquisitions, 0.95),
    targetCoverage: median(rows.map((row) => row.targetCoverage)),
    voicedAccuracy: median(rows.map((row) => row.voicedAccuracy)),
    rawAccuracy: median(rows.map((row) => row.rawAccuracy)),
    dropoutRate: median(rows.map((row) => row.dropoutRate)),
    jitterMedian: median(jitters),
    jitterP95: quantile(jitters, 0.95),
    flips: rows.reduce((sum, row) => sum + row.flips, 0),
  }
}

function printSummary(name, source, summary) {
  console.log(
    [
      name.padEnd(8),
      source.padEnd(11),
      String(summary.events).padStart(2),
      String(summary.missed).padStart(2),
      milliseconds(summary.acquisitionMedian).padStart(6),
      milliseconds(summary.acquisitionP95).padStart(6),
      percentage(summary.targetCoverage).padStart(7),
      percentage(summary.voicedAccuracy).padStart(7),
      percentage(summary.rawAccuracy).padStart(7),
      percentage(summary.dropoutRate).padStart(7),
      cents(summary.jitterMedian).padStart(6),
      cents(summary.jitterP95).padStart(6),
      String(summary.flips).padStart(3),
    ].join('  '),
  )
}

const labelRows = fs
  .readFileSync(labelsPath, 'utf8')
  .trim()
  .split(/\n/u)
  .map((line) => JSON.parse(line))
  .filter((row) => row.track_id.includes('-P2-pick-'))

const detectors = [
  { name: 'legacy', run: legacyDetector },
  {
    name: 'current',
    run: (samples, sampleRate) =>
      detectTunerFrequency(samples, sampleRate, targetMidis),
  },
]
const profiles = [
  { name: 'normal', gain: 1 },
  { name: 'quiet', gain: 0.01 },
]
const results = []

for (const labelRow of labelRows) {
  const audioPath = path.resolve(path.dirname(labelsPath), labelRow.audio)
  const source = labelRow.track_id.endsWith('directinput')
    ? 'direct'
    : 'mic'
  const reader = new WavReader(audioPath)
  try {
    const events = labelRow.events.filter(
      (event) => event.fret === 0 && event.offset - event.onset >= 0.5,
    )
    for (const profile of profiles) {
      for (const detector of detectors) {
        const rows = events.map((event) =>
          evaluateEvent(reader, event, detector.run, profile.gain),
        )
        results.push({
          detector: detector.name,
          profile: profile.name,
          source,
          rows,
        })
      }
    }
  } finally {
    reader.close()
  }
}

console.log('Tuner real-audio benchmark: Guitar-TECHS P2 open strings')
console.log(
  'detector  source         n  miss  med     p95     cover    voiced   raw      drops    jit50   jit95  flip',
)
for (const result of results) {
  printSummary(
    result.detector,
    `${result.source}-${result.profile}`,
    aggregate(result.rows),
  )
}
for (const profile of profiles) {
  for (const detector of detectors) {
    const rows = results
      .filter(
        (result) =>
          result.detector === detector.name &&
          result.profile === profile.name,
      )
      .flatMap((result) => result.rows)
    printSummary(
      detector.name,
      `all-${profile.name}`,
      aggregate(rows),
    )
  }
}
