# Guitar Tab Studio v0.1.0

This is the first public MVP release of Guitar Tab Studio: an AI-assisted
guitar and bass transcription, correction, playback, and practice workspace.
Automatic notation is deliberately presented as an experimental draft rather
than an accuracy claim.

## Highlights

- Import local audio or video, supported public links, and guitar-score images
  or PDFs.
- Generate an editable project with chords, rhythm, continuous TAB, technique
  candidates, and separated instrument tracks.
- Correct chords, rhythm, string, fret, and technique while preserving
  immutable project revisions and restore history.
- Practice with synchronized playback, speed control, measure loops, count-in,
  rhythm backing, an independent metronome and editable drum machine.
- Use the multi-instrument tuner and first-stage microphone live
  transcription without overwriting a reviewed project score.
- Mute, solo, and mix vocals, guitar, bass, drums, keys, and other instruments.
- Export PDF, complete project files, backups, and local diagnostics.
- Run the same React workspace through the Web API or the sandboxed Electron
  desktop runtime with local SQLite storage and a frozen Python Worker.

## Model Status

- The default transcription backend remains Basic Pitch with deterministic
  fingering, beat, chord, and technique post-processing.
- Generated notation remains marked as an experimental draft and requires
  human review.
- Research providers and weights remain hidden by default and retain their
  separate license and model-gate requirements.
- Production accuracy gates continue after this release and do not retroactively
  change frozen v0.1.0 projects.

## Cross-Platform Downloads

- macOS 14+ on Apple Silicon: DMG installer and ZIP archive.
- Windows 11 x64: NSIS installer and ZIP archive.
- Update metadata and blockmaps for both desktop platforms.
- Source TAR.GZ, these release notes, and `SHA256SUMS`.

The tag workflow rebuilds the application, Python sidecar, FFmpeg, and audited
sidecar manifest independently on macOS and Windows before the Release is
created.

## Known Limitations

- Installers are unsigned and not notarized. macOS Gatekeeper and Windows
  SmartScreen may display warnings.
- AI-generated chords, rhythm, TAB, fingering, and techniques can be wrong and
  must be checked against the original audio.
- Public-link import can fail because of platform login, region, network,
  format, or DRM restrictions.
- Research models are experimental, hidden by default, and subject to their
  individual licenses.
- Real-user song acceptance continues after v0.1.0 and will drive the `0.1.x`
  correction and usability releases.

## Verification

- Core, API, and desktop suites: 215 checks passed; Web lint passed.
- Browser E2E: 133 checks passed and 19 platform-dependent checks skipped.
- Licensed MVP matrix: 12 AG-PT-set and Guitar-TECHS samples passed provenance,
  SHA-256, correction, save, synthesized playback, and PDF-export checks.
- Python lint and syntax compilation passed; optical score import passed.
- Production dependency audit passed with zero known vulnerabilities.
- The frozen macOS arm64 Worker passed runtime and MP3 decode smoke checks.
- The macOS DMG was mounted and its packaged Worker was executed successfully.
- The tag workflow repeats the full checks and packages macOS arm64 and Windows
  x64 before publication.

## Downloads

- Choose the DMG or ZIP for macOS Apple Silicon.
- Choose the NSIS `.exe` or ZIP for Windows x64.
- Verify every downloaded asset against `SHA256SUMS`.
