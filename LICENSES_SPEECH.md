# Speech-layer licenses & obligations

The speech layer pulls in third-party components with differing licenses. The
shippable application (`app/`) is kept free of copyleft by **process isolation**:
all GPL code lives in the `speech/` package and is invoked across a process
boundary (`python -m speech.cli`), never linked into the app process.

| Component | Use | License | Obligation / handling |
|---|---|---|---|
| **Praat / praat-parselmouth** | F0/intensity extraction | **GPL** (copyleft) | In `speech/` ONLY; run as a separate process (subprocess via `speech.cli`). The proprietary `app/` never imports it. If the `speech/` service is distributed, GPL terms apply to that service. |
| **de Jong & Wempe syllable-nuclei method** | speech/articulation rate, pauses | **GPL** (Praat script lineage) | Reimplemented in `speech/fluency.py`; same process isolation as Parselmouth. |
| **NumPy** | array math | BSD-3 | Permissive; attribution in distribution notices. |
| **soundfile (libsndfile)** | WAV I/O | BSD-3 / LGPL (libsndfile) | Permissive; LGPL libsndfile is dynamically linked via the wheel. |
| **faster-whisper + Whisper weights** | real ASR (optional adapter) | **MIT** | Permissive. Off by default (scripted provider is the active path); weights are a model **download** (not bundled). |
| **Silero VAD** | client trim/endpoint (optional) | **MIT** | Permissive; on-device ONNX, scaffolded in `recorder.js`. |
| **Montreal Forced Aligner (MFA)** | phoneme alignment (Stage 2) | code **MIT**, **model weights CC BY 4.0** | Not downloaded in this slice. When used, **attribution required** for the CC BY weights (record in app credits). |
| **wav2vec2-xlsr-53-espeak-cv-ft** | Spanish phoneme posteriors → GOP (Stage 2) | **Apache-2.0** | Permissive; scaffolded only, not shipped (phoneme scores gated off). |
| **GOPT** | pronunciation-scoring head (Stage 2) | **BSD-3** | Permissive; Stage 2 scaffold. |
| **E2E-R** | SSL scoring comparator (Stage 2) | code license **must be verified at integration** (paper is CC BY-NC-ND) | Do not vendor until code license confirmed. |
| **openSMILE** | (NOT USED) | research-only; commercial needs paid license | **Excluded** from shippable code by policy; we use Parselmouth/NumPy instead. |
| **spaCy-es** | clause parsing (recommended) | MIT | Would not build on this Python/platform; replaced by a deterministic rule-based clause segmenter (`speech/clauses.py`). MIT spaCy is a drop-in upgrade. |
| **Azure Pronunciation Assessment / Speechace** | calibration oracle (optional) | commercial, per-use + data-processing terms | Behind an **API-key-gated adapter**, inactive without a key. When enabled, audio is sent to a third party — requires consent and DPA review. Prosody/unscripted scoring is en-US only for Azure; Speechace supports es-ES/es-MX. |

## Net effect on the shippable app
- `app/` (the proprietary application) depends only on permissive licenses.
- All copyleft (GPL) is confined to the separate `speech/` process and reached via
  IPC (`subprocess`), the standard GPL-isolation pattern.
- No openSMILE. No bundled model weights. No commercial-API calls without an
  explicitly configured key and user consent.
