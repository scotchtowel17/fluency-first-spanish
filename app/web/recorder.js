// recorder.js — client-side speech capture for the Fluency-First Spanish speech layer (SL-1).
//
// Self-contained ES module. No build step, no dependencies. Import with:
//   import { Recorder, renderPitchContour, renderStressMarks, renderPaceMeter,
//            mountRerecordButton, SileroVAD } from "/static/recorder.js";
//
// Responsibilities (per the speech-layer spec):
//   - Capture mono Float32 audio via getUserMedia + AudioWorklet (ScriptProcessorNode fallback).
//   - Push-to-talk and full-utterance capture; start()/stop().
//   - stop() returns a 16 kHz mono 16-bit PCM WAV Blob (linear-resampled from the device
//     AudioContext sample rate, e.g. 48000 -> 16000), with a correct 44-byte WAV header.
//   - "high-fidelity" mode disables browser DSP (echoCancellation / noiseSuppression /
//     autoGainControl) because that DSP distorts pitch and amplitude — bad for F0/prosody.
//   - uploadTo() POSTs the WAV to the speech endpoint as multipart/form-data (or base64 JSON)
//     and returns parsed JSON.
//   - Pure-DOM/SVG UI render helpers for the analysis results (pitch contour, stress marks,
//     pace meter) and a re-record button helper.
//   - A scaffold (not wired) for optional on-device Silero VAD via ONNX Runtime Web.
//
// SAFETY NOTE: This layer only captures audio. It never gates, scores, or judges on the client.
// Analysis happens server-side in the isolated speech/ process. Nothing here imports GPL code.

"use strict";

// ----------------------------------------------------------------------------
// Constants
// ----------------------------------------------------------------------------

export const TARGET_SAMPLE_RATE = 16000; // ASR + de Jong fluency expect 16 kHz mono.
const WAV_HEADER_BYTES = 44;
const PCM16_MAX = 0x7fff;
const PCM16_MIN = -0x8000;

// AudioWorklet processor source, injected as a Blob URL so this module stays single-file
// and build-free. It simply forwards mono Float32 frames to the main thread.
const WORKLET_SRC = `
class CaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0]) {
      // Copy: the underlying buffer is recycled by the engine after process() returns.
      this.port.postMessage(input[0].slice(0));
    }
    return true;
  }
}
registerProcessor('capture-processor', CaptureProcessor);
`;

// ----------------------------------------------------------------------------
// Recorder
// ----------------------------------------------------------------------------

/**
 * Records mic audio and produces a 16 kHz mono 16-bit PCM WAV Blob.
 *
 * @example
 *   const rec = new Recorder({ highFidelity: false });
 *   await rec.start();           // push-to-talk down / begin utterance
 *   // ... user speaks ...
 *   const wav = await rec.stop(); // -> Blob (audio/wav, 16 kHz mono)
 *   const json = await rec.uploadTo("/api/speech/analyze", wav, { target_text: "hola" });
 */
export class Recorder {
  /**
   * @param {Object} [opts]
   * @param {boolean} [opts.highFidelity=false] disable browser DSP for clean F0/prosody.
   * @param {number}  [opts.targetSampleRate=16000] output sample rate of the WAV.
   * @param {number}  [opts.maxSeconds=120] hard cap to bound memory on a stuck recording.
   */
  constructor(opts = {}) {
    this.highFidelity = !!opts.highFidelity;
    this.targetSampleRate = opts.targetSampleRate || TARGET_SAMPLE_RATE;
    this.maxSeconds = opts.maxSeconds || 120;

    this.recording = false;
    this._chunks = []; // Array<Float32Array> captured at the device sample rate.
    this._capturedSamples = 0;
    this._inputSampleRate = null;

    // Web Audio graph handles.
    this._stream = null;
    this._audioCtx = null;
    this._sourceNode = null;
    this._workletNode = null;
    this._scriptNode = null;
    this._silentSink = null;
    this._onWorkletMessage = null;
  }

  /** True while actively capturing. */
  get isRecording() {
    return this.recording;
  }

  /**
   * Toggle high-fidelity mode between recordings. Takes effect on the next start().
   * @param {boolean} on
   */
  setHighFidelity(on) {
    this.highFidelity = !!on;
  }

  /** getUserMedia audio constraints — DSP off in high-fidelity mode. */
  _audioConstraints() {
    const dsp = !this.highFidelity;
    return {
      channelCount: 1,
      echoCancellation: dsp,
      noiseSuppression: dsp,
      autoGainControl: dsp,
    };
  }

  /**
   * Acquire the mic and begin capturing. Idempotent-safe: throws if already recording.
   * @returns {Promise<void>}
   */
  async start() {
    if (this.recording) {
      throw new Error("Recorder.start(): already recording");
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("getUserMedia is not available in this browser/context (needs https).");
    }

    this._chunks = [];
    this._capturedSamples = 0;

    this._stream = await navigator.mediaDevices.getUserMedia({
      audio: this._audioConstraints(),
    });

    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) throw new Error("Web Audio API is not available in this browser.");
    this._audioCtx = new Ctx();
    // Some browsers start the context suspended until a user gesture.
    if (this._audioCtx.state === "suspended") {
      try {
        await this._audioCtx.resume();
      } catch (_e) {
        /* best effort */
      }
    }
    this._inputSampleRate = this._audioCtx.sampleRate;
    this._sourceNode = this._audioCtx.createMediaStreamSource(this._stream);

    const useWorklet =
      typeof AudioWorkletNode !== "undefined" &&
      this._audioCtx.audioWorklet &&
      typeof this._audioCtx.audioWorklet.addModule === "function";

    if (useWorklet) {
      await this._startWorklet();
    } else {
      this._startScriptProcessor();
    }

    this.recording = true;
  }

  /** AudioWorklet path (preferred — runs off the main thread). */
  async _startWorklet() {
    const blob = new Blob([WORKLET_SRC], { type: "application/javascript" });
    const url = URL.createObjectURL(blob);
    try {
      await this._audioCtx.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    this._workletNode = new AudioWorkletNode(this._audioCtx, "capture-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      channelCount: 1,
    });
    this._onWorkletMessage = (ev) => this._pushFrame(ev.data);
    this._workletNode.port.onmessage = this._onWorkletMessage;
    this._sourceNode.connect(this._workletNode);
    // Connect to destination so the graph is pulled; output is silent (no monitoring).
    this._workletNode.connect(this._audioCtx.destination);
  }

  /** ScriptProcessorNode fallback (deprecated API, but widely supported). */
  _startScriptProcessor() {
    const bufferSize = 4096;
    this._scriptNode = this._audioCtx.createScriptProcessor(bufferSize, 1, 1);
    this._scriptNode.onaudioprocess = (ev) => {
      const ch = ev.inputBuffer.getChannelData(0);
      this._pushFrame(ch.slice(0)); // copy; buffer is reused.
    };
    this._sourceNode.connect(this._scriptNode);
    // ScriptProcessorNode only fires while connected to destination. Route through a
    // muted gain node so nothing is audible.
    this._silentSink = this._audioCtx.createGain();
    this._silentSink.gain.value = 0;
    this._scriptNode.connect(this._silentSink);
    this._silentSink.connect(this._audioCtx.destination);
  }

  /** Append a captured Float32 frame, honoring the max-seconds cap. */
  _pushFrame(frame) {
    if (!this.recording && this._chunks.length === 0 && this._capturedSamples === 0) {
      // Frames may arrive in the brief window before `recording` is set true; keep them.
    }
    const capSamples = this.maxSeconds * (this._inputSampleRate || this.targetSampleRate);
    if (this._capturedSamples >= capSamples) return;
    this._chunks.push(frame);
    this._capturedSamples += frame.length;
  }

  /**
   * Stop capturing, tear down the audio graph, and return the recorded utterance as a
   * 16 kHz mono 16-bit PCM WAV Blob. Returns null if nothing was captured.
   * @returns {Promise<Blob|null>}
   */
  async stop() {
    if (!this.recording) {
      // Allow a tolerant stop() after teardown; just return whatever we have (likely null).
      return this._finalizeBlob();
    }
    this.recording = false;
    this._teardownGraph();
    return this._finalizeBlob();
  }

  /** Abort without producing a blob (e.g. consent withdrawn). Discards captured audio. */
  cancel() {
    this.recording = false;
    this._teardownGraph();
    this._chunks = [];
    this._capturedSamples = 0;
  }

  /** Disconnect/stop every Web Audio node and release the mic. */
  _teardownGraph() {
    try {
      if (this._workletNode) {
        this._workletNode.port.onmessage = null;
        this._workletNode.disconnect();
      }
    } catch (_e) {}
    try {
      if (this._scriptNode) {
        this._scriptNode.onaudioprocess = null;
        this._scriptNode.disconnect();
      }
    } catch (_e) {}
    try {
      if (this._silentSink) this._silentSink.disconnect();
    } catch (_e) {}
    try {
      if (this._sourceNode) this._sourceNode.disconnect();
    } catch (_e) {}
    try {
      if (this._stream) this._stream.getTracks().forEach((t) => t.stop());
    } catch (_e) {}
    try {
      if (this._audioCtx && this._audioCtx.state !== "closed") this._audioCtx.close();
    } catch (_e) {}

    this._workletNode = null;
    this._scriptNode = null;
    this._silentSink = null;
    this._sourceNode = null;
    this._stream = null;
    // Keep _inputSampleRate; needed to resample the captured chunks. _audioCtx is closed.
    this._audioCtx = null;
  }

  /** Concatenate, resample, encode → WAV Blob. */
  _finalizeBlob() {
    if (!this._chunks.length) return null;
    const merged = mergeFloat32(this._chunks, this._capturedSamples);
    const inRate = this._inputSampleRate || this.targetSampleRate;
    const resampled = resampleLinear(merged, inRate, this.targetSampleRate);
    const wav = encodeWav16(resampled, this.targetSampleRate);
    // Free references; the caller now owns the Blob.
    this._chunks = [];
    this._capturedSamples = 0;
    return wav;
  }

  /**
   * Upload a WAV Blob to the speech endpoint.
   *
   * @param {string} url endpoint, e.g. "/api/speech/analyze".
   * @param {Blob} wavBlob result of stop().
   * @param {Object} [fields] extra form fields (e.g. { learner_id, target_text, kc_id }).
   * @param {Object} [opts]
   * @param {"multipart"|"base64"} [opts.mode="multipart"] transport encoding.
   * @param {string} [opts.fileField="audio"] form field name for the file (multipart).
   * @param {string} [opts.filename="utterance.wav"] filename to send.
   * @param {Object} [opts.headers] extra request headers.
   * @returns {Promise<Object>} parsed JSON response.
   */
  async uploadTo(url, wavBlob, fields = {}, opts = {}) {
    if (!wavBlob) throw new Error("uploadTo(): no WAV blob (did you call stop()?)");
    const mode = opts.mode || "multipart";

    let res;
    if (mode === "base64") {
      const b64 = await blobToBase64(wavBlob);
      const body = JSON.stringify({
        audio_base64: b64,
        encoding: "wav",
        sample_rate: this.targetSampleRate,
        ...fields,
      });
      res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
        body,
      });
    } else {
      const fd = new FormData();
      fd.append(
        opts.fileField || "audio",
        wavBlob,
        opts.filename || "utterance.wav"
      );
      Object.entries(fields).forEach(([k, v]) => fd.append(k, String(v)));
      // NOTE: do NOT set Content-Type for FormData — the browser adds the multipart boundary.
      res = await fetch(url, {
        method: "POST",
        headers: { ...(opts.headers || {}) },
        body: fd,
      });
    }

    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(`uploadTo ${url} -> ${res.status}: ${txt}`);
    }
    return res.json();
  }
}

// ----------------------------------------------------------------------------
// DSP helpers (pure functions; deterministic; unit-testable in isolation)
// ----------------------------------------------------------------------------

/**
 * Concatenate an array of Float32Array chunks into one Float32Array.
 * @param {Float32Array[]} chunks
 * @param {number} total total sample count across chunks.
 * @returns {Float32Array}
 */
export function mergeFloat32(chunks, total) {
  const out = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

/**
 * Linear-interpolation resampler. Downsamples (e.g. 48000 -> 16000) or upsamples.
 * Deterministic and allocation-light.
 *
 * @param {Float32Array} input samples at inRate.
 * @param {number} inRate source sample rate (Hz).
 * @param {number} outRate target sample rate (Hz).
 * @returns {Float32Array} samples at outRate.
 */
export function resampleLinear(input, inRate, outRate) {
  if (inRate === outRate || input.length === 0) return input;
  const ratio = inRate / outRate;
  const outLength = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = input[idx];
    const b = idx + 1 < input.length ? input[idx + 1] : a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/**
 * Encode Float32 PCM (range ~[-1, 1]) as a 16-bit mono PCM WAV Blob with a 44-byte header.
 * @param {Float32Array} samples
 * @param {number} sampleRate
 * @returns {Blob} audio/wav
 */
export function encodeWav16(samples, sampleRate) {
  const numSamples = samples.length;
  const blockAlign = 2; // mono * 16-bit / 8
  const byteRate = sampleRate * blockAlign;
  const dataBytes = numSamples * 2;
  const buffer = new ArrayBuffer(WAV_HEADER_BYTES + dataBytes);
  const view = new DataView(buffer);

  // RIFF header
  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true); // ChunkSize = 36 + Subchunk2Size
  writeAscii(view, 8, "WAVE");

  // fmt subchunk
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // Subchunk1Size (16 for PCM)
  view.setUint16(20, 1, true); // AudioFormat = 1 (PCM)
  view.setUint16(22, 1, true); // NumChannels = 1 (mono)
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true); // BitsPerSample

  // data subchunk
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  // PCM samples
  let offset = WAV_HEADER_BYTES;
  for (let i = 0; i < numSamples; i++) {
    let s = samples[i];
    s = s < -1 ? -1 : s > 1 ? 1 : s; // clamp
    const val = s < 0 ? s * -PCM16_MIN : s * PCM16_MAX;
    view.setInt16(offset, Math.round(val), true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
}

/**
 * Convert a Blob to a base64 string (without the data: URI prefix).
 * @param {Blob} blob
 * @returns {Promise<string>}
 */
export function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error || new Error("FileReader failed"));
    reader.onloadend = () => {
      const result = String(reader.result || "");
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.readAsDataURL(blob);
  });
}

// ----------------------------------------------------------------------------
// Silero VAD scaffold (optional, on-device trim/endpointing). NOT required, NOT wired.
// ----------------------------------------------------------------------------

/**
 * Scaffold for optional on-device voice-activity detection using Silero VAD via
 * ONNX Runtime Web. This is intentionally a stub: endpointing/trim is a nice-to-have
 * and is NOT on the critical path. Server-side analysis remains authoritative.
 *
 * To enable later:
 *   1. Vendor onnxruntime-web (ort) and the silero_vad.onnx model into /static/vendor/.
 *   2. Pass the ort module + model URL here, call load(), then feed 16 kHz frames to
 *      process() to get speech-probability per frame; collect [start_s, end_s] segments.
 *   3. Use segments to trim leading/trailing silence before uploadTo().
 *
 * Keeping this off-by-default avoids shipping a large WASM/model payload until it earns
 * its place against the spec's conservative, server-authoritative design.
 */
export class SileroVAD {
  /**
   * @param {Object} [opts]
   * @param {Object} [opts.ort] an imported onnxruntime-web module (InferenceSession host).
   * @param {string} [opts.modelUrl] URL to silero_vad.onnx.
   * @param {number} [opts.sampleRate=16000] expected input rate (Silero expects 16 kHz).
   * @param {number} [opts.threshold=0.5] speech-probability threshold.
   */
  constructor(opts = {}) {
    this.ort = opts.ort || null;
    this.modelUrl = opts.modelUrl || "/static/vendor/silero_vad.onnx";
    this.sampleRate = opts.sampleRate || TARGET_SAMPLE_RATE;
    this.threshold = opts.threshold != null ? opts.threshold : 0.5;
    this.session = null;
    this.available = false;
  }

  /** Lazily create the ONNX session. Safe no-op if ort/model are absent. */
  async load() {
    if (!this.ort || typeof this.ort.InferenceSession === "undefined") {
      this.available = false;
      return false; // VAD simply stays disabled; caller falls back to no-trim.
    }
    this.session = await this.ort.InferenceSession.create(this.modelUrl);
    this.available = true;
    return true;
  }

  /**
   * Stub: would return speech segments [{start_s, end_s}] for the given samples.
   * Until wired, returns the full span so callers get a safe identity-trim.
   * @param {Float32Array} _samples 16 kHz mono.
   * @returns {Promise<Array<{start_s:number,end_s:number}>>}
   */
  async segments(_samples) {
    if (!this.available) {
      const dur = _samples.length / this.sampleRate;
      return [{ start_s: 0, end_s: dur }];
    }
    // TODO(stage-2): run the Silero ONNX graph frame-by-frame and threshold probabilities.
    throw new Error("SileroVAD.segments(): inference not yet implemented (scaffold).");
  }
}

// ----------------------------------------------------------------------------
// UI render helpers — pure DOM/SVG, no dependencies. Theme via CSS classes in speech.css.
// ----------------------------------------------------------------------------

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(name, attrs = {}) {
  const n = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  return n;
}

function clearChildren(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

/**
 * Draw an F0 (pitch) contour as a polyline inside an <svg> element, with an optional
 * native-model contour overlaid for comparison. Time is the X axis, F0 (Hz) the Y axis.
 * Robust to empty/ragged input. Does not judge — purely descriptive visualization.
 *
 * @param {SVGSVGElement} svgEl target <svg> (its width/height attrs define the canvas).
 * @param {number[]} contourTimesS learner contour times (seconds).
 * @param {number[]} contourF0Hz learner F0 values (Hz); non-positive treated as unvoiced gaps.
 * @param {{times:number[],f0:number[]}} [nativeContour] optional native model contour.
 */
export function renderPitchContour(svgEl, contourTimesS, contourF0Hz, nativeContour) {
  if (!svgEl) return;
  clearChildren(svgEl);

  const width = Number(svgEl.getAttribute("width")) || 600;
  const height = Number(svgEl.getAttribute("height")) || 160;
  const pad = { top: 10, right: 10, bottom: 18, left: 30 };
  const plotW = Math.max(1, width - pad.left - pad.right);
  const plotH = Math.max(1, height - pad.top - pad.bottom);

  svgEl.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svgEl.classList.add("pitch-svg");

  const times = Array.isArray(contourTimesS) ? contourTimesS : [];
  const f0 = Array.isArray(contourF0Hz) ? contourF0Hz : [];
  const native =
    nativeContour && Array.isArray(nativeContour.times) && Array.isArray(nativeContour.f0)
      ? nativeContour
      : null;

  // Compute combined ranges so the learner and native curves share axes.
  const allTimes = times.concat(native ? native.times : []);
  const allF0 = f0
    .concat(native ? native.f0 : [])
    .filter((v) => typeof v === "number" && v > 0);

  if (!allTimes.length || !allF0.length) {
    const t = svgEl.appendChild(svgEl.ownerDocument.createElementNS(SVG_NS, "text"));
    t.setAttribute("x", String(width / 2));
    t.setAttribute("y", String(height / 2));
    t.setAttribute("text-anchor", "middle");
    t.setAttribute("class", "pitch-empty");
    t.textContent = "No voiced pitch detected";
    return;
  }

  const tMin = Math.min(...allTimes);
  const tMax = Math.max(...allTimes);
  const fMin = Math.min(...allF0);
  const fMax = Math.max(...allF0);
  const tSpan = tMax - tMin || 1;
  const fSpan = fMax - fMin || 1;

  const xOf = (t) => pad.left + ((t - tMin) / tSpan) * plotW;
  const yOf = (hz) => pad.top + (1 - (hz - fMin) / fSpan) * plotH;

  // Baseline / frame
  const frame = svgEl.appendChild(svgEl.ownerDocument.createElementNS(SVG_NS, "rect"));
  frame.setAttribute("x", String(pad.left));
  frame.setAttribute("y", String(pad.top));
  frame.setAttribute("width", String(plotW));
  frame.setAttribute("height", String(plotH));
  frame.setAttribute("class", "pitch-frame");

  // Y-axis min/max labels (Hz)
  appendText(svgEl, pad.left - 4, yOf(fMax) + 4, Math.round(fMax) + "", "pitch-axis end");
  appendText(svgEl, pad.left - 4, yOf(fMin) + 4, Math.round(fMin) + "", "pitch-axis end");

  // Native model first (drawn underneath the learner curve).
  if (native) {
    appendPolyline(svgEl, buildSegments(native.times, native.f0, xOf, yOf), "pitch-native");
  }
  // Learner contour on top.
  appendPolyline(svgEl, buildSegments(times, f0, xOf, yOf), "pitch-learner");
}

/**
 * Build polyline point-strings, breaking the line at unvoiced gaps (f0 <= 0 or NaN).
 * Returns an array of point-string segments (each a "x,y x,y ..." string).
 */
function buildSegments(times, f0, xOf, yOf) {
  const segments = [];
  let cur = [];
  const n = Math.min(times.length, f0.length);
  for (let i = 0; i < n; i++) {
    const hz = f0[i];
    if (typeof hz === "number" && hz > 0 && isFinite(hz)) {
      cur.push(`${xOf(times[i]).toFixed(2)},${yOf(hz).toFixed(2)}`);
    } else if (cur.length) {
      segments.push(cur.join(" "));
      cur = [];
    }
  }
  if (cur.length) segments.push(cur.join(" "));
  return segments;
}

function appendPolyline(svg, segments, cls) {
  for (const pts of segments) {
    if (!pts) continue;
    const pl = svg.appendChild(svg.ownerDocument.createElementNS(SVG_NS, "polyline"));
    pl.setAttribute("points", pts);
    pl.setAttribute("class", cls);
    pl.setAttribute("fill", "none");
  }
}

function appendText(svg, x, y, text, cls) {
  const t = svg.appendChild(svg.ownerDocument.createElementNS(SVG_NS, "text"));
  t.setAttribute("x", String(x));
  t.setAttribute("y", String(y));
  t.setAttribute("class", cls);
  t.setAttribute("text-anchor", "end");
  t.textContent = text;
  return t;
}

/**
 * Render per-syllable stress marks as a horizontal strip of ticks positioned by time.
 * Builds DOM children inside `el` (a block container). No judging — descriptive.
 *
 * @param {HTMLElement} el container element.
 * @param {number[]} stressMarkTimesS times (seconds) of stressed-syllable nuclei.
 * @param {number} durationS total utterance duration (seconds) for positioning.
 */
export function renderStressMarks(el, stressMarkTimesS, durationS) {
  if (!el) return;
  clearChildren(el);
  el.classList.add("stress-strip");

  const dur = durationS > 0 ? durationS : 1;
  const times = Array.isArray(stressMarkTimesS) ? stressMarkTimesS : [];

  const track = el.appendChild(el.ownerDocument.createElement("div"));
  track.className = "stress-track";

  if (!times.length) {
    const empty = track.appendChild(el.ownerDocument.createElement("span"));
    empty.className = "stress-empty";
    empty.textContent = "—";
    return;
  }

  for (const t of times) {
    if (typeof t !== "number" || !isFinite(t)) continue;
    const pct = Math.max(0, Math.min(100, (t / dur) * 100));
    const tick = track.appendChild(el.ownerDocument.createElement("span"));
    tick.className = "stress-mark";
    tick.style.left = pct.toFixed(2) + "%";
    tick.title = t.toFixed(2) + "s";
  }
}

/**
 * Render a pace meter showing the learner's articulation rate against a comfortable
 * target band (default 3.5–5.5 syllables/sec, a conservative comprehensibility band).
 * Descriptive, not a score: "in band" / "slow" / "fast" with a positioned marker.
 *
 * @param {HTMLElement} el container element.
 * @param {number} articulationRate syllables per second (excludes pauses).
 * @param {[number, number]} [targetBand=[3.5, 5.5]] [low, high] of the comfortable band.
 */
export function renderPaceMeter(el, articulationRate, targetBand = [3.5, 5.5]) {
  if (!el) return;
  clearChildren(el);
  el.classList.add("pace-meter");

  const [low, high] = targetBand;
  // Scale: 0 .. max(high*1.6, rate*1.15) so the marker always fits with headroom.
  const rate = typeof articulationRate === "number" && isFinite(articulationRate) ? articulationRate : 0;
  const scaleMax = Math.max(high * 1.6, rate * 1.15, high + 1);
  const pctOf = (v) => Math.max(0, Math.min(100, (v / scaleMax) * 100));

  const doc = el.ownerDocument;

  const track = el.appendChild(doc.createElement("div"));
  track.className = "pace-track";

  // Comfortable band overlay.
  const band = track.appendChild(doc.createElement("div"));
  band.className = "pace-band";
  band.style.left = pctOf(low).toFixed(2) + "%";
  band.style.width = (pctOf(high) - pctOf(low)).toFixed(2) + "%";

  // Learner marker.
  const marker = track.appendChild(doc.createElement("div"));
  marker.className = "pace-marker";
  marker.style.left = pctOf(rate).toFixed(2) + "%";

  // Label.
  let status = "in band";
  let cls = "good";
  if (rate < low) {
    status = "a bit slow";
    cls = "warn";
  } else if (rate > high) {
    status = "a bit fast";
    cls = "warn";
  }
  const label = el.appendChild(doc.createElement("div"));
  label.className = "pace-label " + cls;
  label.textContent = `${rate.toFixed(1)} syll/s — ${status} (target ${low}–${high})`;
}

/**
 * Mount a re-record button into `el` and wire its click to `onRerecord`.
 * Returns the created <button> so callers can disable/enable it.
 *
 * @param {HTMLElement} el container to append the button into.
 * @param {() => void} onRerecord click handler.
 * @param {string} [label="Re-record"] button text.
 * @returns {HTMLButtonElement}
 */
export function mountRerecordButton(el, onRerecord, label = "↺ Re-record") {
  const doc = (el && el.ownerDocument) || document;
  const btn = doc.createElement("button");
  btn.type = "button";
  btn.className = "rerecord-btn secondary";
  btn.textContent = label;
  if (typeof onRerecord === "function") {
    btn.addEventListener("click", onRerecord);
  }
  if (el) el.appendChild(btn);
  return btn;
}

// Default export for convenience when a single import is preferred.
export default Recorder;
