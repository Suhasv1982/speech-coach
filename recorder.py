"""Browser microphone recorder with the browser's voice processing switched off.

st.audio_input records with the browser defaults, which turn on echo cancellation, noise
suppression and auto gain control. Auto gain evens out loudness (hiding a voice that trails
off) and noise suppression can clip quiet sentence endings, so this recorder asks for the raw
microphone signal instead and reports the settings the browser actually applied.

While recording, a level meter shows the microphone input, and a hint appears after a few
seconds of silence, so a muted or wrong microphone is obvious before the answer is over.
The browser also reports how long the microphone was muted and whether it stopped.
"""

import base64
import hashlib
from dataclasses import dataclass, field
from typing import Any

import streamlit as st

# Settings requested from getUserMedia; the browser reports back what it actually applied.
RAW_AUDIO = {
    "echoCancellation": False,
    "noiseSuppression": False,
    "autoGainControl": False,
    "channelCount": 1,
}
TRACK_SETTINGS = (
    "sampleRate",
    "channelCount",
    "echoCancellation",
    "noiseSuppression",
    "autoGainControl",
)
# What the browser reports about the take, besides the track settings.
STATS = ("started_at", "muted_s", "mute_events", "track_ended", "peak_db")
SILENT_DB = -55  # RMS level (dBFS) below which the input counts as silence
SILENT_HINT_S = 4  # seconds of silence before the hint shows
EXTENSIONS = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a", "audio/wav": ".wav"}

CSS = """
.rec { display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap;
       font-family: var(--st-font); color: var(--st-text-color); }
.rec button { font: inherit; padding: 0.4rem 1rem; border-radius: 0.5rem; cursor: pointer;
              border: 1px solid var(--st-border-color, rgba(128,128,128,0.4));
              background: var(--st-secondary-background-color); color: var(--st-text-color); }
.rec button.on { background: var(--st-primary-color); color: white; border-color: transparent; }
.rec button:disabled { opacity: 0.5; cursor: default; }
.rec .status { font-size: 0.9rem; opacity: 0.8; }
.rec .meter { display: none; width: 7rem; height: 0.6rem; border-radius: 0.3rem;
              overflow: hidden; background: var(--st-secondary-background-color);
              border: 1px solid var(--st-border-color, rgba(128,128,128,0.4)); }
.rec .meter.live { display: inline-block; }
.rec .meter .fill { display: block; height: 100%; width: 0; background: #2e9e5b;
                    transition: width 60ms linear; }
.rec .meter.silent { border-color: #d9534f; }
.rec .hint { flex-basis: 100%; font-size: 0.9rem; color: #d9534f; }
.rec .hint:empty { display: none; }
"""

JS = """
export default function (component) {
  const { parentElement, setTriggerValue, data } = component;
  if (parentElement.querySelector('.rec')) return;  // already mounted
  const root = document.createElement('div');
  root.className = 'rec';
  root.innerHTML = '<button type="button">● Record</button>'
    + '<span class="meter" title="Microphone level"><span class="fill"></span></span>'
    + '<span class="status"></span><span class="hint"></span>';
  parentElement.appendChild(root);
  const button = root.querySelector('button');
  const status = root.querySelector('.status');
  const meter = root.querySelector('.meter');
  const fill = root.querySelector('.fill');
  const hint = root.querySelector('.hint');
  const guide = data.guideS || 0;  // optional time guide, counted down here in the browser
  const clock = (s) => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
  const guideText = (elapsed) => {
    if (!guide) return '';
    const left = guide - elapsed;
    return left > 0 ? ' · aim for ' + guide + ' s, ' + clock(left) + ' left'
                    : ' · ' + guide + ' s guide reached: wrap up your answer';
  };
  status.textContent = 'Microphone with browser processing off (no auto gain or noise filter).'
    + (guide ? ' Aim for about ' + guide + ' s.' : '');
  let recorder = null, stream = null, timer = null, started = 0, stopped = 0;
  let audioCtx = null, frame = 0, quietSince = 0, peakDb = -Infinity;
  let mutedSince = 0, mutedMs = 0, muteEvents = 0, trackEnded = false;

  // Live input level: RMS of the waveform in dBFS, shown from -60 dB (empty) to 0 dB (full).
  function startMeter() {
    if (!audioCtx) return;
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 2048;
    audioCtx.createMediaStreamSource(stream).connect(analyser);
    if (audioCtx.state === 'suspended') audioCtx.resume();
    const samples = new Float32Array(analyser.fftSize);
    meter.classList.add('live');
    quietSince = Date.now();
    const tick = () => {
      analyser.getFloatTimeDomainData(samples);
      let sum = 0;
      for (const v of samples) sum += v * v;
      const db = 10 * Math.log10(sum / samples.length + 1e-12);
      const now = Date.now();
      if (audioCtx.state !== 'running' || db > data.silentDb) quietSince = now;
      if (audioCtx.state === 'running') peakDb = Math.max(peakDb, db);
      fill.style.width = Math.max(0, Math.min(100, (db + 60) / 60 * 100)) + '%';
      const silent = now - quietSince > data.silentHintS * 1000;
      meter.classList.toggle('silent', silent);
      hint.textContent = mutedSince ? '🔇 The microphone is muted: check your system or headset.'
        : silent ? '🔇 No sound from the microphone: check it is on and not muted.' : '';
      frame = requestAnimationFrame(tick);
    };
    tick();
  }

  function stopMeter() {
    cancelAnimationFrame(frame);
    if (audioCtx) audioCtx.close();
    audioCtx = null;
    fill.style.width = '0%';
    meter.classList.remove('live', 'silent');
    hint.textContent = '';
  }

  const pickType = () => ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4']
    .find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || '';

  const toBase64 = (buffer) => {
    const bytes = new Uint8Array(buffer);
    let binary = '';
    for (let i = 0; i < bytes.length; i += 0x8000) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    }
    return btoa(binary);
  };

  async function start() {
    button.disabled = true;  // no second start while the microphone permission is pending
    // Created inside the click so the browser lets it run (autoplay rules).
    const Ctx = window.AudioContext || window.webkitAudioContext;
    audioCtx = Ctx ? new Ctx() : null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: data.constraints });
    } catch (err) {
      status.textContent = 'Microphone not available: ' + err.message;
      button.disabled = false;
      stopMeter();
      return;
    }
    button.disabled = false;
    const track = stream.getAudioTracks()[0];
    mutedSince = 0; mutedMs = 0; muteEvents = 0; trackEnded = false; peakDb = -Infinity;
    track.onmute = () => { muteEvents += 1; mutedSince = Date.now(); };
    track.onunmute = () => {
      if (mutedSince) mutedMs += Date.now() - mutedSince;
      mutedSince = 0;
    };
    track.onended = () => { trackEnded = true; stop(); };
    const applied = track.getSettings ? track.getSettings() : {};
    const settings = {};
    for (const name of data.report) if (name in applied) settings[name] = applied[name];
    const chunks = [];
    const type = pickType();
    recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
    recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    recorder.onstop = async () => {
      clearInterval(timer);
      stopMeter();
      stream.getTracks().forEach((t) => t.stop());
      const seconds = ((stopped || Date.now()) - started) / 1000;
      if (mutedSince) mutedMs += (stopped || Date.now()) - mutedSince;
      const stats = {
        started_at: new Date(started).toISOString(),
        muted_s: mutedMs / 1000,
        mute_events: muteEvents,
        track_ended: trackEnded,
        peak_db: Number.isFinite(peakDb) ? Math.round(peakDb) : null,
      };
      const blob = new Blob(chunks, { type: recorder.mimeType || type || 'audio/webm' });
      button.disabled = true;
      status.textContent = 'Sending recording… keep this tab open while it is analysed.';
      const audio = toBase64(await blob.arrayBuffer());
      setTriggerValue('recording', { audio, mime: blob.type, seconds, settings, stats });
      button.disabled = false;
      button.textContent = '● Record again';
      status.textContent = 'Recorded ' + seconds.toFixed(1) + ' s.';
    };
    recorder.start(1000);
    started = Date.now();
    stopped = 0;
    startMeter();
    button.textContent = '■ Stop';
    button.classList.add('on');
    timer = setInterval(() => {
      const elapsed = (Date.now() - started) / 1000;
      status.textContent = 'Recording… ' + elapsed.toFixed(0) + ' s' + guideText(elapsed);
    }, 500);
  }

  function stop() {
    if (!stopped) stopped = Date.now();
    button.classList.remove('on');
    if (recorder && recorder.state !== 'inactive') recorder.stop();
  }

  button.onclick = () => (recorder && recorder.state === 'recording' ? stop() : start());
  return () => {
    clearInterval(timer);
    stopMeter();
    if (stream) stream.getTracks().forEach((t) => t.stop());
  };
}
"""

_component = st.components.v2.component("speech_coach.raw_recorder", css=CSS, js=JS)


@dataclass
class Recording:
    """Looks like an UploadedFile to the rest of the app: getvalue(), name, file_id."""

    data: bytes
    mime: str
    seconds: float | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)  # muted time, peak level, start time

    @property
    def name(self) -> str:
        return "recording" + EXTENSIONS.get(self.mime.split(";")[0].strip(), ".webm")

    @property
    def file_id(self) -> str:
        return hashlib.sha256(self.data).hexdigest()[:16]

    def getvalue(self) -> bytes:
        return self.data


def from_payload(payload: dict[str, Any] | None) -> Recording | None:
    """Decode what the browser sent; None when there is no (or an empty) recording."""
    if not payload or not payload.get("audio"):
        return None
    data = base64.b64decode(payload["audio"])
    if not data:
        return None
    seconds = payload.get("seconds")
    return Recording(
        data=data,
        mime=str(payload.get("mime") or "audio/webm"),
        seconds=None if seconds is None else round(float(seconds), 2),
        settings={k: v for k, v in (payload.get("settings") or {}).items() if k in TRACK_SETTINGS},
        stats=_stats(payload.get("stats")),
    )


def _stats(raw: dict[str, Any] | None) -> dict[str, Any]:
    stats = {k: v for k, v in (raw or {}).items() if k in STATS and v is not None}
    if "muted_s" in stats:
        stats["muted_s"] = round(float(stats["muted_s"]), 1)
    return stats


def raw_recorder(key: str, guide_s: int | None = None) -> Recording | None:
    """Show the recorder; returns the new recording on the rerun right after it stops.

    guide_s: an optional time guide, counted down in the browser while recording (so the
    app needs no timer reruns of its own).
    """
    result = _component(
        key=key,
        data={
            "constraints": RAW_AUDIO,
            "report": list(TRACK_SETTINGS),
            "guideS": guide_s,
            "silentDb": SILENT_DB,
            "silentHintS": SILENT_HINT_S,
        },
        on_recording_change=lambda: None,
    )
    return from_payload(result.recording)
