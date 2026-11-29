"""The interviewer's voice: the browser's built-in speechSynthesis, via a components.v2 component.

Free, no API key, runs in the browser (so it works on Streamlit Community Cloud). The
component speaks a list of parts (an opening line, then the question), each at its persona's
rate with an en-US voice matching the persona's `voice` (male/female), and reports back when it
has finished ("ended") or when the browser can't speak ("unavailable"), so the app can start
the think countdown or show the text. Browsers don't label voices by gender, so the voice is
matched by well-known names (e.g. Microsoft David / Zira); with no match the default voice's
pitch is lowered or raised instead.

If the browser blocks speech before the page has been clicked, or nothing has started after
3 s, a "Play question" button appears in the component.
"""

from typing import Any

import streamlit as st

CSS = """
.spk { display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap;
       font-family: var(--st-font); color: var(--st-text-color); }
.spk button { font: inherit; padding: 0.4rem 1rem; border-radius: 0.5rem; cursor: pointer;
              border: 1px solid transparent; background: var(--st-primary-color); color: white; }
.spk button[hidden] { display: none; }
.spk .status { font-size: 0.95rem; opacity: 0.85; }
"""

JS = """
export default function (component) {
  const { parentElement, setTriggerValue, data } = component;
  let root = parentElement.querySelector('.spk');
  if (!root) {
    root = document.createElement('div');
    root.className = 'spk';
    root.innerHTML = '<button type="button" hidden>▶ Play question</button>'
      + '<span class="status"></span>';
    parentElement.appendChild(root);
  }
  const key = data.id + ':' + data.nonce;
  if (root.dataset.key === key) return;  // same utterance: a rerun, keep speaking
  root.dataset.key = key;
  const button = root.querySelector('button');
  const status = root.querySelector('.status');
  const send = (event, extra) =>
    setTriggerValue('event', Object.assign({ id: data.id, nonce: data.nonce, event }, extra || {}));

  const synth = window.speechSynthesis;
  if (!synth || !window.SpeechSynthesisUtterance) {
    status.textContent = 'This browser cannot speak, so the question is shown as text.';
    send('unavailable', { error: 'no speechSynthesis' });
    return;
  }
  synth.cancel();
  if (root._poll) clearInterval(root._poll);
  let started = false, finished = false;

  // Browsers don't label voices by gender, so match well-known voice names; when no
  // installed voice matches, shift the default voice's pitch instead.
  const names = (list) => new RegExp('\\\\b(' + list.join('|') + ')\\\\b', 'i');
  const NAMES = { female: names(data.voiceNames.female), male: names(data.voiceNames.male) };
  const lang = (v) => (v.lang || '').replace('_', '-');
  const english = (voices) => {
    const us = voices.filter((v) => lang(v) === 'en-US');
    return us.length ? us : voices.filter((v) => lang(v).startsWith('en'));
  };
  const pickVoice = (gender) => {
    const voices = english(synth.getVoices());
    const local = (list) => list.find((v) => v.localService) || list[0] || null;
    if (gender && NAMES[gender]) {
      const other = gender === 'male' ? NAMES.female : NAMES.male;
      const matches = voices.filter((v) => NAMES[gender].test(v.name) && !other.test(v.name));
      if (matches.length) return { voice: local(matches), pitch: 1 };
      return { voice: local(voices), pitch: gender === 'male' ? 0.75 : 1.2 };
    }
    return { voice: local(voices), pitch: 1 };
  };
  const finish = (event, extra) => {
    if (finished) return;
    finished = true;
    clearInterval(root._poll);
    send(event, extra);
  };
  const showPlay = () => {
    if (started || finished) return;
    button.hidden = false;
    status.textContent = 'Click Play to hear the question (the browser blocked autoplay).';
  };

  const speak = () => {
    synth.cancel();
    data.parts.forEach((part, i) => {
      const u = new SpeechSynthesisUtterance(part.text);
      const chosen = pickVoice(part.voice);
      u.lang = 'en-US';
      u.rate = part.rate;
      u.pitch = chosen.pitch;
      if (chosen.voice) u.voice = chosen.voice;
      u.onstart = () => {
        started = true;
        button.hidden = true;
        status.textContent = '🔊 ' + data.speaker + ' is speaking…';
      };
      u.onerror = (e) => {
        if (e.error === 'interrupted' || e.error === 'canceled') return;
        if (e.error === 'not-allowed') { showPlay(); return; }
        status.textContent = 'Speech failed (' + e.error + '), so the question is shown as text.';
        finish('unavailable', { error: e.error });
      };
      if (i === data.parts.length - 1) {
        u.onend = () => { status.textContent = 'Done.'; finish('ended'); };
      }
      synth.speak(u);
    });
    // Some browsers never fire onend for long utterances; stop waiting once speech is idle.
    root._poll = setInterval(() => {
      if (started && !synth.speaking && !synth.pending) finish('ended');
    }, 500);
  };

  button.onclick = () => { button.hidden = true; speak(); };
  status.textContent = 'Getting the interviewer ready…';
  if (synth.getVoices().length) {
    speak();
  } else {
    let done = false;
    const go = () => { if (!done) { done = true; speak(); } };
    synth.addEventListener('voiceschanged', go, { once: true });
    setTimeout(go, 1000);
  }
  setTimeout(showPlay, 3000);
}
"""

# Well-known system voice names (Windows, macOS, Chrome, Edge) by gender. Browsers don't
# report a voice's gender, so these names are the only way to choose one.
VOICE_NAMES = {
    "female": [
        "female", "woman", "zira", "aria", "jenny", "michelle", "emma", "ava", "samantha",
        "victoria", "karen", "susan", "allison", "joanna", "salli", "kendra", "kimberly", "ivy",
        "serena", "moira", "tessa", "fiona", "libby", "sonia", "google us english",
    ],
    "male": [
        "male", "man", "david", "guy", "mark", "davis", "tony", "eric", "roger", "steffan",
        "christopher", "andrew", "brian", "alex", "fred", "daniel", "tom", "aaron", "matthew",
        "joey", "justin", "ryan", "thomas", "oliver", "google uk english male",
    ],
}  # fmt: skip

_component = st.components.v2.component("speech_coach.speaker", css=CSS, js=JS)


def speak(
    key: str,
    utterance_id: str,
    parts: list[dict[str, Any]],
    speaker: str,
    nonce: int = 0,
) -> str | None:
    """Speak parts ([{text, rate, voice}]); returns "ended"/"unavailable" on the rerun it happens.

    The same key and utterance_id keep one utterance going across reruns; a new nonce
    ("Repeat question") speaks it again. Events from an earlier utterance are ignored.
    """
    result = _component(
        key=key,
        data={
            "id": utterance_id,
            "nonce": nonce,
            "parts": parts,
            "speaker": speaker,
            "voiceNames": VOICE_NAMES,
        },
        on_event_change=lambda: None,
    )
    payload = result.event
    if isinstance(payload, dict) and payload.get("id") == utterance_id:
        if payload.get("nonce") == nonce:
            return payload.get("event")
    return None
