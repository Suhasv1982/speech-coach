# Speech Coach

A Streamlit app for practising executive speaking. Each assessment session has five
tasks: read aloud, a word list, an introduction, an unseen executive question and a
project story. For each task you record in the browser or upload an audio/video file.
The app converts it to 16 kHz mono WAV, transcribes it with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), and shows simple metrics
(duration, word count, pace in words per minute, and for reading tasks the share of
reference words spoken). It also measures the voice with Praat
([praat-parselmouth](https://github.com/YannickJadoul/Parselmouth)): pitch contour, falling,
flat or rising sentence endings, pitch range (flagged as monotone under 5 semitones) and
sentences that trail off in volume (the word list instead gets a per-word clarity
rating). Each session ends with a downloadable report and metrics JSON, plus a list of
"repeat offenders": reference phrases mis-transcribed in two or more sessions. Locally
these come from the saved history; in cloud mode, upload earlier metrics JSON files on the
summary page.

The in-browser recorder asks for the raw microphone signal, with echo cancellation, noise
suppression and auto gain control off, because those filters flatten loudness and can
clip quiet sentence endings. The settings the browser actually applied are logged and
shown in the report.

## Interview mode

Choose **Start interview practice** on the start page. An interviewer persona (from
`interview_bank.yaml`) speaks an opening line and each question aloud using the browser's
built-in speech (free, no API key, works on Community Cloud); if the browser can't speak,
the question is shown as text. After a 3-second think countdown you answer with the same
raw recorder as the assessment, with the question type's time limit as a guide. Each
answer goes through the same analysis (pace, fillers, pauses, sentence endings, trailing
off, pitch range).

- **Setup:** interviewer, 3 / 5 / 8 main questions, follow-ups on or off, *Hide question
  text* (you only hear it), and *Mixed panel* (questions from every persona at the chosen
  persona's level). Questions are random and avoid those answered in your last three
  interviews (from SQLite locally; in cloud mode, upload earlier interview JSON reports).
- **Follow-ups:** after each answer the rules in `follow_ups` are checked in order (no
  number, no personal role, too long, too technical, no recommendation, hedging, then a
  random persona probe) and at most one follow-up is asked and recorded. `priority_by_level`
  can change the order per level: director and executive panels check *too technical*
  before *no personal role*. *No number* looks only at result numbers: percentages, money,
  counts of reports, users or engineers, and other counts or time periods tied to a change
  ("cut by 3 hours", "pays back in 18 months"); "two metadata tables" or a bare horizon such
  as "three to four years" doesn't count. *Missed the question* (architect and director
  panels, technical and approach questions) asks "How does that address …?" when a question
  lists `must_address` key phrases (pa6, pa9) and the answer mentions none of them. Intro
  answers are judged after any greeting, and the report highlights sentences over 40 words.
- **Smart follow-ups (optional):** with `ANTHROPIC_API_KEY` set (secret or env), a toggle
  lets Claude write the follow-up in the persona's voice (model `claude-haiku-5-5`, override
  with `SMART_FOLLOWUP_MODEL` in secrets or env); any error falls back to the rules. Without a key the toggle is
  hidden.
- **Report:** per question the follow-up and why, transcript, delivery metrics and a content
  checklist (did the first sentence answer the question, the type's structure, numbers,
  jargon for the level, hedges, "So"/"And" sentence starters); a summary against targets
  (130–150 wpm, under 3 fillers/min, 80%+ falling endings, no trailing off), the three
  weakest answers and verbal habits used in two or more interviews; and a prompt to copy
  into Claude for scored, detailed feedback. Interviews are saved in SQLite locally
  (`interviews` table).

Edit `interview_bank.yaml` to add personas or questions; it is checked against a schema
when Interview mode opens, and any problem is shown with its place in the file.

## Two modes

| | Local mode (default) | Cloud practice mode (`CLOUD_MODE=true`) |
|---|---|---|
| Speech model | `medium.en`, compute type `auto` | `small.en`, compute type `int8` |
| Recordings | Kept in `recordings/<session_id>/` | Temp folder, deleted after each analysis |
| History | SQLite in `data/speech_coach.db`; reports in `reports/` | Current browser tab only; download the report |

Override the model with `WHISPER_MODEL` / `WHISPER_COMPUTE_TYPE` in either mode.
Pitch is tracked between 75 and 300 Hz; set `PITCH_FLOOR_HZ` / `PITCH_CEILING_HZ` to
change it (e.g. a ceiling of 500 for high voices).

## Run locally

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1    Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py --server.maxUploadSize 1024
```

Then open http://localhost:8501 and allow microphone access. In VS Code, F5 with the
"Speech Coach" configuration does the same. Settings go in `.env` (copy `.env.example`).
The first analysis downloads the speech model (about 1.5 GB for `medium.en`).

`.streamlit/config.toml` sets a 200 MB upload limit so the cloud app stays within memory;
the `--server.maxUploadSize 1024` flag raises it for local runs.

Lint and test: `ruff check .`, `ruff format --check .`, `pytest`.

Supported Python versions: 3.11 and 3.14. To test on 3.14 locally with
[uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.14
uv venv --python 3.14 .venv314
uv pip install --python .venv314/Scripts/python.exe -r requirements-dev.txt   # Mac/Linux: .venv314/bin/python
.venv314/Scripts/python.exe -m pytest
```

The real-transcription test needs the `tiny.en` model cached once:
`python -c "from faster_whisper import download_model; download_model('tiny.en')"`.

## Deploy to Streamlit Community Cloud

The free tier gives about 1 GB of guaranteed memory (up to about 2.7 GB) and 2 CPU cores.
Storage is wiped on every restart and the app sleeps after 12 hours without visitors,
which is why cloud mode keeps nothing on disk.

1. **Merge to `main`.** Make sure the CI check passes and the repository is public on GitHub.
2. **Sign in.** Go to https://share.streamlit.io and choose **Continue with GitHub**.
   Authorise Streamlit to read your repositories when asked.
3. **Create the app.** Click **Create app**, then **Deploy a public app from GitHub**, and fill in:
   - Repository: `Suhasv1982/speech-coach`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: choose a subdomain, for example `speech-coach-practice`
4. **Leave Advanced settings alone.** No secrets and no Python choice are needed:
   - The app detects Community Cloud (it runs from `/mount/src`) and then defaults to
     cloud mode with `small.en` / `int8`.
   - Python 3.14 (the cloud default) and 3.11 (local) are both supported and tested in CI.

   Secrets are only for overrides, for example (see `.streamlit/secrets.example.toml`):
   ```toml
   WHISPER_MODEL = "base.en"
   ```
   To turn on Smart follow-ups in Interview mode, add your Anthropic key (optional; without
   it the toggle is hidden and the rule-based follow-ups are used):
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   # SMART_FOLLOWUP_MODEL = "claude-haiku-5-5"
   ```
5. **Click Deploy.** The first build installs `requirements.txt` and takes a few minutes.
   Every package is pinned to an exact version, so the cloud gets the same tested stack
   as CI. No `packages.txt` is needed: ffmpeg comes from the `imageio-ffmpeg` package.
6. **First use.** The first analysis downloads the speech model and shows
   "Loading speech model, about a minute on first use". After a restart or after the app
   wakes from sleep, the model downloads again.
7. **Use it.** Allow microphone access, record or upload each task, and on the summary page
   use **Download report (.md)** and **Download metrics (.json)** before closing the tab.

**Later changes.** Pushing to `main` redeploys automatically. Change secrets under the
app's **⋮ → Settings → Secrets**; the app restarts with the new values. To wake a
sleeping app, open its URL and click **Yes, get this app back up!**.

**Check the log.** Open **Manage app** (bottom right of the app) to see the log. At
startup the app writes one line like:

```
Speech Coach startup: Community Cloud detected: True (app root /mount/src/speech-coach);
cloud mode: True; Python 3.14.x; secrets: no secrets file; sources: CLOUD_MODE=default, ...
```

`secrets: no secrets file` means nothing was saved under Secrets, and
`secrets: unreadable (...)` means the TOML has a syntax error. Values are never logged.

**Upgrading packages.** Change the pins in `requirements.txt`, run
`pip install -r requirements-dev.txt` locally, and run `pytest`. `tests/test_pinned_stack.py`
checks that what's installed matches the pins and that faster-whisper still decodes and
transcribes audio with them.

**Uploads.** The upload limit is 200 MB. A 3-minute phone video at 1080p can be larger,
so record at 720p or use an audio-only recording for the cloud app.

**Secrets.** Never commit `.streamlit/secrets.toml` or `.env` (both are git-ignored). The
app logs only where each setting came from, never its value.
