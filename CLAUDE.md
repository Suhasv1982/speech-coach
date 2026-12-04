# speech-coach

Speech coach project. Repo: https://github.com/Suhasv1982/speech-coach

## Environment
- Python 3.11 locally, virtual environment in `.venv/` (not committed); Community Cloud runs 3.14
- Activate: `.\.venv\Scripts\Activate.ps1` (Windows) or `source .venv/bin/activate` (Mac)

## Commands (with .venv active)
- Install: `pip install -r requirements-dev.txt`
- Run app: `streamlit run app.py --server.maxUploadSize 1024` (or F5 "Speech Coach" in VS Code), then open http://localhost:8501
- Lint: `ruff check .` and `ruff format --check .`
- Test: `pytest`; run it with `CLOUD_MODE=true` and `false` (CI does both)

## Modes
- Local (default): `medium.en` model, files in `recordings/`, SQLite, reports in `reports/`
- Cloud (`CLOUD_MODE=true`, for Streamlit Community Cloud): `small.en`/int8, temp files deleted
  after each analysis, no SQLite, results only in `st.session_state` plus downloads.
  Auto-on when the app runs from `/mount/src` (Community Cloud); secrets/env override.
  Deploy steps are in README.md.

## Dependencies
- Python 3.11 and 3.14 are both supported; CI tests both. Don't add version checks.
- `requirements.txt` pins every runtime package, transitive ones included, to versions with
  wheels for both 3.11 and 3.14. Keep av < 19 (av 19 breaks faster-whisper 1.2.1). Upgrade
  deliberately and run `tests/test_pinned_stack.py` on both versions (`uv venv --python 3.14`).
  `pyproject.toml` holds tool config only (no `[project]`).
- The real-model test needs `tiny.en` cached once:
  `python -c "from faster_whisper import download_model; download_model('tiny.en')"`

## Modules
- `config.py` – settings: `st.secrets`, then env/`.env`, then defaults (`get_setting`, `cloud_mode()`,
  `whisper_settings()`); `settings_summary()` logs sources only, never values; `ffmpeg_exe()`
- `assessment_tasks.yaml` + `tasks.py` – the five tasks and their validation
- `audio.py` – saves takes to `<base_dir>/<session_id>/<task_id>.<ext>`, converts to `<task_id>_16k.wav`, `cleanup()`
- `speech_model.py` – loads faster-whisper (lazy import); `transcribe()` returns a `Transcript`
  with timed words (a filler-laden `initial_prompt` keeps "um"/"uh"); `detect_speech()` runs
  silero VAD on the audio for pause measurement (Whisper word timings stretch over silences)
- `analysis.py` – metrics: pace, fillers (+ timestamps; "like", "kind of"/"sort of" and
  sentence-opening "So," only in filler positions), pauses > 0.5/1.5 s, mid-phrase
  hesitations (not for word lists), longest unbroken stretch, 30 s pace windows, and for
  scripted tasks a difflib word comparison with the reference (pronunciation clues; numbers
  compared by value via `canonicalise`, "forty percent" = "40%") and a `min_coverage` warning
  (word list: 80%). Word list: per-word clarity (Whisper word probability, clear ≥ 0.6)
  instead of sentence/voice analysis
- `history.py` – repeat offenders: reference phrases mis-transcribed in 2+ sessions, from
  SQLite (local) plus uploaded metrics JSON reports (either mode)
- `voice_analysis.py` – Praat (praat-parselmouth, lazy import) on the 16 kHz WAV: pitch contour
  (`PITCH_FLOOR_HZ`/`PITCH_CEILING_HZ`, default 75–300), sentence endings falling/flat/rising
  (±1 st over the last ~400 ms), pitch range p10–p90 (monotone < 5 st), trailing off (last word
  > 6 dB below sentence average). Failures land in `details["voice"]["error"]`, shown as ⚠️
- `recorder.py` – browser mic recorder (st.components.v2) with echo cancellation, noise
  suppression and auto gain off; returns an UploadedFile-like `Recording` plus applied settings.
  The value is a one-shot trigger (only on the run right after recording stops); optional
  `guide_s` counts a time guide down in the browser. A live level meter and a silence hint
  show while recording; `Recording.stats` carries start time, muted seconds, track ended, peak dB
- `pipeline.py` – `process_take()`: save → probe/log recording → convert → transcribe → metrics →
  voice → store (local) / delete (cloud); optional `on_step` callback for progress labels.
  Warns when the browser's recording time exceeds the audio (`recording_gap`: mic muted/interrupted).
  `pitch_contour` is kept out of JSON and SQLite
- `report.py` – Markdown report and metrics JSON
- `storage.py` – SQLite (`data/speech_coach.db`): `sessions`, `tasks` (with transcript), `metrics`,
  `interviews`
- `app.py` – Streamlit UI: start page (Assessment or Interview), one page per task, summary
- Interview mode: `interview_bank.yaml` + `interview_bank.py` (JSON Schema + cross-checks,
  `InterviewBankError` with the place in the file); `interview_rules.py` (one `when` function
  per follow-up rule id in `RULES`, plus the content checklist; `no_number` uses
  `result_numbers()`, not every number; `missed_the_question` uses a question's optional
  `must_address` + `restatement`; rule order per level from `priority_by_level`); `interview.py` (question
  selection avoiding the last 3 interviews, state; answers reuse `process_take` via
  `question_task`); `speaker.py` (components.v2 speechSynthesis, reports ended/unavailable);
  `interview.has_speech` (≥ `MIN_ANSWER_WORDS` = 5 words): an answer without speech gets no
  checklist or follow-up, a "no_speech" phase with Re-record (primary) / Skip, and is left out
  of the summary averages (weighted by speaking time; main answers and follow-ups as separate rows);
  `smart_followup.py` (optional Claude follow-up, only with `ANTHROPIC_API_KEY`; model
  `claude-haiku-5-5` or `SMART_FOLLOWUP_MODEL`; falls back to rules); `interview_report.py` (payload, Markdown, Claude prompt); `interview_ui.py` (pages:
  a new answer is saved to `iv_pending` + disk first, then analysed in the main run in the
  "processing" phase inside `st.status`, never in a fragment and with nothing on the page
  that reruns; a rerun mid-analysis resumes from the saved audio; errors offer Retry /
  Re-record / Skip; Next/Skip/End are `on_click` buttons rendered in every phase).
  SQLite `interviews` table (id is also a `sessions` row)
- `tests/` – no API keys; outbound network is blocked, so mock any API calls; `fake_model` fixture
  stands in for Whisper. `tests/fixtures/sample.wav` is regenerated by `tests/make_sample_wav.py`

## Working sitting
1. `git pull`
2. Activate `.venv` and confirm VS Code's interpreter is `.venv`
3. Commit and push at the end of each sitting

## Notes
- This is not a Databricks project; don't use Databricks tooling here.
- Keep secrets in `.env` (git-ignored), never in code.
