"""Interview mode pages: setup, one page per question (with follow-up), and the summary.

Each question moves through phases: speaking (the interviewer reads it aloud) → thinking
(a short countdown) → recording (the raw browser recorder, with the type's time limit as a
guide counted down in the browser) → processing → answered. After the main answer, at most
one follow-up goes through the same phases. An answer with no speech (fewer than
MIN_ANSWER_WORDS words) gets no follow-up: it goes to "no_speech", which offers Re-record
or Skip.

A new recording is saved (session state and disk) before any analysis, then analysed in the
main script run with nothing on the page that reruns it. If a rerun still stops the run, the
next one starts the analysis again from the saved audio; errors wait for Retry, Re-record or
Skip, and Next/Skip/End always work.
"""

import json
import logging
import math
import random
import shutil
import tempfile
import time
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

import audio
import config
import interview_report
import recorder
import smart_followup
import speaker
import storage
from interview import (
    QUESTION_COUNTS,
    RECENT_INTERVIEWS,
    Interview,
    InterviewSettings,
    has_speech,
    panel,
    question_task,
    recent_question_ids_from_reports,
    select_questions,
)
from interview_bank import Bank, InterviewBankError, Persona, Question, load_bank
from interview_rules import FollowUp, answer_facts, choose_follow_up, content_checklist
from pipeline import TakeResult, process_take
from report import format_metric

log = logging.getLogger("speech_coach")

THINK_S = 3
RNG = random.Random()  # tests replace this with a seeded one

PHASES = ("speaking", "thinking", "recording", "processing", "answered", "no_speech")
NO_SPEECH = "No speech detected - check your microphone."
SHORT_WORDS = 60  # transcript words shown in the inline result
TILE_METRICS = ("duration_s", "words_per_minute", "fillers_per_minute", "falling_endings_pct")


def init_state() -> None:
    st.session_state.setdefault("iv", None)  # Interview
    st.session_state.setdefault("iv_page", "setup")  # setup | question | summary
    st.session_state.setdefault("iv_index", 0)
    st.session_state.setdefault("iv_part", "main")  # main | follow
    st.session_state.setdefault("iv_phase", "speaking")
    st.session_state.setdefault("iv_nonce", 0)  # bumped by "Repeat question"
    st.session_state.setdefault("iv_show_text", False)
    st.session_state.setdefault("iv_think_started", 0.0)
    st.session_state.setdefault("iv_record_started", 0.0)
    st.session_state.setdefault("iv_take", 1)  # bumped by "Re-record answer"
    st.session_state.setdefault("iv_processed", {})  # recorder key -> file id saved
    # "<question id>:<part>" -> a saved answer waiting for analysis (bytes, path, error)
    st.session_state.setdefault("iv_pending", {})
    st.session_state.setdefault("iv_temp_dir", None)  # cloud mode only
    st.session_state.setdefault("iv_history", [])  # uploaded earlier interview payloads


@st.cache_data(show_spinner=False)
def _bank_cached(text: str) -> Bank:
    from interview_bank import parse_bank

    return parse_bank(text, config.INTERVIEW_BANK_FILE.name)


def get_bank() -> Bank:
    """The question bank, re-validated only when the file changes."""
    try:
        text = config.INTERVIEW_BANK_FILE.read_text(encoding="utf-8")
    except OSError:
        return load_bank()  # raises InterviewBankError with the reason
    return _bank_cached(text)


def leave(go_home: Callable[[], None]) -> None:
    discard_temp_dir()
    st.session_state.iv = None
    st.session_state.iv_page = "setup"
    st.session_state.mode = None
    go_home()


def discard_temp_dir() -> None:
    if st.session_state.iv_temp_dir:
        shutil.rmtree(st.session_state.iv_temp_dir, ignore_errors=True)
        st.session_state.iv_temp_dir = None


# ---------------------------------------------------------------------------------------
# Setup


def _history_uploads(cloud: bool) -> list[dict[str, Any]]:
    uploads = st.file_uploader(
        "Earlier interview reports (.json), to avoid repeated questions"
        + (" and spot habits" if cloud else ""),
        type=["json"],
        accept_multiple_files=True,
        key="iv_history_uploads",
        help="The 'Download metrics (.json)' files from earlier interviews. "
        "They are only read in memory, never stored.",
    )
    payloads = []
    for upload in uploads or []:
        try:
            payload = json.loads(upload.getvalue())
            recent_question_ids_from_reports([payload])
            payloads.append(payload)
        except (ValueError, AttributeError, TypeError, KeyError):
            st.warning(f"{upload.name} is not a Speech Coach interview report, so it was skipped.")
    return payloads


def _recent(cloud: bool, uploads: list[dict[str, Any]]) -> list[list[str]]:
    if cloud:
        return recent_question_ids_from_reports(uploads)
    with closing(storage.connect()) as conn:
        saved = storage.recent_interview_question_ids(conn, RECENT_INTERVIEWS)
    # Uploaded reports count too, but not the same interview twice.
    known = {tuple(ids) for ids in saved}
    extra = [ids for ids in recent_question_ids_from_reports(uploads) if tuple(ids) not in known]
    return (saved + extra)[:RECENT_INTERVIEWS]


def _progress_table() -> None:
    with closing(storage.connect()) as conn:
        rows = storage.recent_interviews(conn)
    table = []
    for row in rows:
        report = json.loads(row["report"]) if row["report"] else None
        if not report:
            continue
        averages = {a["metric"]: a["shown"] for a in report["summary"]["averages"]}
        table.append(
            {
                "Date": row["started_at"].replace("T", " ")[:16],
                "Interviewer": report["persona"]["name"],
                "Answers": report["summary"]["answers"],
                "Pace": averages.get("Pace"),
                "Fillers/min": averages.get("Fillers per minute"),
                "Falling endings": averages.get("Falling statement endings"),
            }
        )
    if table:
        st.markdown("**Your recent interviews**")
        st.dataframe(table, hide_index=True)


def setup_page(bank: Bank, cloud: bool, go_home: Callable[[], None]) -> None:
    st.title("🎤 Interview practice")
    st.write(
        "An interviewer asks you questions out loud. Answer each one as you would in a real "
        "interview; you get a report on how you sounded and what you said."
    )
    personas = list(bank.personas)
    persona: Persona = st.radio(
        "Interviewer",
        personas,
        format_func=lambda p: f"{p.name}, {p.title}",
        captions=[f"{p.level.capitalize()} level. {p.style}" for p in personas],
        key="iv_persona",
    )
    count = st.radio("Main questions", QUESTION_COUNTS, index=1, horizontal=True, key="iv_count")
    others = [p.name for p in panel(bank, persona, True)[1:]]
    left, right = st.columns(2)
    follow_ups = left.toggle("Follow-ups", value=True, key="iv_follow_ups")
    hide_text = left.toggle(
        "Hide question text",
        key="iv_hide_text",
        help="On: you only hear the question, as in a real interview.",
    )
    mixed = right.toggle(
        "Mixed panel",
        key="iv_mixed",
        disabled=not others,
        help=(
            f"Questions from every {persona.level}-level interviewer: "
            + ", ".join([persona.name, *others])
            if others
            else f"{persona.name} is the only {persona.level}-level interviewer."
        ),
    )
    smart = False
    if smart_followup.available():
        smart = right.toggle(
            "Smart follow-ups",
            key="iv_smart",
            help="Claude writes the follow-up in the interviewer's voice; "
            "the rules are used if that fails.",
        )

    uploads = _history_uploads(cloud)
    recent = _recent(cloud, uploads)
    if recent:
        used = len({qid for ids in recent for qid in ids})
        st.caption(f"Avoiding {used} question(s) from your last {len(recent)} interview(s).")
    if not cloud:
        _progress_table()

    back, _, start = st.columns([1, 2, 1])
    back.button("← Back", on_click=leave, args=(go_home,), key="iv_back_setup")
    if start.button("Start interview", type="primary", key="iv_start"):
        settings = InterviewSettings(
            persona_id=persona.id,
            count=count,
            follow_ups=follow_ups,
            hide_text=hide_text,
            mixed=mixed and bool(others),
            smart=smart,
        )
        selection = select_questions(
            bank, persona, count, mixed=settings.mixed, recent=recent, rng=RNG
        )
        begin(settings, persona, selection.questions, selection.reused, cloud, uploads)
        st.rerun()


def begin(
    settings: InterviewSettings,
    persona: Persona,
    questions: list[Question],
    reused: int,
    cloud: bool,
    uploads: list[dict[str, Any]],
) -> None:
    discard_temp_dir()
    settings_json = {k: v for k, v in vars(settings).items() if k != "persona_id"}
    if cloud:
        interview_id = storage.new_session_id()
        st.session_state.iv_temp_dir = tempfile.mkdtemp(prefix="speech-coach-")
    else:
        with closing(storage.connect()) as conn:
            interview_id = storage.create_interview(
                conn, persona.id, persona.level, settings.mixed, settings_json
            )
        audio.session_dir(interview_id)
    st.session_state.iv = Interview(
        id=interview_id,
        settings=settings,
        level=persona.level,
        question_ids=[q.id for q in questions],
        started=datetime.now().isoformat(timespec="seconds"),
        reused=reused,
    )
    st.session_state.iv_history = uploads
    st.session_state.iv_processed = {}
    st.session_state.iv_pending = {}
    st.session_state.iv_page = "question"
    goto_question(0)


def goto_question(index: int) -> None:
    st.session_state.iv_index = index
    st.session_state.iv_part = "main"
    st.session_state.iv_show_text = False
    st.session_state.iv_take = 1
    set_phase("speaking")


def set_phase(phase: str) -> None:
    st.session_state.iv_phase = phase
    if phase == "thinking":
        st.session_state.iv_think_started = time.time()
    elif phase == "recording":
        st.session_state.iv_record_started = time.time()


# ---------------------------------------------------------------------------------------
# Question pages


def voice_part(text: str, persona: Persona) -> dict[str, Any]:
    return {"text": text, "rate": persona.voice_rate, "voice": persona.voice}


def utterance(bank: Bank, iv: Interview, index: int, part: str) -> list[dict[str, Any]]:
    """What the interviewer says: openings for new voices, then the question or follow-up."""
    question = bank.question(iv.question_ids[index])
    persona = bank.persona(question.persona_id)
    if part == "follow":
        return [voice_part(iv.answers[question.id].follow_up.text, persona)]
    parts = []
    lead = bank.persona(iv.settings.persona_id)
    seen_before = {bank.question(q).persona_id for q in iv.question_ids[:index]}
    if index > 0:
        seen_before.add(lead.id)  # the lead opened the interview at question 1
    if index == 0 and persona != lead:
        parts.append(voice_part(lead.opening, lead))
    if persona.id not in seen_before:
        parts.append(voice_part(persona.opening, persona))
    parts.append(voice_part(question.text, persona))
    return parts


def current_text(bank: Bank, iv: Interview) -> str:
    question = bank.question(iv.question_ids[st.session_state.iv_index])
    if st.session_state.iv_part == "follow":
        return iv.answers[question.id].follow_up.text
    return question.text


def repeat_question() -> None:
    st.session_state.iv_nonce += 1
    set_phase("speaking")


def show_text() -> None:
    st.session_state.iv_show_text = True


def pending_key(question_id: str, part: str | None = None) -> str:
    return f"{question_id}:{part or st.session_state.iv_part}"


def drop_pending(question_id: str | None = None) -> None:
    """Forget saved answers waiting for analysis (one question's, or all) and their files."""
    pending: dict[str, dict[str, Any]] = st.session_state.iv_pending
    for key in list(pending):
        if question_id is None or key.split(":")[0] == question_id:
            path = pending.pop(key).get("path")
            if path and st.session_state.iv_temp_dir:  # cloud: keep nothing on disk
                audio.cleanup(Path(path), audio.wav_path_for(Path(path)))


def rerecord(iv: Interview, question_id: str) -> None:
    """Clear the current part's answer (a main answer also drops its follow-up)."""
    st.session_state.iv_pending.pop(pending_key(question_id), None)
    answer = iv.answer(question_id)
    if st.session_state.iv_part == "follow":
        answer.follow_up_result = None
    else:
        iv.answers.pop(question_id, None)
    st.session_state.iv_take += 1
    set_phase("recording")


def skip_no_speech(iv: Interview, question_id: str) -> None:
    """Skip after a take with no speech: drop it (a main answer drops the question)."""
    if st.session_state.iv_part == "follow":
        iv.answer(question_id).follow_up_result = None
    else:
        iv.answers.pop(question_id, None)
    next_question(iv, question_id)


def retry_analysis(question_id: str) -> None:
    pending = st.session_state.iv_pending.get(pending_key(question_id))
    if pending:
        pending["error"] = None


def next_question(iv: Interview, question_id: str) -> None:
    """Next / Skip: always moves on, whatever state the current question is in."""
    drop_pending(question_id)
    index = st.session_state.iv_index
    if not (iv.answers.get(question_id) and iv.answers[question_id].result):
        iv.answers.pop(question_id, None)  # skipped: no half-finished answer in the report
    if index >= len(iv.question_ids) - 1:
        st.session_state.iv_page = "summary"
    else:
        goto_question(index + 1)


def end_early() -> None:
    drop_pending()
    st.session_state.iv_page = "summary"


@st.fragment(run_every=1)
def think_countdown() -> None:
    left = THINK_S - (time.time() - st.session_state.iv_think_started)
    if left <= 0:
        set_phase("recording")
        st.rerun()
    st.markdown(f"### 🤔 Think… {math.ceil(left)}")


def recorder_info(uploaded, take: int) -> dict:
    """Which take this is (number, content id, size) and what the browser reported."""
    info: dict[str, Any] = {
        "take": take,
        "file_id": uploaded.file_id,
        "bytes": len(uploaded.getvalue()),
    }
    if isinstance(uploaded, recorder.Recording):
        info.update(browser_seconds=uploaded.seconds, **uploaded.settings, **uploaded.stats)
    return info


def base_dir(cloud: bool) -> Path | None:
    return Path(st.session_state.iv_temp_dir) if cloud else None


def save_pending(bank: Bank, iv: Interview, question: Question, recording, cloud: bool) -> None:
    """Keep a new answer safe before any analysis: in session state and on disk.

    The recorder's value exists only on the run right after recording stops, so a rerun
    during the (long) analysis would otherwise lose it.
    """
    part = st.session_state.iv_part
    data = recording.getvalue()
    ext = Path(recording.name).suffix or ".wav"
    task = question_task(bank, question, part == "follow")
    path = audio.save_recording(iv.id, task.id, data, ext, base_dir=base_dir(cloud))
    st.session_state.iv_pending[pending_key(question.id)] = {
        "part": part,
        "data": data,
        "ext": ext,
        "recorder": recorder_info(recording, st.session_state.iv_take),
        "path": str(path),
        "error": None,
    }
    widget = f"{question.id}:{part}:{st.session_state.iv_take}"
    st.session_state.iv_processed[widget] = recording.file_id
    log.info(
        "Interview answer %s take %d saved (%d bytes, id %s, browser %s s); analysing",
        pending_key(question.id),
        st.session_state.iv_take,
        len(data),
        recording.file_id,
        getattr(recording, "seconds", None),
    )
    set_phase("processing")


def run_pipeline(bank, iv, question, pending, get_model, cloud, step):
    """The analysis itself: (TakeResult, checklist, follow-up) for a saved answer."""
    followup = pending["part"] == "follow"
    step("Loading speech model")
    model_name, compute_type = config.whisper_settings()
    model = get_model(model_name, compute_type)
    result = process_take(
        task=question_task(bank, question, followup),
        session_id=iv.id,
        data=pending["data"],
        ext=pending["ext"],
        source="mic",
        model=model,
        model_label=f"{model_name} ({compute_type})",
        cloud=cloud,
        base_dir=base_dir(cloud),
        recorder=pending["recorder"],
        on_step=step,
    )
    checklist, follow = None, None
    if not followup and has_speech(result.transcript):  # no rules on an empty answer
        step("Choosing follow-up")
        checklist, follow = pick_follow_up(bank, iv, question, result)
    return result, checklist, follow


def pick_follow_up(bank: Bank, iv: Interview, question: Question, result: TakeResult):
    persona = bank.persona(question.persona_id)
    facts = answer_facts(bank, question, iv.level, result.transcript, result.duration_s)
    checklist = content_checklist(bank, question, facts)
    follow = None
    if iv.settings.follow_ups:
        if iv.settings.smart and smart_followup.available():
            text = smart_followup.smart_follow_up(persona, question, result.transcript)
            if text:
                follow = FollowUp("smart", text)
        if follow is None:
            follow = choose_follow_up(bank, facts, RNG, persona.title, question.restatement)
    return checklist, follow


def save_progress(iv: Interview, cloud: bool) -> None:
    if not cloud:
        with closing(storage.connect()) as conn:
            storage.update_interview(conn, iv.id, question_ids=iv.answered_ids())


def error_message(err: Exception) -> str:
    if isinstance(err, audio.ConversionError):
        return f"Your answer could not be analysed: the recording could not be read as audio. {err}"
    return f"Your answer could not be analysed ({type(err).__name__}: {err})."


def process_pending(bank, iv, question, get_model, cloud) -> None:
    """Analyse the saved answer in the main script run; safe to run again after a rerun.

    A rerun that stops this run part-way (Streamlit raises a BaseException for that, which
    the except below doesn't catch) leaves the saved answer in place, so the next run starts
    the analysis again. Errors stop here and wait for Retry, Re-record or Skip.
    """
    key = pending_key(question.id)
    pending = st.session_state.iv_pending.get(key)
    if pending is None:  # nothing saved (e.g. the session was reset): record again
        set_phase("recording")
        st.rerun()
    if pending["error"] is None:
        with st.status("Analysing your answer…", expanded=True) as status:
            try:
                outcome = run_pipeline(
                    bank, iv, question, pending, get_model, cloud, lambda s: status.write(f"{s}…")
                )
            except Exception as err:
                log.exception("Analysis failed for interview answer %s", key)
                pending["error"] = error_message(err)
                status.update(label="Analysis failed", state="error", expanded=False)
                outcome = None
            else:
                if outcome is not None:
                    status.update(label="Answer analysed", state="complete", expanded=False)
    if pending["error"] is not None:
        st.error(pending["error"], icon="⚠️")
        left, right = st.columns(2)
        left.button("Retry analysis", on_click=retry_analysis, args=(question.id,), key="iv_retry")
        right.button(
            "Re-record answer", on_click=rerecord, args=(iv, question.id), key="iv_rerec_err"
        )
        return
    if outcome is None:  # still working (only when the pipeline is replaced in tests)
        return
    store_outcome(iv, question, outcome, cloud)
    st.session_state.iv_pending.pop(key, None)
    st.rerun()


def store_outcome(iv: Interview, question: Question, outcome, cloud: bool) -> None:
    result, checklist, follow = outcome
    answer = iv.answer(question.id)
    spoke = has_speech(result.transcript)
    if not spoke:
        log.info("No speech in interview answer %s", pending_key(question.id))
    if st.session_state.iv_part == "follow":
        answer.follow_up_result = result
        set_phase("answered" if spoke else "no_speech")
        return
    answer.result = result
    answer.follow_up_result = None
    answer.checklist, answer.follow_up = (checklist or {}), (follow if spoke else None)
    if not spoke:
        set_phase("no_speech")
        return
    save_progress(iv, cloud)
    if follow:
        st.session_state.iv_part = "follow"
        st.session_state.iv_show_text = False
        st.session_state.iv_take = 1
        set_phase("speaking")
    else:
        set_phase("answered")


def answer_card(title: str, result: TakeResult, follow_up: str | None, asker: str) -> None:
    """A short result right after an answer: transcript, pace, fillers, endings, follow-up."""
    words = result.transcript.split()
    short = " ".join(words[:SHORT_WORDS]) + (" …" if len(words) > SHORT_WORDS else "")
    st.markdown(f"**{title}** · {result.duration_s:.0f} s")
    st.markdown(f"> {short}" if words else "> _(no words recognised)_")
    if len(words) > SHORT_WORDS:
        with st.expander("Full transcript"):
            st.write(result.transcript)
    columns = st.columns(len(TILE_METRICS))
    for column, name in zip(columns, TILE_METRICS, strict=True):
        if name in result.metrics:
            column.metric(*format_metric(name, result.metrics[name]))
        else:
            column.metric(format_metric(name, 0)[0], "–")
    for warning in result.warnings:
        st.warning(warning, icon="⚠️")
    if follow_up:
        st.markdown(f"**Follow-up from {asker}:** {follow_up}")


def no_speech_panel(iv: Interview, question: Question, part: str) -> None:
    """An empty take: say so, and offer Re-record (the default) or Skip."""
    answer = iv.answers.get(question.id)
    result = answer and (answer.follow_up_result if part == "follow" else answer.result)
    st.warning(NO_SPEECH, icon="🎙️")
    if result:
        heard = result.transcript.strip()
        st.caption(
            f"{result.duration_s:.0f} s recorded"
            + (f"; only heard “{heard}”." if heard else "; no words recognised.")
            + " Watch the level meter while you speak."
        )
    left, right = st.columns(2)
    left.button(
        "Re-record answer",
        type="primary",
        on_click=rerecord,
        args=(iv, question.id),
        key="iv_rerec_empty",
    )
    right.button(
        "Skip follow-up" if part == "follow" else "Skip question",
        on_click=skip_no_speech,
        args=(iv, question.id),
        key="iv_skip_empty",
    )


def question_page(bank: Bank, cloud: bool, get_model) -> None:
    iv: Interview = st.session_state.iv
    index = st.session_state.iv_index
    part = st.session_state.iv_part
    phase = st.session_state.iv_phase
    question = bank.question(iv.question_ids[index])
    persona = bank.persona(question.persona_id)
    total = len(iv.question_ids)
    answer = iv.answers.get(question.id)

    st.progress(index / total, text=f"Question {index + 1} of {total}")
    if index == 0 and iv.reused:
        st.caption(
            f"{iv.reused} question(s) come from recent interviews: not enough new ones left."
        )
    st.subheader(f"{persona.name} · {persona.title}")

    # The main answer's result stays on screen while its follow-up is asked and answered.
    if part == "follow" and answer and answer.result:
        answer_card("Your answer", answer.result, answer.follow_up.text, persona.name)
        st.divider()
        st.caption("Follow-up question")

    text = current_text(bank, iv)
    text_visible = not iv.settings.hide_text or st.session_state.iv_show_text

    # Only the speaking and thinking phases render anything that reruns the page by itself
    # (the speech component, the countdown fragment). Recording counts down in the browser,
    # and processing renders nothing that reruns, so the analysis isn't interrupted.
    if phase == "speaking":
        event = speaker.speak(
            key=f"spk_{iv.id}_{question.id}_{part}",
            utterance_id=f"{question.id}:{part}",
            parts=utterance(bank, iv, index, part),
            speaker=persona.name,
            nonce=st.session_state.iv_nonce,
        )
        if event == "unavailable":
            st.session_state.iv_show_text = True
            text_visible = True
        if event in ("ended", "unavailable"):
            set_phase("thinking")
            phase = "thinking"

    if text_visible:
        st.info(text, icon="💬")

    if phase in ("speaking", "thinking", "recording"):
        buttons = st.columns(3)
        buttons[0].button("🔁 Repeat question", on_click=repeat_question, key="iv_repeat")
        if not text_visible:
            buttons[1].button("Show question text", on_click=show_text, key="iv_show")
        if phase == "speaking":
            buttons[2].button(
                "Start answering", on_click=set_phase, args=("thinking",), key="iv_skip_speech"
            )
    elif not text_visible:
        st.button("Show question text", on_click=show_text, key="iv_show")

    if phase == "thinking":
        if time.time() - st.session_state.iv_think_started >= THINK_S:
            set_phase("recording")
            phase = "recording"
        else:
            think_countdown()

    if phase == "recording":
        key = f"mic_{iv.id}_{question.id}_{part}_{st.session_state.iv_take}"
        recording = recorder.raw_recorder(key=key, guide_s=bank.time_limit(question.type))
        widget = f"{question.id}:{part}:{st.session_state.iv_take}"
        if recording is not None and st.session_state.iv_processed.get(widget) != recording.file_id:
            save_pending(bank, iv, question, recording, cloud)
            st.rerun()

    work = st.container()  # the analysis shows here, above the navigation

    if phase == "no_speech":
        no_speech_panel(iv, question, part)
    elif phase == "answered" and answer:
        result = answer.follow_up_result if part == "follow" else answer.result
        if result:
            title = "Your follow-up answer" if part == "follow" else "Your answer"
            answer_card(title, result, None, persona.name)
        st.button("Re-record answer", on_click=rerecord, args=(iv, question.id), key="iv_rerecord")

    # Navigation renders in every phase (also while analysing or after an error).
    st.divider()
    last = index == total - 1
    nav, end = st.columns(2)
    if phase == "no_speech":
        pass  # Re-record and Skip are in the no-speech panel above
    elif answer and answer.result:
        nav.button(
            "Finish interview →" if last else "Next question →",
            type="primary",
            on_click=next_question,
            args=(iv, question.id),
            key="iv_next",
        )
    else:
        failed = (st.session_state.iv_pending.get(pending_key(question.id)) or {}).get("error")
        nav.button(
            "Skip to next question" if failed else "Skip question",
            on_click=next_question,
            args=(iv, question.id),
            key="iv_skip",
        )
    end.button("End interview now", on_click=end_early, key="iv_end")

    # The long work comes last, so every button above is already on screen.
    if phase == "processing":
        with work:
            process_pending(bank, iv, question, get_model, cloud)


# ---------------------------------------------------------------------------------------
# Summary


def history_payloads(iv: Interview, cloud: bool) -> list[dict[str, Any]]:
    payloads = list(st.session_state.iv_history)
    if not cloud:
        with closing(storage.connect()) as conn:
            payloads += storage.interview_reports(conn, exclude=iv.id)
    return payloads


def summary_page(bank: Bank, cloud: bool, go_home: Callable[[], None]) -> None:
    iv: Interview = st.session_state.iv
    mode = "cloud" if cloud else "local"
    st.header("Interview summary")
    try:
        payload = interview_report.build_payload(
            bank, iv, mode=mode, history=history_payloads(iv, cloud)
        )
        report_md = interview_report.build_markdown(payload)
        metrics_json = interview_report.build_json(payload)
        if not cloud:
            config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            (config.REPORTS_DIR / f"interview-{iv.id}.md").write_text(report_md, encoding="utf-8")
            (config.REPORTS_DIR / f"interview-{iv.id}.json").write_text(
                metrics_json, encoding="utf-8"
            )
            with closing(storage.connect()) as conn:
                storage.update_interview(
                    conn, iv.id, question_ids=iv.answered_ids(), report=json.loads(metrics_json)
                )
    except Exception as err:
        log.exception("Interview report failed for %s", iv.id)
        st.error(f"The report could not be built ({type(err).__name__}: {err}).", icon="⚠️")
        finish_button(iv, cloud, go_home)
        return

    persona = payload["persona"]
    st.caption(
        f"{persona['name']}, {persona['title']} · {payload['level']} level · "
        f"speaking time {interview_report.format_duration(payload['total_speaking_s'])}"
    )
    st.markdown("\n".join(interview_report.summary_lines(payload)))
    for q in payload["questions"]:
        status = "✅" if q["answered"] else "⬜"
        with st.expander(f"{status} Q{q['number']}. {q['text']}"):
            st.markdown("\n".join(interview_report.question_lines(q, payload["level"])))

    left, right = st.columns(2)
    left.download_button(
        "Download report (.md)", report_md, f"speech-coach-interview-{iv.id}.md", "text/markdown"
    )
    right.download_button(
        "Download metrics (.json)",
        metrics_json,
        f"speech-coach-interview-{iv.id}.json",
        "application/json",
    )
    if cloud:
        st.caption("Download your report now: nothing is kept after you close this tab.")

    st.subheader("Get detailed feedback in Claude")
    st.caption(
        "Copy this prompt (copy icon, top right) and paste it into Claude to get each answer "
        "scored and your weakest answer rewritten."
    )
    st.code(interview_report.claude_prompt(payload, bank), language=None, wrap_lines=True)

    finish_button(iv, cloud, go_home)


def finish_button(iv: Interview, cloud: bool, go_home: Callable[[], None]) -> None:
    if st.button("Finish", type="primary", key="iv_finish"):
        if not cloud:
            with closing(storage.connect()) as conn:
                storage.update_interview(conn, iv.id, completed=True)
        leave(go_home)
        st.rerun()


# ---------------------------------------------------------------------------------------


def render(cloud: bool, get_model, go_home: Callable[[], None]) -> None:
    """Entry point from app.py when Interview mode is on."""
    init_state()
    try:
        bank = get_bank()
    except InterviewBankError as err:
        st.error(f"The interview question bank could not be loaded.\n\n{err}")
        st.button("← Back", on_click=leave, args=(go_home,), key="iv_back_error")
        return
    page = st.session_state.iv_page
    if page == "setup" or st.session_state.iv is None:
        setup_page(bank, cloud, go_home)
    elif page == "summary":
        summary_page(bank, cloud, go_home)
    else:
        question_page(bank, cloud, get_model)
