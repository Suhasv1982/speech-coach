"""Interview answers survive reruns during analysis, and errors never trap the user.

Reproduces the Community Cloud bug: a long answer was being transcribed when a rerun (the
timer fragment ticking, the speech component) stopped the script run. The recorder's value
is a one-shot trigger, so the next run had no recording: analysis never finished and Next
never appeared.
"""

import json
import logging
import random
import time
from contextlib import closing

import pytest
import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import RerunException
from streamlit.runtime.scriptrunner_utils.script_requests import RerunData
from streamlit.testing.v1 import AppTest

import config
import interview_report
import interview_ui
import recorder
import speaker
import speech_model
import storage
from tests.conftest import FakeWhisperModel


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def labels(at: AppTest) -> list[str]:
    return [b.label for b in at.button]


class SlowModel:
    """The real tiny.en model, slowed down; the first transcription is interrupted.

    Streamlit stops a running script by raising RerunException at the next st call once a
    rerun request arrives; the first call does exactly that, mid-analysis.
    """

    def __init__(self, model, delay_s: float = 1.0):
        self.model = model
        self.delay_s = delay_s
        self.calls = 0

    def transcribe(self, *args, **kwargs):
        self.calls += 1
        time.sleep(self.delay_s)
        if self.calls == 1:
            raise RerunException(RerunData())
        return self.model.transcribe(*args, **kwargs)


def trigger_recorder(monkeypatch, data: bytes) -> dict[str, int]:
    """Like the browser recorder: the recording is there only on the run right after it stops."""
    calls: dict[str, int] = {}

    def fake_recorder(key, **kwargs):
        calls[key] = calls.get(key, 0) + 1
        return recorder.Recording(data=data, mime="audio/wav") if calls[key] == 1 else None

    monkeypatch.setattr(recorder, "raw_recorder", fake_recorder)
    return calls


def slow_speaker(monkeypatch) -> None:
    """The speech component reruns the page a couple of times before it reports 'ended'."""
    renders: dict[tuple[str, int], int] = {}

    def fake_speak(key, utterance_id, parts, speaker, nonce=0):
        renders[(key, nonce)] = renders.get((key, nonce), 0) + 1
        return "ended" if renders[(key, nonce)] > 2 else None

    monkeypatch.setattr(speaker, "speak", fake_speak)


def start_interview(at: AppTest, follow_ups: bool = False) -> None:
    button(at, "Start interview practice").click().run()
    at.radio(key="iv_count").set_value(3).run()
    if not follow_ups:
        at.toggle(key="iv_follow_ups").set_value(False).run()
    at.button(key="iv_start").click().run()


def reruns(at: AppTest, n: int) -> None:
    for _ in range(n):
        at.run()
        assert not at.exception, at.exception


@pytest.fixture
def fresh_model_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.mark.real_model
def test_slow_real_pipeline_survives_reruns(
    monkeypatch, answer_wav, cached_tiny_model, fresh_model_cache
):
    slow = SlowModel(cached_tiny_model)
    monkeypatch.setattr(speech_model, "load_model", lambda *a, **k: slow)
    monkeypatch.setattr(interview_ui, "THINK_S", 0.2)
    monkeypatch.setattr(interview_ui, "RNG", random.Random(3))
    slow_speaker(monkeypatch)
    trigger_recorder(monkeypatch, answer_wav.read_bytes())

    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=120).run()
    start_interview(at)
    iv = at.session_state.iv
    first = iv.question_ids[0]

    # Speech component reruns, then the think countdown's reruns.
    reruns(at, 3)
    time.sleep(0.3)
    # Countdown over: the recorder appears and delivers the answer (once), the analysis is
    # interrupted by a rerun mid-transcription, and the page keeps rerunning.
    reruns(at, 4)

    assert slow.calls >= 2, "the interrupted transcription was never resumed"
    answer = at.session_state.iv.answers.get(first)
    assert answer is not None and answer.result is not None, "the answer was lost"
    assert "migration" in answer.result.transcript.lower()
    assert answer.result.metrics["words_per_minute"] > 0
    assert at.session_state.iv_phase == "answered"
    assert any("migration" in m.value for m in at.markdown)  # inline result

    at.button(key="iv_next").click().run()
    assert not at.exception
    assert at.session_state.iv_index == 1  # reached question 2

    button(at, "End interview now").click().run()
    assert not at.exception
    assert at.header[0].value == "Interview summary"
    payload = interview_report.build_payload(
        interview_ui.get_bank(), at.session_state.iv, mode="test", history=[]
    )
    q1 = payload["questions"][0]
    assert q1["answered"] and "migration" in q1["transcript"].lower()

    if config.cloud_mode():
        assert not any(p.is_file() for p in config.RECORDINGS_DIR.rglob("*"))
    else:
        with closing(storage.connect()) as conn:
            tasks = storage.get_session_tasks(conn, iv.id)
        assert [t["task_id"] for t in tasks] == [first]


def test_pipeline_error_allows_retry_and_skip(monkeypatch, sample_wav, caplog):
    monkeypatch.setattr(interview_ui, "THINK_S", 0)
    monkeypatch.setattr(speaker, "speak", lambda *a, **k: "ended")
    monkeypatch.setattr(
        speech_model,
        "load_model",
        lambda *a, **k: FakeWhisperModel("I led the platform migration."),
    )
    trigger_recorder(monkeypatch, sample_wav.read_bytes())
    real_process_take = interview_ui.process_take
    failing = {"on": True}

    def flaky_process_take(**kwargs):
        if failing["on"]:
            raise RuntimeError("decoder crashed")
        return real_process_take(**kwargs)

    monkeypatch.setattr(interview_ui, "process_take", flaky_process_take)
    st.cache_resource.clear()

    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    start_interview(at)
    reruns(at, 2)
    assert at.session_state.iv_phase == "processing"
    assert any("could not be analysed" in e.value for e in at.error)
    assert {"Retry analysis", "Re-record answer", "Skip to next question"} <= set(labels(at))
    assert "decoder crashed" in caplog.text and "Traceback" in caplog.text

    # Rerunning on its own doesn't retry or lose the saved audio.
    reruns(at, 1)
    assert at.session_state.iv_pending

    # Retry with a working pipeline succeeds.
    failing["on"] = False
    button(at, "Retry analysis").click().run()
    reruns(at, 1)
    first = at.session_state.iv.question_ids[0]
    assert at.session_state.iv.answers[first].result is not None
    assert at.session_state.iv_phase == "answered"

    # Question 2 fails again: Skip still moves on and drops its saved audio.
    failing["on"] = True
    at.button(key="iv_next").click().run()
    reruns(at, 2)
    assert at.session_state.iv_index == 1
    second = at.session_state.iv.question_ids[1]
    assert any("could not be analysed" in e.value for e in at.error)
    button(at, "Skip to next question").click().run()
    assert not at.exception
    assert at.session_state.iv_index == 2
    assert not any(k.startswith(second + ":") for k in at.session_state.iv_pending)
    assert second not in at.session_state.iv.answers

    button(at, "End interview now").click().run()
    assert at.header[0].value == "Interview summary"


def test_skip_and_end_work_while_processing(monkeypatch, sample_wav):
    """Navigation renders in every phase, even before the pipeline has finished."""
    monkeypatch.setattr(interview_ui, "THINK_S", 0)
    monkeypatch.setattr(speaker, "speak", lambda *a, **k: "ended")
    trigger_recorder(monkeypatch, sample_wav.read_bytes())
    monkeypatch.setattr(interview_ui, "run_pipeline", lambda *a, **k: None)  # never finishes
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    start_interview(at)
    reruns(at, 2)
    assert at.session_state.iv_phase == "processing"
    assert "Skip question" in labels(at) and "End interview now" in labels(at)
    first = at.session_state.iv.question_ids[0]
    button(at, "Skip question").click().run()
    assert not at.exception
    assert at.session_state.iv_index == 1
    assert not any(k.startswith(first + ":") for k in at.session_state.iv_pending)
    button(at, "End interview now").click().run()
    assert at.header[0].value == "Interview summary"
    assert not at.session_state.iv_pending


def test_inline_result_shows_metrics_and_follow_up(monkeypatch, sample_wav):
    monkeypatch.setattr(interview_ui, "THINK_S", 0)
    monkeypatch.setattr(interview_ui, "RNG", random.Random(1))
    monkeypatch.setattr(speaker, "speak", lambda *a, **k: "ended")
    monkeypatch.setattr(
        speech_model,
        "load_model",
        lambda *a, **k: FakeWhisperModel("So I think we kind of built the platform."),
    )
    trigger_recorder(monkeypatch, sample_wav.read_bytes())
    st.cache_resource.clear()
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    start_interview(at, follow_ups=True)
    reruns(at, 2)
    iv = at.session_state.iv
    # Question 1 is the intro (no follow-up rules): its result shows before moving on.
    assert at.session_state.iv_phase == "answered"
    page = " ".join(m.value for m in at.markdown)
    assert "built the platform" in page
    shown = {m.label for m in at.metric}
    assert {"Duration", "Pace", "Fillers per minute", "Falling statement endings"} <= shown

    # Question 2: no result number, so a follow-up is asked; the answer's card stays up.
    at.button(key="iv_next").click().run()
    reruns(at, 1)
    answer = iv.answers[iv.question_ids[1]]
    assert answer.follow_up is not None
    assert at.session_state.iv_part == "follow"
    page = " ".join(m.value for m in at.markdown)
    assert "built the platform" in page and answer.follow_up.text in page
    json.dumps(interview_report.build_payload(interview_ui.get_bank(), iv, mode="t", history=[]))


def test_logs_are_quiet_on_success(monkeypatch, sample_wav, caplog):
    caplog.set_level(logging.ERROR)
    monkeypatch.setattr(interview_ui, "THINK_S", 0)
    monkeypatch.setattr(speaker, "speak", lambda *a, **k: "ended")
    monkeypatch.setattr(speech_model, "load_model", lambda *a, **k: FakeWhisperModel())
    trigger_recorder(monkeypatch, sample_wav.read_bytes())
    st.cache_resource.clear()
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    start_interview(at)
    reruns(at, 2)
    assert at.session_state.iv_phase == "answered"
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def no_speech_interview(monkeypatch, sample_wav, transcripts: list[str]) -> AppTest:
    """Follow-ups on; each transcription returns the next text from the list."""
    monkeypatch.setattr(interview_ui, "THINK_S", 0)
    monkeypatch.setattr(interview_ui, "RNG", random.Random(1))
    monkeypatch.setattr(speaker, "speak", lambda *a, **k: "ended")
    texts = iter(transcripts)
    monkeypatch.setattr(speech_model, "load_model", lambda *a, **k: TextsModel(texts))
    calls: dict[str, int] = {}

    def fake_recorder(key, **kwargs):  # one recording per recorder widget (i.e. per take)
        calls[key] = calls.get(key, 0) + 1
        if calls[key] > 1:
            return None
        return recorder.Recording(data=sample_wav.read_bytes(), mime="audio/wav", seconds=0.5)

    monkeypatch.setattr(recorder, "raw_recorder", fake_recorder)
    st.cache_resource.clear()
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    start_interview(at, follow_ups=True)
    return at


class TextsModel:
    def __init__(self, texts):
        self.texts = texts

    def transcribe(self, *args, **kwargs):
        return FakeWhisperModel(next(self.texts)).transcribe(*args, **kwargs)


def test_no_speech_offers_rerecord_and_skip_without_follow_up(monkeypatch, sample_wav):
    rules_ran = []
    real_checklist = interview_ui.content_checklist

    def counting_checklist(*args, **kwargs):
        rules_ran.append(args)
        return real_checklist(*args, **kwargs)

    monkeypatch.setattr(interview_ui, "content_checklist", counting_checklist)
    at = no_speech_interview(
        monkeypatch, sample_wav, ["Um, hello.", "I led the platform migration last year."]
    )
    reruns(at, 2)
    iv = at.session_state.iv
    first = iv.question_ids[0]
    assert at.session_state.iv_phase == "no_speech"
    assert any("No speech detected - check your microphone" in w.value for w in at.warning)
    rerecord = at.button(key="iv_rerec_empty")
    assert (
        rerecord.proto.type == "primary" and at.button(key="iv_skip_empty").label == "Skip question"
    )
    assert "Next question →" not in labels(at) and "End interview now" in labels(at)
    assert iv.answers[first].follow_up is None and iv.answers[first].checklist == {}
    assert not rules_ran, "content checks / follow-up rules ran on an empty answer"

    # Re-record (the default) records a second take and analyses it as usual.
    rerecord.click().run()
    assert at.session_state.iv_take == 2  # a new recorder; the fake one delivers at once
    reruns(at, 2)
    assert at.session_state.iv_phase == "answered"
    result = iv.answers[first].result
    assert "migration" in result.transcript
    assert result.details["recording"]["take"] == 2
    assert result.details["recording"]["file_id"]
    assert rules_ran  # a real answer is checked as usual


def test_skip_after_no_speech_drops_the_answer(monkeypatch, sample_wav):
    at = no_speech_interview(monkeypatch, sample_wav, ["Hello.", "Hello."])
    reruns(at, 2)
    first = at.session_state.iv.question_ids[0]
    assert at.session_state.iv_phase == "no_speech"
    at.button(key="iv_skip_empty").click().run()
    assert not at.exception
    assert at.session_state.iv_index == 1
    assert first not in at.session_state.iv.answers


def test_empty_follow_up_answer_keeps_the_main_answer(monkeypatch, sample_wav):
    at = no_speech_interview(
        monkeypatch,
        sample_wav,
        ["So I think we kind of built the platform.", "So I think we kind of built it.", "Um."],
    )
    reruns(at, 2)  # Q1 (intro): answered, no follow-up
    at.button(key="iv_next").click().run()
    reruns(at, 1)
    iv = at.session_state.iv
    second = iv.question_ids[1]
    assert at.session_state.iv_part == "follow"
    reruns(at, 2)
    assert at.session_state.iv_phase == "no_speech"
    assert at.button(key="iv_skip_empty").label == "Skip follow-up"
    at.button(key="iv_skip_empty").click().run()
    assert not at.exception
    assert at.session_state.iv_index == 2
    answer = iv.answers[second]
    assert answer.result is not None and answer.follow_up_result is None
