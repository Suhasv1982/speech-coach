"""AppTest smoke test: one full interview with mocked speech, recording and transcription."""

import json
import random
from contextlib import closing

import pytest
from streamlit.testing.v1 import AppTest

import config
import interview_ui
import recorder
import speaker
import speech_model
import storage
from tests.conftest import FakeWhisperModel


@pytest.fixture
def mocked_io(monkeypatch, sample_wav):
    """The interviewer 'finishes speaking' at once, and every recording is sample.wav."""
    spoken = []

    def fake_speak(key, utterance_id, parts, speaker, nonce=0):
        spoken.append((utterance_id, [p["text"] for p in parts], [p["voice"] for p in parts]))
        return "ended"

    wav = sample_wav.read_bytes()
    monkeypatch.setattr(speaker, "speak", fake_speak)
    monkeypatch.setattr(interview_ui, "THINK_S", 0)
    monkeypatch.setattr(interview_ui, "RNG", random.Random(7))
    monkeypatch.setattr(
        recorder, "raw_recorder", lambda key, **kw: recorder.Recording(data=wav, mime="audio/wav")
    )
    monkeypatch.setattr(
        speech_model,
        "load_model",
        lambda *a, **k: FakeWhisperModel("So I think we kind of built the platform."),
    )
    return spoken


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_full_interview_with_follow_ups(mocked_io):
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    button(at, "Start interview practice").click().run()
    assert not at.exception
    assert at.title[0].value == "🎤 Interview practice"

    at.radio(key="iv_count").set_value(3).run()
    at.button(key="iv_start").click().run()
    assert not at.exception

    iv = at.session_state.iv
    assert len(iv.question_ids) == 3
    for number in range(3):
        assert not at.exception, at.exception
        qid = iv.question_ids[number]
        answer = at.session_state.iv.answers[qid]
        assert answer.result is not None
        if answer.follow_up:
            assert answer.follow_up_result is not None
        expected = "Finish interview →" if number == 2 else "Next question →"
        assert at.button(key="iv_next").label == expected
        at.button(key="iv_next").click().run()

    assert not at.exception
    assert at.header[0].value == "Interview summary"
    downloads = [b.proto.label for b in at.get("download_button")]
    assert downloads == ["Download report (.md)", "Download metrics (.json)"]
    assert len(at.code) == 1 and "Score each answer 1-5" in at.code[0].value

    # The interviewer opened, then asked every question (and any follow-up).
    first_id, first_parts, voices = mocked_io[0]
    assert first_id.endswith(":main") and len(first_parts) >= 2
    assert set(voices) == {"female"}  # Priya, the default persona, has a female voice
    assert sum(u.endswith(":main") for u, _, _ in mocked_io) == 3

    interview_id = at.session_state.iv.id
    if config.cloud_mode():
        assert not config.DB_PATH.exists()
        assert not any(p.is_file() for p in config.RECORDINGS_DIR.rglob("*"))
    else:
        with closing(storage.connect()) as conn:
            row = conn.execute("SELECT * FROM interviews WHERE id = ?", (interview_id,)).fetchone()
            tasks = storage.get_session_tasks(conn, interview_id)
        assert json.loads(row["question_ids"]) == iv.question_ids
        report = json.loads(row["report"])
        assert report["kind"] == "interview" and len(report["questions"]) == 3
        assert len(tasks) >= 3
        assert (config.REPORTS_DIR / f"interview-{interview_id}.md").exists()

    at.button(key="iv_finish").click().run()
    assert not at.exception
    assert at.title[0].value == "🎙️ Speech Coach"


def test_broken_bank_shows_error_and_keeps_assessment(monkeypatch, tmp_path):
    bad = tmp_path / "interview_bank.yaml"
    bad.write_text("personas: [\n", encoding="utf-8")
    monkeypatch.setattr(config, "INTERVIEW_BANK_FILE", bad)
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    button(at, "Start interview practice").click().run()
    assert not at.exception
    assert any("not valid YAML" in e.value for e in at.error)
    at.button(key="iv_back_error").click().run()
    assert at.button[0].label == "Start new assessment"


def test_smart_toggle_hidden_without_key():
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    button(at, "Start interview practice").click().run()
    assert "iv_smart" not in [t.key for t in at.toggle]
    assert "iv_follow_ups" in [t.key for t in at.toggle]


def test_smart_toggle_shown_with_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    button(at, "Start interview practice").click().run()
    assert "iv_smart" in [t.key for t in at.toggle]
