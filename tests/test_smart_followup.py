"""Smart follow-ups: Claude is always mocked (tests have no network or API key)."""

from types import SimpleNamespace

import config
import smart_followup
from interview_bank import load_bank

BANK = load_bank()
PERSONA = BANK.persona("cfo")
QUESTION = BANK.question("cf1")


class FakeClient:
    def __init__(self, text="What is the payback period, in months?", stop="end_turn", error=None):
        self.calls = []
        self.response = SimpleNamespace(
            stop_reason=stop, content=[SimpleNamespace(type="text", text=text)]
        )
        self.error = error
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def test_returns_claudes_question_in_persona_voice():
    client = FakeClient()
    text = smart_followup.smart_follow_up(PERSONA, QUESTION, "It will pay back.", client)
    assert text == "What is the payback period, in months?"
    call = client.calls[0]
    assert call["model"] == "claude-haiku-5-5" == config.DEFAULT_SMART_FOLLOWUP_MODEL
    assert "fallbacks" not in call and "betas" not in call  # Haiku: no server-side fallback
    assert "David Brooks" in call["messages"][0]["content"]
    assert "It will pay back." in call["messages"][0]["content"]


def test_model_can_be_overridden_by_env(monkeypatch):
    monkeypatch.setenv("SMART_FOLLOWUP_MODEL", "claude-sonnet-5-5")
    client = FakeClient()
    smart_followup.smart_follow_up(PERSONA, QUESTION, "x", client)
    assert client.calls[0]["model"] == "claude-sonnet-5-5"


def test_model_can_be_overridden_by_secrets(monkeypatch):
    monkeypatch.setenv("SMART_FOLLOWUP_MODEL", "from-env")
    monkeypatch.setattr(config, "_secrets", lambda: {"SMART_FOLLOWUP_MODEL": "from-secrets"})
    client = FakeClient()
    smart_followup.smart_follow_up(PERSONA, QUESTION, "x", client)
    assert client.calls[0]["model"] == "from-secrets"  # secrets win over env


def test_any_error_returns_none():
    client = FakeClient(error=RuntimeError("connection refused"))
    assert smart_followup.smart_follow_up(PERSONA, QUESTION, "x", client) is None


def test_refusal_returns_none():
    client = FakeClient(stop="refusal")
    assert smart_followup.smart_follow_up(PERSONA, QUESTION, "x", client) is None


def test_reply_that_is_not_one_short_question_returns_none():
    assert (
        smart_followup.smart_follow_up(PERSONA, QUESTION, "x", FakeClient("Great answer!")) is None
    )
    long_question = "Why " * 100 + "?"
    assert smart_followup.smart_follow_up(PERSONA, QUESTION, "x", FakeClient(long_question)) is None


def test_quotes_are_stripped():
    assert smart_followup.clean('  "What would you cut first?" ') == "What would you cut first?"


def test_without_a_key_it_is_unavailable_and_never_called(monkeypatch):
    assert not smart_followup.available()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert smart_followup.available()


def test_settings_summary_never_shows_the_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    summary = config.settings_summary()
    assert "ANTHROPIC_API_KEY=env" in summary and "sk-secret-value" not in summary
