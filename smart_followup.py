"""Optional "Smart follow-ups": ask Claude for one follow-up question in the persona's voice.

Only used when ANTHROPIC_API_KEY is set (Streamlit secrets or env) and the speaker switches
the toggle on. The model is claude-haiku-5-5 (fast and cheap for one short question), or
SMART_FOLLOWUP_MODEL from secrets/env. Any problem (no SDK, network error, a refusal, an
answer that isn't a single short question) returns None, and the app falls back to the
rule-based follow-ups. Haiku has no server-side refusal fallback, so none is requested.
"""

import logging
from typing import Any

import config
from interview_bank import Persona, Question

log = logging.getLogger("speech_coach")

TIMEOUT_S = 15.0
MAX_CHARS = 300
MAX_TRANSCRIPT_CHARS = 6000

SYSTEM = (
    "You are role-playing an interviewer in a mock job interview, to help a candidate "
    "practise. Stay in character as the interviewer described below. Reply with exactly "
    "one follow-up question you would ask next, in at most 25 words, as plain text: no "
    "preamble, no quotes, no labels, no feedback on the answer."
)


def available() -> bool:
    return bool(config.anthropic_api_key())


def _prompt(persona: Persona, question: Question, transcript: str) -> str:
    answer = transcript.strip()[:MAX_TRANSCRIPT_CHARS] or "(the candidate said nothing)"
    return (
        f"Interviewer: {persona.name}, {persona.title}. Style: {persona.style} "
        f"Interviewing for: {persona.level} level.\n\n"
        f"Question asked ({question.type}): {question.text}\n\n"
        f"Candidate's answer (speech-to-text transcript):\n{answer}\n\n"
        "Ask the one follow-up question this interviewer would ask, probing the weakest "
        "part of the answer."
    )


def clean(text: str) -> str | None:
    """The reply as a single short question, or None if it isn't one."""
    text = " ".join(text.split()).strip().strip("\"'“”").strip()
    if not text or len(text) > MAX_CHARS or not text.endswith("?"):
        return None
    return text


def make_client() -> Any:
    import anthropic  # imported here so the app starts without touching the SDK

    return anthropic.Anthropic(api_key=config.anthropic_api_key(), timeout=TIMEOUT_S, max_retries=1)


def smart_follow_up(
    persona: Persona, question: Question, transcript: str, client: Any = None
) -> str | None:
    """One follow-up question from Claude, or None on any problem."""
    try:
        client = client or make_client()
        response = client.messages.create(
            model=config.smart_followup_model(),
            max_tokens=2000,
            output_config={"effort": "low"},
            system=SYSTEM,
            messages=[{"role": "user", "content": _prompt(persona, question, transcript)}],
        )
    except Exception as err:  # network, auth, rate limit, missing SDK: fall back to rules
        log.warning("Smart follow-up failed (%s); using the rules instead", type(err).__name__)
        return None
    if response.stop_reason != "end_turn":
        log.warning("Smart follow-up stopped with %s; using the rules", response.stop_reason)
        return None
    text = "".join(block.text for block in response.content if block.type == "text")
    question_text = clean(text)
    if question_text is None:
        log.warning("Smart follow-up reply was not a single short question; using the rules")
    return question_text
