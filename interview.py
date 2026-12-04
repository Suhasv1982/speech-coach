"""Interview mode: question selection and the state of one interview.

Questions are drawn at random from the chosen persona (or, for a mixed panel, from every
persona at that persona's level), leaving out questions answered in the last three
interviews. At most one intro question is asked, and it goes first. When too few fresh
questions are left, the least recently used ones fill the gap.
"""

import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from interview_bank import Bank, Persona, Question
from interview_rules import FollowUp
from pipeline import TakeResult
from tasks import Task

QUESTION_COUNTS = (3, 5, 8)
RECENT_INTERVIEWS = 3
FOLLOWUP_SUFFIX = "_fu"
MIN_ANSWER_WORDS = 5  # fewer recognised words than this counts as no speech


def has_speech(transcript: str | None) -> bool:
    """Whether an answer has enough words to analyse (an empty or near-empty take doesn't)."""
    return len((transcript or "").split()) >= MIN_ANSWER_WORDS


@dataclass(frozen=True)
class Selection:
    questions: list[Question]
    reused: int = 0  # questions repeated from recent interviews because the pool ran out


def panel(bank: Bank, persona: Persona, mixed: bool) -> list[Persona]:
    """The interviewers: the chosen persona first, then the others at its level if mixed."""
    if not mixed:
        return [persona]
    return [persona, *(p for p in bank.personas if p.level == persona.level and p != persona)]


def _interleave(lists: list[list[Question]]) -> list[Question]:
    out = []
    for i in range(max((len(x) for x in lists), default=0)):
        out += [x[i] for x in lists if i < len(x)]
    return out


def select_questions(
    bank: Bank,
    persona: Persona,
    n: int,
    *,
    mixed: bool = False,
    recent: Iterable[Iterable[str]] = (),
    rng: random.Random | None = None,
) -> Selection:
    """Pick n questions. recent: question ids per earlier interview, newest first."""
    rng = rng or random.Random()
    last_used: dict[str, int] = {}  # question id -> how many interviews ago (0 = newest)
    for age, ids in enumerate(recent):
        for qid in ids:
            last_used.setdefault(qid, age)

    personas = panel(bank, persona, mixed)
    fresh_by_persona: list[list[Question]] = []
    for p in personas:
        questions = [q for q in p.questions if q.id not in last_used]
        rng.shuffle(questions)
        fresh_by_persona.append(questions)
    lead, others = fresh_by_persona[0], fresh_by_persona[1:]
    rng.shuffle(others)
    fresh = _interleave([lead, *others])
    reused = [q for p in personas for q in p.questions if q.id in last_used]
    rng.shuffle(reused)
    reused.sort(key=lambda q: -last_used[q.id])  # oldest use first
    ordered = fresh + reused

    chosen: list[Question] = []
    intro = next((q for q in ordered if q.type == "intro"), None)
    if intro is not None:
        chosen.append(intro)
    chosen += [q for q in ordered if q.type != "intro"][: n - len(chosen)]
    if len(chosen) < n:  # not enough other questions: allow a second intro
        chosen += [q for q in ordered if q not in chosen][: n - len(chosen)]
    return Selection(chosen, reused=sum(q.id in last_used for q in chosen))


def recent_question_ids_from_reports(
    payloads: Iterable[Mapping[str, Any]], n: int = RECENT_INTERVIEWS
) -> list[list[str]]:
    """Question ids per uploaded interview report, newest first (by the report's date)."""
    found = []
    for payload in payloads:
        questions = payload.get("questions")
        if payload.get("kind") != "interview" or not isinstance(questions, list):
            raise ValueError("not a Speech Coach interview report")
        ids = [q["question_id"] for q in questions if isinstance(q, Mapping) and q.get("answered")]
        found.append((str(payload.get("date", "")), ids))
    found.sort(key=lambda item: item[0], reverse=True)
    return [ids for _, ids in found if ids][:n]


def question_task(bank: Bank, question: Question, followup: bool = False) -> Task:
    """A spontaneous Task so the assessment pipeline can analyse the answer unchanged."""
    return Task(
        id=question.id + (FOLLOWUP_SUFFIX if followup else ""),
        title=("Follow-up: " if followup else "") + question.text,
        type="spontaneous",
        time_limit_s=bank.time_limit(question.type),
        instructions=question.text,
    )


@dataclass
class Answer:
    """One main question: its answer, the follow-up asked (if any) and its answer."""

    question_id: str
    result: TakeResult | None = None
    checklist: dict[str, Any] = field(default_factory=dict)
    follow_up: FollowUp | None = None
    follow_up_result: TakeResult | None = None


@dataclass
class InterviewSettings:
    persona_id: str
    count: int = 5
    follow_ups: bool = True
    hide_text: bool = False
    mixed: bool = False
    smart: bool = False


@dataclass
class Interview:
    id: str
    settings: InterviewSettings
    level: str
    question_ids: list[str]
    started: str  # ISO date and time
    answers: dict[str, Answer] = field(default_factory=dict)
    reused: int = 0

    def answer(self, question_id: str) -> Answer:
        return self.answers.setdefault(question_id, Answer(question_id))

    def answered_ids(self) -> list[str]:
        return [q for q in self.question_ids if q in self.answers and self.answers[q].result]
