"""Interview report: metrics JSON payload, Markdown built from it, and a Claude prompt.

The Markdown is built from the payload, so the two downloads always agree. Delivery metrics
use the same labels and sections as the assessment report (report.py).
"""

import json
from collections.abc import Iterable, Mapping
from typing import Any

from interview import Interview, has_speech, panel
from interview_bank import Bank
from pipeline import TakeResult
from report import (
    DEFINITIONS,
    MODE_NOTES,
    VOICE_DEFINITIONS,
    filler_line,
    format_metric,
    pace_line,
    shorten,
    voice_lines,
)

LEVEL_ROLES = {
    "architect": "Senior / Principal / Lead Data Architect",
    "director": "Director of Data Engineering / Data Platforms",
    "executive": "VP Data & AI / Head of Data / CDO",
}
PACE_TARGET = (130.0, 150.0)
FILLERS_TARGET = 3.0  # per minute, below
FALLING_TARGET = 80.0  # % of statement endings, at least
WEAKEST = 3
HABIT_MIN_INTERVIEWS = 2

LONG_SENTENCE_WORDS = 40  # sentences longer than this are highlighted
NO_SPEECH_MISS = "no speech detected"
NO_SPEECH_NOTE = (
    "_No speech detected: left out of the averages, with no content checks or follow-up._"
)

INTERVIEW_DEFINITIONS = (
    "_Content checks are simple text heuristics on the transcript. The first sentence "
    "answers the question when it has a recommendation, a number or one of the question's "
    "key words; for intro questions a greeting (“Hi, I'm Sam.”) is skipped first. Numbers "
    "include spelled-out ones (“forty percent”), words like half or "
    "twice, and time periods (“a quarter”); a bare “one” is not counted. Result numbers are "
    "the ones that state an outcome: a percentage, money, a count of reports, users or "
    "engineers, or another count or a time period within about six words of a result word "
    "such as cut, saved, earlier, pays back or from … to; “two metadata tables”, a bare "
    "horizon (“three to four years”) or a year is not a result. The no-number follow-up "
    "looks only at result numbers. A question can list key phrases (must_address); an answer "
    "that mentions none of them gets the missed-the-question follow-up. Sentences over 40 "
    "words are highlighted in the sentence table. The structure check "
    "looks for marker phrases for each part of the type's structure and whether they come in "
    "order. Jargon is counted against the bank's jargon list; for director and executive "
    "panels three or more terms is flagged. Hedges: “I think maybe”, “kind of”, “sort of”, "
    "“I just want”, “probably”, “I guess”._"
)


# ---------------------------------------------------------------------------------------
# Payload (the metrics JSON)


def _take(result: TakeResult) -> dict[str, Any]:
    return {
        "source": result.source,
        "model": result.model,
        "duration_s": result.duration_s,
        "transcript": result.transcript,
        "no_speech": not has_speech(result.transcript),
        "metrics": result.metrics,
        **result.details,
    }


def _results(interview: Interview) -> list[TakeResult]:
    out = []
    for qid in interview.question_ids:
        answer = interview.answers.get(qid)
        if answer and answer.result:
            out.append(answer.result)
        if answer and answer.follow_up_result:
            out.append(answer.follow_up_result)
    return out


def build_payload(
    bank: Bank,
    interview: Interview,
    *,
    mode: str | None = None,
    history: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Everything about one interview; history = earlier interview payloads (for habits)."""
    lead = bank.persona(interview.settings.persona_id)
    rules = {rule.id: rule.when for rule in bank.follow_ups}
    questions = []
    for number, qid in enumerate(interview.question_ids, start=1):
        question = bank.question(qid)
        persona = bank.persona(question.persona_id)
        answer = interview.answers.get(qid)
        entry: dict[str, Any] = {
            "number": number,
            "question_id": qid,
            "type": question.type,
            "text": question.text,
            "persona_id": persona.id,
            "persona": f"{persona.name}, {persona.title}",
            "time_limit_s": bank.time_limit(question.type),
            "answered": bool(answer and answer.result),
        }
        if answer and answer.result:
            entry.update(_take(answer.result))
            entry["checklist"] = answer.checklist
        if answer and answer.follow_up:
            follow: dict[str, Any] = {
                "rule_id": answer.follow_up.rule_id,
                "why": rules.get(answer.follow_up.rule_id, "asked by Claude (Smart follow-ups)"),
                "text": answer.follow_up.text,
                "answered": answer.follow_up_result is not None,
            }
            if answer.follow_up_result:
                follow.update(_take(answer.follow_up_result))
            entry["follow_up"] = follow
        questions.append(entry)

    results = _results(interview)
    payload: dict[str, Any] = {
        "kind": "interview",
        "interview_id": interview.id,
        "date": interview.started,
        "persona": {"id": lead.id, "name": lead.name, "title": lead.title, "level": lead.level},
        "panel": [f"{p.name}, {p.title}" for p in panel(bank, lead, interview.settings.mixed)],
        "level": interview.level,
        "mixed_panel": interview.settings.mixed,
        "settings": {
            "questions": interview.settings.count,
            "follow_ups": interview.settings.follow_ups,
            "hide_question_text": interview.settings.hide_text,
            "smart_follow_ups": interview.settings.smart,
        },
        "speech_models": sorted({r.model for r in results if r.model}),
        "total_speaking_s": round(sum(r.duration_s for r in results), 1),
    }
    if mode is not None:
        payload["mode"] = mode
    payload["questions"] = questions
    payload["summary"] = summarise(questions)
    payload["habits"] = repeat_habits([*history, payload])
    return payload


# ---------------------------------------------------------------------------------------
# Summary: averages vs targets, weakest answers


GROUPS = (("main", "Main answers"), ("follow_up", "Follow-ups"))


def _takes(questions: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """(group, take) for every recorded answer: main answers and follow-up answers."""
    takes = []
    for q in questions:
        if q.get("answered"):
            takes.append(("main", q))
        follow = q.get("follow_up") or {}
        if follow.get("answered"):
            takes.append(("follow_up", follow))
    return takes


def spoke(take: Mapping[str, Any]) -> bool:
    """Whether a take has speech (reports from before the no_speech flag: by word count)."""
    if "no_speech" in take:
        return not take["no_speech"]
    return has_speech(take.get("transcript"))


def _weighted(takes: list[dict[str, Any]], metric: str) -> float | None:
    """The metric's mean over takes, each weighted by its speaking time."""
    pairs = [(t["metrics"][metric], t["duration_s"]) for t in takes if metric in t["metrics"]]
    total = sum(seconds for _, seconds in pairs)
    return round(sum(v * seconds for v, seconds in pairs) / total, 1) if total else None


def delivery(takes: list[dict[str, Any]]) -> dict[str, Any]:
    """Pace, fillers and endings over some takes, weighted by speaking time.

    One-line follow-ups and short takes count for as long as they lasted, not as much as a
    two-minute answer.
    """
    seconds = sum(t["duration_s"] for t in takes)
    fillers = sum(t["metrics"].get("filler_count", 0) for t in takes)
    return {
        "answers": len(takes),
        "speaking_s": round(seconds, 1),
        "pace": _weighted(takes, "words_per_minute"),
        "fillers_per_minute": round(fillers / (seconds / 60), 1) if seconds else None,
        "falling_endings_pct": _weighted(takes, "falling_endings_pct"),
        "trailing_off": float(sum(t["metrics"].get("trailing_off_count", 0) for t in takes)),
    }


def summarise(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Averages against targets; takes with no speech are left out."""
    takes = _takes(questions)
    spoken = [(group, t) for group, t in takes if spoke(t)]
    groups = [
        {"group": label, **delivery([t for g, t in spoken if g == group])}
        for group, label in GROUPS
    ]
    overall = delivery([t for _, t in spoken])
    pace, per_minute = overall["pace"], overall["fillers_per_minute"]
    falling, trailing = overall["falling_endings_pct"], overall["trailing_off"]
    averages = [
        _target("Pace", pace, "130–150 wpm", pace is not None and 130 <= pace <= 150, " wpm"),
        _target(
            "Fillers per minute",
            per_minute,
            "under 3",
            per_minute is not None and per_minute < FILLERS_TARGET,
        ),
        _target(
            "Falling statement endings",
            falling,
            "80% or more",
            falling is not None and falling >= FALLING_TARGET,
            "%",
        ),
        _target("Trailing-off sentences", trailing, "0", trailing == 0),
    ]
    return {
        "answers": len(spoken),
        "no_speech": len(takes) - len(spoken),
        "groups": groups,
        "averages": averages,
        "weakest": weakest(questions),
    }


def _shown(value: float | None, unit: str = "") -> str:
    return "–" if value is None else f"{value:g}{unit}"


def _target(name: str, value: float | None, target: str, met: bool, unit: str = "") -> dict:
    return {
        "metric": name,
        "value": value,
        "shown": _shown(value, unit),
        "target": target,
        "met": met,
    }


def misses(question: dict[str, Any]) -> list[str]:
    """Why an answer is weak: one entry per missed target or check."""
    if not spoke(question):
        return [NO_SPEECH_MISS]
    found = []
    m = question.get("metrics", {})
    wpm = m.get("words_per_minute")
    if wpm is not None and not PACE_TARGET[0] <= wpm <= PACE_TARGET[1]:
        found.append(f"pace {wpm:.0f} wpm")
    if m.get("fillers_per_minute", 0) >= FILLERS_TARGET:
        found.append(f"{m['fillers_per_minute']:.1f} fillers/min")
    if m.get("falling_endings_pct") is not None and m["falling_endings_pct"] < FALLING_TARGET:
        found.append(f"{m['falling_endings_pct']:.0f}% falling endings")
    if m.get("trailing_off_count"):
        found.append(f"{m['trailing_off_count']:.0f} trailing off")
    checklist = question.get("checklist") or {}
    if checklist and not checklist["first_sentence"]["answers"]:
        found.append("first sentence didn't answer")
    if checklist.get("structure") and not checklist["structure"]["followed"]:
        found.append("structure not followed")
    follow = question.get("follow_up")
    if follow and follow["rule_id"] not in ("persona_probe", "smart"):
        found.append(f"triggered follow-up `{follow['rule_id']}`")
    return found


def weakest(questions: list[dict[str, Any]], n: int = WEAKEST) -> list[dict[str, Any]]:
    scored = [
        {"number": q["number"], "question_id": q["question_id"], "text": q["text"],
         "misses": misses(q)}
        for q in questions
        if q.get("answered")
    ]  # fmt: skip
    # No speech first, then most misses; stable, so ties keep question order.
    scored.sort(key=lambda s: (s["misses"] != [NO_SPEECH_MISS], -len(s["misses"])))
    return scored[:n]


# ---------------------------------------------------------------------------------------
# Verbal habits across interviews (the interview "repeat offenders")


def habits_in(payload: Mapping[str, Any]) -> set[tuple[str, str]]:
    """(kind, phrase) used anywhere in one interview: fillers, hedges, jargon."""
    found: set[tuple[str, str]] = set()
    for q in payload.get("questions", []):
        for take in (q, q.get("follow_up") or {}):
            for filler in take.get("fillers", []) or []:
                found.add(("filler", str(filler.get("word", "")).lower()))
        checklist = q.get("checklist") or {}
        for hedge in checklist.get("hedges", []):
            found.add(("hedge", hedge))
        for term in (checklist.get("jargon") or {}).get("terms", []):
            found.add(("jargon", term))
    return found


def repeat_habits(
    payloads: Iterable[Mapping[str, Any]], min_interviews: int = HABIT_MIN_INTERVIEWS
) -> list[dict[str, Any]]:
    """Phrases used in at least min_interviews interviews (an interview seen twice counts once)."""
    by_interview: dict[str, set[tuple[str, str]]] = {}
    for payload in payloads:
        key = str(payload.get("interview_id") or id(payload))
        by_interview.setdefault(key, set()).update(habits_in(payload))
    counts: dict[tuple[str, str], int] = {}
    for habits in by_interview.values():
        for habit in habits:
            counts[habit] = counts.get(habit, 0) + 1
    repeated = [
        {"kind": kind, "phrase": phrase, "interviews": n}
        for (kind, phrase), n in counts.items()
        if n >= min_interviews and phrase
    ]
    return sorted(repeated, key=lambda h: (-h["interviews"], h["kind"], h["phrase"]))


# ---------------------------------------------------------------------------------------
# Markdown


def format_duration(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    return f"{minutes}:{secs:02d}"


def recording_line(recording: Mapping[str, Any] | None) -> str | None:
    """Which take was analysed, and how long the browser recorded versus the audio length."""
    if not recording:
        return None
    parts = []
    if recording.get("take"):
        parts.append(f"take {recording['take']}")
    if recording.get("started_at"):
        parts.append(f"started {str(recording['started_at']).replace('T', ' ')[:19]}")
    if recording.get("duration_s") is not None:
        parts.append(f"{recording['duration_s']:.0f} s of audio")
    if recording.get("browser_seconds") is not None:
        parts.append(f"recorder ran {recording['browser_seconds']:.0f} s")
    if recording.get("muted_s"):
        parts.append(f"microphone muted {recording['muted_s']:.0f} s")
    if recording.get("bytes"):
        parts.append(f"{recording['bytes'] / 1e6:.1f} MB")
    if recording.get("file_id"):
        parts.append(f"id `{recording['file_id']}`")
    return f"- **Recording used:** {' · '.join(parts)}" if parts else None


def _delivery(take: Mapping[str, Any]) -> list[str]:
    lines = []
    for warning in take.get("warnings", []) or []:
        lines += [f"> ⚠️ {warning}", ""]
    if not spoke(take):
        lines += [NO_SPEECH_NOTE, ""]
    for name, value in take.get("metrics", {}).items():
        label, shown = format_metric(name, value)
        lines.append(f"- **{label}:** {shown}")
    if take.get("pace_windows"):
        lines.append(f"- **Pace by 30 s window:** {pace_line(take['pace_windows'])}")
    if take.get("fillers"):
        lines.append(f"- **Fillers heard:** {filler_line(take['fillers'])}")
    if line := recording_line(take.get("recording")):
        lines.append(line)
    return [*lines, *voice_lines(take.get("voice"), long_words=LONG_SENTENCE_WORDS)]


def _tick(ok: bool) -> str:
    return "✅" if ok else "❌"


def checklist_lines(checklist: Mapping[str, Any], level: str) -> list[str]:
    lines = ["", "**Content checklist**", ""]
    first = checklist["first_sentence"]
    reason = f" (it has {first['because']})" if first["answers"] else ""
    if first.get("after_greeting"):
        reason += " (judged after the greeting)"
    lines.append(f"- {_tick(first['answers'])} **First sentence answers the question**{reason}")
    addressed = checklist.get("must_address") or {}
    if addressed.get("phrases"):
        found = addressed["found"]
        shown = ", ".join(found) if found else "none of " + ", ".join(addressed["phrases"])
        lines.append(f"- {_tick(bool(found))} **Addresses the question:** {shown}")
    structure = checklist.get("structure")
    if structure:
        parts = " · ".join(f"{p['part']} {_tick(p['found'])}" for p in structure["parts"])
        state = "followed" if structure["followed"] else "not followed"
        lines.append(
            f"- {_tick(structure['followed'])} **Structure** ({structure['expected']}): "
            f"{state}: {parts}"
        )
    numbers = checklist["numbers"]
    results = checklist.get("result_numbers", [])
    lines.append(
        f"- **Numbers mentioned:** {', '.join(numbers)}" if numbers else "- **Numbers:** none"
    )
    lines.append(
        f"- {_tick(bool(results))} **Result numbers:** "
        + (", ".join(results) if results else "none (no measurable result)")
    )
    jargon = checklist["jargon"]
    shown = f" ({', '.join(jargon['terms'])})" if jargon["terms"] else ""
    if jargon["limit"] is None:
        note = f" (fine for a {level} panel)"
    elif jargon["too_many"]:
        note = f" ⚠️ more than a {level} panel expects (at most {jargon['limit']})"
    else:
        note = f" (within {jargon['limit']} for a {level} panel)"
    lines.append(f"- **Jargon:** {jargon['count']}{shown}{note}")
    hedges = checklist["hedges"]
    lines.append(f"- **Hedges:** {len(hedges)}" + (f" ({', '.join(hedges)})" if hedges else ""))
    starters = checklist["starters"]
    lines.append(
        "- **Sentence starters:** " + " · ".join(f"“{w}” ×{n}" for w, n in starters.items())
    )
    return lines


def question_lines(q: Mapping[str, Any], level: str) -> list[str]:
    lines = [f"## Q{q['number']}. {q['type'].capitalize()} ({q['persona']})", "", f"> {q['text']}"]
    lines += ["", f"_Time guide: {q['time_limit_s']} s_", ""]
    if not q["answered"]:
        return [*lines, "_Not answered._", ""]
    follow = q.get("follow_up")
    if follow:
        lines += [f"**Follow-up asked:** “{follow['text']}” (rule `{follow['rule_id']}`: "
                  f"{follow['why']})", ""]  # fmt: skip
    else:
        lines += ["**Follow-up asked:** none", ""]
    lines += ["**Transcript**", "", f"> {q['transcript'] or '(no speech detected)'}", ""]
    lines += ["**Delivery**", "", *_delivery(q)]
    if q.get("checklist"):  # none for an answer with no speech
        lines += checklist_lines(q["checklist"], level)
    if follow and follow.get("answered"):
        lines += ["", f"### Q{q['number']} follow-up answer", ""]
        lines += [f"> {follow['transcript'] or '(no speech detected)'}", "", *_delivery(follow)]
    return [*lines, ""]


def summary_lines(payload: Mapping[str, Any]) -> list[str]:
    summary = payload["summary"]
    note = f"_{summary['answers']} answer(s) with speech, follow-ups included"
    if summary.get("no_speech"):
        note += f"; {summary['no_speech']} with no speech left out"
    note += ". Averages are weighted by speaking time._"
    lines = ["## Summary", "", note, ""]
    lines += [
        "| | Answers | Speaking time | Pace | Fillers/min | Falling endings | Trailing off |",
        "|---|---|---|---|---|---|---|",
    ]
    for group in summary.get("groups", []):
        lines.append(
            f"| {group['group']} | {group['answers']} | {format_duration(group['speaking_s'])} "
            f"| {_shown(group['pace'], ' wpm')} | {_shown(group['fillers_per_minute'])} "
            f"| {_shown(group['falling_endings_pct'], '%')} | {_shown(group['trailing_off'])} |"
        )
    rows = summary["averages"]
    total = sum(g["speaking_s"] for g in summary.get("groups", []))
    lines.append(
        f"| **All** | {summary['answers']} | {format_duration(total)} | "
        + " | ".join(f"{row['shown']} {_tick(row['met'])}" for row in rows)
        + " |"
    )
    lines.append("| Target | | | " + " | ".join(row["target"] for row in rows) + " |")
    lines += ["", "### Weakest answers", ""]
    if not summary["weakest"]:
        lines.append("_No answers recorded._")
    for row in summary["weakest"]:
        why = "; ".join(row["misses"]) if row["misses"] else "no targets missed"
        lines.append(f"- **Q{row['number']}** {shorten(row['text'])}: {why}")
    lines += ["", "### Verbal habits", ""]
    habits = payload["habits"]
    if not habits:
        lines.append("_No filler, hedge or jargon term was used in two or more interviews._")
    else:
        lines += [
            "_Fillers, hedges and jargon used in two or more interviews: work on these._",
            "",
            "| Phrase | Kind | Interviews |",
            "|---|---|---|",
        ]
        lines += [f"| {h['phrase']} | {h['kind']} | {h['interviews']} |" for h in habits]
    return [*lines, ""]


def build_markdown(payload: Mapping[str, Any]) -> str:
    persona = payload["persona"]
    models = ", ".join(payload["speech_models"]) or "n/a"
    model_line = f"Speech model: {models}"
    if payload.get("mode") in MODE_NOTES:
        model_line += f" ({MODE_NOTES[payload['mode']]})"
    interviewer = (
        "Panel: " + "; ".join(payload["panel"])
        if payload["mixed_panel"]
        else f"Interviewer: {persona['name']}, {persona['title']}"
    )
    lines = [
        "# Speech Coach interview report",
        "",
        f"{interviewer}  ",
        f"Level: {payload['level']} ({LEVEL_ROLES.get(payload['level'], '')})  ",
        f"Date: {payload['date'].replace('T', ' ')}  ",
        f"{model_line}  ",
        f"Total speaking time: {format_duration(payload['total_speaking_s'])}",
        "",
        *summary_lines(payload),
    ]
    for q in payload["questions"]:
        lines += question_lines(q, payload["level"])
    lines += [DEFINITIONS, "", VOICE_DEFINITIONS, "", INTERVIEW_DEFINITIONS, ""]
    return "\n".join(lines)


def build_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------------------
# Prompt for detailed feedback in Claude


def claude_prompt(payload: Mapping[str, Any], bank: Bank) -> str:
    persona = bank.persona(payload["persona"]["id"])
    level = payload["level"]
    who = (
        "a mixed panel: " + "; ".join(payload["panel"])
        if payload["mixed_panel"]
        else f"{persona.name}, {persona.title}"
    )
    lines = [
        f"I practised a mock interview for a {LEVEL_ROLES.get(level, level)} role. "
        f"The interviewer was {who}. Interviewer style: {persona.style}",
        "",
        "Below is every question, the follow-up I was asked (if any), and my answers as "
        "transcribed by speech-to-text, so ignore small transcription errors.",
        "",
        "Please:",
        "1. Score each answer 1-5 on: answer-first (did I answer in the first sentence?), "
        "business framing (outcomes, cost, risk rather than tools), concision, and "
        "confidence. Give one line of reasoning per score.",
        f"2. Rewrite my weakest answer as I should have said it to this interviewer, at the "
        f"level of a {LEVEL_ROLES.get(level, level)}. Keep my facts; where a number would "
        "help and I didn't give one, write [number] instead of inventing it.",
        "",
    ]
    for q in payload["questions"]:
        lines.append(f"Q{q['number']} ({q['type']}, asked by {q['persona']}): {q['text']}")
        if q["answered"]:
            lines.append(f"My answer: {q['transcript'] or '(no speech detected)'}")
        else:
            lines.append("My answer: (not answered)")
        follow = q.get("follow_up")
        if follow:
            lines.append(f"Follow-up: {follow['text']}")
            if follow.get("answered"):
                lines.append(f"My follow-up answer: {follow['transcript'] or '(no speech)'}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
