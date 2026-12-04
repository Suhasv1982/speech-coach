import json

import interview_report as report
from interview import Interview, InterviewSettings
from interview_bank import load_bank
from interview_rules import FollowUp, answer_facts, content_checklist
from pipeline import TakeResult

BANK = load_bank()


def take(qid, transcript, *, wpm=140.0, fillers=1.0, duration=60.0, falling=90.0, trailing=0.0):
    return TakeResult(
        task_id=qid,
        source="mic",
        duration_s=duration,
        transcript=transcript,
        metrics={
            "duration_s": duration,
            "words_per_minute": wpm,
            "filler_count": fillers,
            "fillers_per_minute": round(fillers / (duration / 60), 1),
            "falling_endings_pct": falling,
            "trailing_off_count": trailing,
        },
        model="small.en (int8)",
        details={"fillers": [{"word": "um", "time_s": 1.0}] if fillers else [], "warnings": []},
    )


def make_interview(mixed=False) -> Interview:
    iv = Interview(
        id="20261129-100000-abcd",
        settings=InterviewSettings(persona_id="cfo", count=3, mixed=mixed),
        level="executive",
        question_ids=["cf1", "cf3", "ce5"],
        started="2026-11-29T10:00:00",
    )
    answers = {
        "cf1": ("I'd recommend it because it pays back in eighteen months. I guess.", {}),
        "cf3": (
            "So we would kind of stop the Spark and Databricks and Delta Lake work. I guess.",
            {"wpm": 175.0, "fillers": 6.0, "falling": 50.0, "trailing": 2.0},
        ),
    }
    for qid, (text, kwargs) in answers.items():
        question = BANK.question(qid)
        answer = iv.answer(qid)
        answer.result = take(qid, text, **kwargs)
        facts = answer_facts(BANK, question, "executive", text, 60.0)
        answer.checklist = content_checklist(BANK, question, facts)
    iv.answer("cf3").follow_up = FollowUp("too_technical", "What does that mean for the business?")
    iv.answer("cf3").follow_up_result = take(
        "cf3_fu", "It means lower running cost.", duration=20.0
    )
    return iv


def test_payload_header_and_questions():
    payload = report.build_payload(BANK, make_interview(), mode="local")
    assert payload["kind"] == "interview"
    assert payload["persona"]["name"] == "David Brooks" and payload["level"] == "executive"
    assert payload["speech_models"] == ["small.en (int8)"]
    assert payload["total_speaking_s"] == 140.0  # 60 + 60 + 20 follow-up
    q1, q2, q3 = payload["questions"]
    assert q1["answered"] and not q3["answered"]
    assert q2["follow_up"]["rule_id"] == "too_technical"
    assert q2["follow_up"]["why"].startswith("3 or more technical terms")
    assert q2["follow_up"]["transcript"] == "It means lower running cost."
    assert q2["checklist"]["jargon"]["too_many"]
    json.loads(report.build_json(payload))  # serialisable


def test_summary_averages_against_targets():
    summary = report.build_payload(BANK, make_interview())["summary"]
    rows = {row["metric"]: row for row in summary["averages"]}
    assert summary["answers"] == 3 and summary["no_speech"] == 0
    # Weighted by speaking time: 60 s + 60 s main answers, a 20 s follow-up.
    assert rows["Pace"]["value"] == 155.0 and not rows["Pace"]["met"]
    assert rows["Fillers per minute"]["value"] == round(8 / (140 / 60), 1)
    assert not rows["Fillers per minute"]["met"]
    assert rows["Falling statement endings"]["value"] == round(
        (90 * 60 + 50 * 60 + 90 * 20) / 140, 1
    )
    assert (
        rows["Trailing-off sentences"]["value"] == 2.0 and not rows["Trailing-off sentences"]["met"]
    )


def test_weakest_answers_ranked_by_misses():
    weakest = report.build_payload(BANK, make_interview())["summary"]["weakest"]
    assert [w["question_id"] for w in weakest] == ["cf3", "cf1"]
    misses = weakest[0]["misses"]
    assert "pace 175 wpm" in misses and "triggered follow-up `too_technical`" in misses


def test_habits_need_two_interviews():
    iv = make_interview()
    alone = report.build_payload(BANK, iv)
    assert alone["habits"] == []
    earlier = dict(alone, interview_id="earlier")
    again = report.build_payload(BANK, iv, history=[earlier, alone])  # alone = this one again
    phrases = {(h["kind"], h["phrase"]): h["interviews"] for h in again["habits"]}
    assert phrases[("hedge", "i guess")] == 2
    assert phrases[("filler", "um")] == 2
    assert phrases[("jargon", "databricks")] == 2


def test_markdown_has_header_sections_and_checklist():
    md = report.build_markdown(report.build_payload(BANK, make_interview(), mode="cloud"))
    assert md.startswith("# Speech Coach interview report")
    assert "Interviewer: David Brooks, Chief Financial Officer" in md
    assert "Level: executive (VP Data & AI / Head of Data / CDO)" in md
    assert "Speech model: small.en (int8) (cloud practice mode" in md
    assert "Total speaking time: 2:20" in md
    assert "| Main answers | 2 | 2:00 | 157.5 wpm | 3.5 | 70% | 2 |" in md
    assert "| Follow-ups | 1 | 0:20 | 140 wpm | 3 | 90% | 0 |" in md
    assert "| **All** | 3 | 2:20 | 155 wpm ❌ | 3.4 ❌ | 72.9% ❌ | 2 ❌ |" in md
    assert "| Target | | | 130–150 wpm | under 3 | 80% or more | 0 |" in md
    assert "Averages are weighted by speaking time" in md
    assert "## Q2. Approach (David Brooks, Chief Financial Officer)" in md
    assert (
        "**Follow-up asked:** “What does that mean for the business?” (rule `too_technical`" in md
    )
    assert "⚠️ more than a executive panel expects (at most 2)" in md
    assert "“So” ×1" in md
    assert "### Q2 follow-up answer" in md
    assert "## Q3." in md and "_Not answered._" in md
    assert "Content checks are simple text heuristics" in md


def test_mixed_panel_header():
    md = report.build_markdown(report.build_payload(BANK, make_interview(mixed=True)))
    assert "Panel: David Brooks, Chief Financial Officer; Elena Vasquez" in md


def test_claude_prompt_has_every_question_and_transcript():
    payload = report.build_payload(BANK, make_interview())
    prompt = report.claude_prompt(payload, BANK)
    assert "David Brooks, Chief Financial Officer" in prompt
    assert "Score each answer 1-5 on: answer-first" in prompt
    assert "business framing" in prompt and "concision" in prompt and "confidence" in prompt
    assert "Rewrite my weakest answer" in prompt and "VP Data & AI" in prompt
    for q in payload["questions"]:
        assert q["text"] in prompt
    assert "pays back in eighteen months" in prompt
    assert "Follow-up: What does that mean for the business?" in prompt
    assert "My follow-up answer: It means lower running cost." in prompt
    assert "My answer: (not answered)" in prompt


def long_sentence_voice(words: int) -> dict:
    text = " ".join(["word"] * (words - 1) + ["end."])
    sentence = {
        "start_s": 0.0,
        "end_s": 9.0,
        "text": text,
        "ending": "falling",
        "change_st": -2.0,
        "question": False,
        "mean_db": 70.0,
        "last_word_db": 70.0,
        "trailing_off": False,
    }
    short = {**sentence, "start_s": 10.0, "text": "Short one."}
    return {
        "pitch_floor_hz": 75.0,
        "pitch_ceiling_hz": 300.0,
        "voiced_s": 9.0,
        "endings": {"falling": 2, "flat": 0, "rising": 0, "unclear": 0},
        "endings_pct": {"falling": 100.0, "flat": 0.0, "rising": 0.0},
        "statement_falling_pct": 100.0,
        "pitch_range_st": 6.0,
        "monotone": False,
        "trailing_off": [],
        "sentences": [sentence, short],
    }


def test_long_sentences_are_highlighted_in_the_sentence_table():
    lines = report._delivery({"metrics": {}, "voice": long_sentence_voice(45)})
    text = "\n".join(lines)
    assert "- **Long sentences (over 40 words):** 1 ⚠️ split them up" in text
    row = next(line for line in lines if line.startswith("| 0:00.0 |"))
    assert "⚠️ **45 words:**" in row
    short = next(line for line in lines if line.startswith("| 0:10.0 |"))
    assert "⚠️" not in short and "Short one." in short


def test_forty_words_is_not_long():
    text = "\n".join(report._delivery({"metrics": {}, "voice": long_sentence_voice(40)}))
    assert "- **Long sentences (over 40 words):** 0" in text
    assert "⚠️ **" not in text


def test_assessment_voice_table_is_unchanged():
    from report import voice_lines

    text = "\n".join(voice_lines(long_sentence_voice(45)))
    assert "Long sentences" not in text and "⚠️ **45 words" not in text


def test_checklist_lines_show_addressing_and_greeting():
    bank = load_bank()
    question = bank.question("pa9")
    facts = answer_facts(bank, question, "architect", "We use dashboards everywhere.", 30.0)
    lines = "\n".join(report.checklist_lines(content_checklist(bank, question, facts), "architect"))
    assert "❌ **Addresses the question:** none of blocking, block, fail" in lines

    intro = bank.question("pa1")
    facts = answer_facts(bank, intro, "architect", "Hi, I'm Sam. I design data platforms.", 30.0)
    lines = "\n".join(report.checklist_lines(content_checklist(bank, intro, facts), "architect"))
    assert "(judged after the greeting)" in lines
    assert "Addresses the question" not in lines  # pa1 has no must_address


def test_short_follow_up_counts_for_its_speaking_time_only():
    """A one-line follow-up at 220 wpm barely moves the pace of two long answers."""
    iv = make_interview()
    iv.answer("cf3").follow_up_result = take(
        "cf3_fu", "It means lower running cost.", wpm=220, duration=5
    )
    summary = report.build_payload(BANK, iv)["summary"]
    pace = {row["metric"]: row["value"] for row in summary["averages"]}["Pace"]
    assert pace == round((140 * 60 + 175 * 60 + 220 * 5) / 125, 1)  # 160.0, not 178.3
    main, follow = summary["groups"]
    assert (main["group"], main["answers"], main["pace"]) == ("Main answers", 2, 157.5)
    assert (follow["group"], follow["answers"], follow["pace"]) == ("Follow-ups", 1, 220.0)


def test_answers_with_no_speech_are_left_out_of_averages():
    iv = make_interview()
    iv.answer("ce5").result = take("ce5", "Um.", wpm=6.0, fillers=1.0, duration=90.0, falling=0.0)
    payload = report.build_payload(BANK, iv)
    q3 = payload["questions"][2]
    assert q3["answered"] and q3["no_speech"]
    summary = payload["summary"]
    assert summary["answers"] == 3 and summary["no_speech"] == 1
    baseline = report.build_payload(BANK, make_interview())["summary"]
    assert summary["averages"] == baseline["averages"]  # the 90 s "Um." changed nothing
    assert summary["groups"] == baseline["groups"]
    assert summary["weakest"][0]["misses"] == ["no speech detected"]
    md = report.build_markdown(payload)
    assert "1 with no speech left out" in md
    assert "No speech detected: left out of the averages" in md


def test_no_speech_flag_for_old_reports_comes_from_the_word_count():
    assert report.spoke({"transcript": "I led the platform migration."})
    assert not report.spoke({"transcript": "Hello."})
    assert not report.spoke({"transcript": "Long enough words here now", "no_speech": True})


def test_report_says_which_take_was_used():
    iv = make_interview()
    iv.answer("cf1").result.details["recording"] = {
        "take": 2,
        "started_at": "2026-12-04T10:03:00.000Z",
        "duration_s": 137.0,
        "browser_seconds": 210.0,
        "muted_s": 73.0,
        "bytes": 1_200_000,
        "file_id": "ab12cd34",
    }
    md = report.build_markdown(report.build_payload(BANK, iv))
    assert (
        "- **Recording used:** take 2 · started 2026-12-04 10:03:00 · 137 s of audio · "
        "recorder ran 210 s · microphone muted 73 s · 1.2 MB · id `ab12cd34`" in md
    )
