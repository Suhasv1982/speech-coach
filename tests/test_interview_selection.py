import random
from contextlib import closing

import pytest

import storage
from interview import (
    question_task,
    recent_question_ids_from_reports,
    select_questions,
)
from interview_bank import load_bank

BANK = load_bank()


def persona(pid):
    return BANK.persona(pid)


def ids(selection):
    return [q.id for q in selection.questions]


def test_picks_n_distinct_questions_with_one_intro_first():
    selection = select_questions(BANK, persona("principal_architect"), 5, rng=random.Random(1))
    chosen = ids(selection)
    assert len(chosen) == len(set(chosen)) == 5
    assert chosen[0] == "pa1"  # Priya's only intro question
    assert [q.type for q in selection.questions].count("intro") == 1
    assert selection.reused == 0


def test_same_seed_same_draw():
    a = select_questions(BANK, persona("vp_data_ai"), 5, rng=random.Random(3))
    b = select_questions(BANK, persona("vp_data_ai"), 5, rng=random.Random(3))
    assert ids(a) == ids(b)


@pytest.mark.parametrize("seed", range(20))
def test_avoids_questions_from_recent_interviews(seed):
    recent = [["pa2", "pa3", "pa4"], ["pa5", "pa6"], ["pa7"]]
    selection = select_questions(
        BANK, persona("principal_architect"), 3, recent=recent, rng=random.Random(seed)
    )
    used = {qid for interview in recent for qid in interview}
    assert not used & set(ids(selection))
    assert selection.reused == 0


def test_fills_up_with_least_recently_used_when_pool_runs_out():
    # Jordan has 6 questions; 4 were used recently, the newest interview first.
    recent = [["tp2", "tp3"], ["tp4"], ["tp5"]]
    selection = select_questions(
        BANK, persona("talent_partner"), 5, recent=recent, rng=random.Random(0)
    )
    chosen = ids(selection)
    assert len(chosen) == 5 and selection.reused == 3
    assert {"tp1", "tp6"} <= set(chosen)  # the fresh ones
    assert "tp5" in chosen and "tp4" in chosen  # the oldest uses come back first
    assert not {"tp2", "tp3"} <= set(chosen)


def test_eight_from_a_small_pool_takes_everything():
    selection = select_questions(BANK, persona("talent_partner"), 8, rng=random.Random(0))
    assert sorted(ids(selection)) == sorted(q.id for q in persona("talent_partner").questions)


def test_mixed_panel_stays_at_one_level_and_mixes_personas():
    lead = persona("principal_architect")
    selection = select_questions(BANK, lead, 8, mixed=True, rng=random.Random(2))
    personas = {q.persona_id for q in selection.questions}
    assert personas <= {"principal_architect", "director_hiring_manager", "talent_partner"}
    assert len(personas) == 3
    assert [q.type for q in selection.questions].count("intro") == 1
    assert selection.questions[0].type == "intro"


def test_mixed_panel_for_executives():
    selection = select_questions(BANK, persona("cfo"), 5, mixed=True, rng=random.Random(4))
    assert {q.persona_id for q in selection.questions} == {"cfo", "ceo"}


def test_recent_ids_from_sqlite_newest_first():
    with closing(storage.connect()) as conn:
        made = []
        for qids in (["pa1", "pa2"], ["pa3"], [], ["pa4"], ["pa5", "pa6"]):
            interview_id = storage.create_interview(conn, "principal_architect", "architect", 0, {})
            storage.update_interview(conn, interview_id, question_ids=qids)
            made.append(interview_id)
        recent = storage.recent_interview_question_ids(conn, 3)
        assert recent == [["pa5", "pa6"], ["pa4"], ["pa3"]]  # the empty one is skipped
        assert storage.recent_interview_question_ids(conn, 3, exclude=made[-1])[0] == ["pa4"]


def test_recent_ids_from_uploaded_reports():
    def report(date, *qids):
        return {
            "kind": "interview",
            "date": date,
            "questions": [{"question_id": q, "answered": True} for q in qids]
            + [{"question_id": "zz", "answered": False}],
        }

    payloads = [
        report("2026-11-01T10:00:00", "a"),
        report("2026-11-20T10:00:00", "d"),
        report("2026-11-10T10:00:00", "b", "c"),
        report("2026-10-01T10:00:00", "old"),
    ]
    assert recent_question_ids_from_reports(payloads) == [["d"], ["b", "c"], ["a"]]


def test_uploaded_assessment_report_is_rejected():
    with pytest.raises(ValueError):
        recent_question_ids_from_reports([{"session_id": "x", "tasks": []}])


def test_question_task_reuses_the_pipeline_task_shape():
    task = question_task(BANK, BANK.question("pa2"))
    assert task.id == "pa2" and task.type == "spontaneous" and task.time_limit_s == 150
    assert question_task(BANK, BANK.question("pa2"), followup=True).id == "pa2_fu"


def test_each_spoken_part_carries_its_personas_voice():
    from interview import Interview, InterviewSettings
    from interview_ui import utterance

    iv = Interview(
        id="x",
        settings=InterviewSettings(persona_id="cfo", mixed=True),
        level="executive",
        question_ids=["ce1", "cf1"],
        started="2026-11-29T10:00:00",
    )
    first = utterance(BANK, iv, 0, "main")  # CFO opens, then the CEO introduces herself
    assert [(p["text"][:8], p["voice"]) for p in first] == [
        (BANK.persona("cfo").opening[:8], "male"),
        (BANK.persona("ceo").opening[:8], "female"),
        (BANK.question("ce1").text[:8], "female"),
    ]
    second = utterance(BANK, iv, 1, "main")  # David already introduced: just the question
    assert second == [{"text": BANK.question("cf1").text, "rate": 1.05, "voice": "male"}]
