import random

import pytest

import interview_rules as rules
from interview_bank import load_bank
from tests.conftest import FIXTURES

BANK = load_bank()
TRANSCRIPTS = FIXTURES / "transcripts"


def real_transcript(name: str) -> str:
    path = TRANSCRIPTS / name
    if not path.exists():
        pytest.fail(f"Missing fixture {path}: paste the real transcript into it.")
    return path.read_text(encoding="utf-8").strip()


def facts(qid: str, text: str, duration_s: float = 60.0, level: str | None = None):
    question = BANK.question(qid)
    level = level or BANK.persona(question.persona_id).level
    return rules.answer_facts(BANK, question, level, text, duration_s)


def follow(qid, text, duration_s=60.0, level=None, seed=0):
    return rules.choose_follow_up(BANK, facts(qid, text, duration_s, level), random.Random(seed))


# --- Features ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("We cut costs by forty percent.", ["forty percent"]),
        ("It took eighteen months and 3 engineers.", ["eighteen", "3"]),
        ("A two million dollar investment.", ["two million"]),
        ("Revenue doubled and the team grew to a dozen.", ["doubled", "dozen"]),
        ("We delivered it within a quarter.", ["a quarter"]),
        ("Savings of $2M last year.", ["2m", "last year"]),
        ("We moved 40% of the reports.", ["40%"]),
    ],
)
def test_numbers_include_spelled_out_forms(text, expected):
    assert rules.numbers_mentioned(text) == expected


@pytest.mark.parametrize(
    "text",
    ["No one on the team had done this before.", "The one thing I learned was patience."],
)
def test_bare_one_is_not_a_number(text):
    assert rules.numbers_mentioned(text) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("We cut costs by forty percent.", ["forty percent"]),
        ("Processing time fell by about like 30%.", ["30%"]),
        ("A two million dollar investment.", ["two million"]),
        ("Savings of $2M a year.", ["2m", "a year"]),
        ("We moved 400 reports with 20 engineers.", ["400 reports", "20 engineers"]),
        ("We cut the batch by 3 hours.", ["3 hours"]),
        ("Runtime went from 6 hours to 2.", ["6 hours"]),
        ("It pays back in 18 months.", ["18 months"]),
        ("Reports now arrive 2 hours earlier.", ["2 hours"]),
        ("We delivered it within 90 days.", ["90 days"]),
        ("Revenue doubled.", ["doubled"]),
        ("We reloaded hundreds of reports.", ["hundreds of reports"]),
        ("The data loads half an hour earlier.", ["half an hour"]),
    ],
)
def test_result_numbers(text, expected):
    assert rules.result_numbers(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "I'd plan for three to four years down the lane.",
        "Next quarter we start the first phase.",
        "We started the program in 2024.",
        "It took two weeks of slippage to recover.",
        "No one on the team had done it.",
    ],
)
def test_horizons_phases_and_years_are_not_results(text):
    assert rules.result_numbers(text) == []


def test_from_needs_a_to_to_count_as_a_result():
    assert rules.result_numbers("Feedback from 3 months of interviews.") == []
    assert rules.result_numbers("Down from 3 months to a week.") == ["3 months", "a week"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I led the migration.", True),
        ("We then migrated the reports.", True),
        ("I personally designed the framework.", True),
        ("I've built three platforms.", True),
        ("The team led the migration and it went well.", False),
        ("I think the project was hard.", False),
        ("We were asked to help.", False),
    ],
)
def test_first_person_action(text, expected):
    assert rules.has_first_person_action(text, BANK.action_verbs) is expected


def test_action_verbs_are_configurable():
    assert rules.has_first_person_action("I orchestrated it.", ["orchestrated"])
    assert not rules.has_first_person_action("I orchestrated it.", BANK.action_verbs)


def test_jargon_longest_match_counts_once():
    text = "We used Delta Live Tables, Delta Lake and plain delta on Databricks."
    assert rules.jargon_hits(text, BANK.jargon_terms) == [
        "delta live tables",
        "delta lake",
        "delta",
        "databricks",
    ]


def test_jargon_whole_words_only():
    assert rules.jargon_hits("A capital idea for the apiary.", BANK.jargon_terms) == []


def test_hedges_skip_kind_of_after_a_determiner():
    text = "I think maybe we should. It's a kind of platform. It's sort of done, probably."
    assert rules.hedge_hits(text) == ["i think maybe", "sort of", "probably"]


def test_sentence_starters():
    text = "So we started. And then we paused. So, it worked. But not fully."
    assert rules.sentence_starters(text) == {"So": 2, "And": 1}


# --- Follow-up rules, each on its own ---------------------------------------------------


def test_no_number_fires_without_numbers():
    rule = follow("dh3", "I led the team and we recovered the plan by talking to everyone.")
    assert rule.rule_id == "no_number"
    assert rule.text in BANK.follow_ups[0].texts


def test_no_number_quiet_with_a_spelled_result():
    rule = follow("dh3", "I led the team and we cut two weeks of slippage.", seed=1)
    assert rule is None or rule.rule_id != "no_number"


def test_no_number_fires_on_a_duration_without_a_result():
    rule = follow("dh3", "I led the team and we recovered two weeks of slippage.")
    assert rule.rule_id == "no_number"


def test_no_number_only_for_its_types():
    # Opinion questions aren't in no_number's applies_to_types.
    rule = follow("dh9", "Treating it as a tool rather than a platform.", seed=1)
    assert rule is None or rule.rule_id != "no_number"


def test_no_personal_role_for_behavioral():
    text = "The team migrated four hundred reports over six months with zero downtime."
    assert follow("pa5", text).rule_id == "no_personal_role"


def test_no_personal_role_quiet_with_i_plus_verb():
    text = "I led the cutover of four hundred reports over six months."
    rule = follow("pa5", text, seed=1)
    assert rule is None or rule.rule_id != "no_personal_role"


def test_too_long_by_words():
    text = "I led it in 2024. " + "word " * 300
    assert follow("pa2", text).rule_id == "too_long"  # technical: only too_long applies


def test_too_long_by_time():
    assert follow("pa2", "I led it in 2024.", duration_s=226).rule_id == "too_long"  # > 150 * 1.5
    rule = follow("pa2", "I led it in 2024.", duration_s=200, seed=1)
    assert rule is None or rule.rule_id != "too_long"


JARGON = "I'd recommend we move the Spark pipeline to Delta Lake with Unity Catalog: 20% cheaper."


def test_too_technical_for_director_and_executive_only():
    assert follow("vp9", JARGON).rule_id == "too_technical"  # Sarah: director, approach
    rule = follow("pa8", JARGON, seed=1)  # Priya: architect
    assert rule is None or rule.rule_id != "too_technical"


def test_no_recommendation_for_decisions():
    text = "Governance matters a great deal: it saved us 30 percent last year."
    assert follow("pa4", text).rule_id == "no_recommendation"
    rule = follow("pa4", "I'd choose Unity Catalog, it saved us 30 percent.", seed=1)
    assert rule is None or rule.rule_id != "no_recommendation"


def test_hedging():
    text = "I'd say probably the cost, I guess, and kind of the 3 risks."
    assert follow("vp8", text).rule_id == "hedging"


def test_persona_probe_is_random_fallback_by_level():
    text = "I'd recommend we start with finance, where 3 teams wait 2 days for numbers."
    asked = [follow("cf5", text, seed=s) for s in range(40)]
    probes = [r for r in asked if r is not None]
    assert all(r.rule_id == "persona_probe" for r in probes)
    assert 8 < len(probes) < 32  # about half
    executive = next(r for r in BANK.follow_ups if r.id == "persona_probe").by_level["executive"]
    assert {r.text for r in probes} <= set(executive)


def test_rules_are_checked_in_file_order():
    # Matches no_number, no_personal_role and too_long: the first in the file wins.
    text = "The team " + "worked on it " * 110
    assert follow("pa5", text).rule_id == "no_number"


def test_persona_title_is_filled_in():
    bank = load_bank()
    rule = bank.follow_ups[0]
    object.__setattr__(rule, "texts", ("As {persona_title}, I want a number.",))
    chosen = rules.choose_follow_up(bank, facts("dh3", "We talked a lot."), random.Random(0), "CFO")
    assert chosen.text == "As CFO, I want a number."


# --- Content checklist ------------------------------------------------------------------


def checklist(qid, text):
    return rules.content_checklist(BANK, BANK.question(qid), facts(qid, text))


def test_first_sentence_answers_with_recommendation_number_or_key_word():
    assert checklist("pa4", "I'd choose Unity Catalog. Here's why.")["first_sentence"]["because"]
    assert checklist("cf2", "About eighteen months. We measured it.")["first_sentence"]["answers"]
    key = checklist("vp3", "Business value shows up in decisions. More later.")["first_sentence"]
    assert key["answers"] and "business" in key["because"]
    assert not checklist("vp3", "Great question. Let me think.")["first_sentence"]["answers"]


def test_behavioral_structure_in_order():
    good = (
        "The problem was a migration slipping by a month. I led a daily triage and cut the "
        "scope. As a result we went live on time with 400 reports."
    )
    structure = checklist("dh3", good)["structure"]
    assert structure["followed"] and all(p["found"] for p in structure["parts"])
    missing = checklist("dh3", "It was a hard project with lots of people.")["structure"]
    assert not missing["followed"]
    assert [p["found"] for p in missing["parts"]] == [False, False, False]


def test_decision_structure():
    text = (
        "I'd choose to buy. First, it's faster. Second, it's cheaper to run. "
        "So my recommendation is to buy and review in a year."
    )
    assert checklist("vp6", text)["structure"]["followed"]


def test_checklist_reports_jargon_against_level():
    exec_list = checklist("cf4", JARGON)["jargon"]
    assert exec_list["count"] == 4 and exec_list["too_many"] and exec_list["limit"] == 2
    arch = checklist("pa8", JARGON)["jargon"]
    assert arch["limit"] is None and not arch["too_many"]


# --- Real transcripts (raw Whisper output, mis-transcriptions kept) ---------------------


def matching(qid: str, text: str, level: str) -> list[str]:
    """Every rule except the random persona probe that matches, in the level's order."""
    f = facts(qid, text, level=level)
    question = BANK.question(qid)
    return [
        rule.id
        for rule in BANK.rules_for(level)
        if rule.id != "persona_probe"
        and rule.applies(question.type, level)
        and rules.RULES[rule.id](f, random.Random(0))
    ]


def test_real_answer_without_numbers_triggers_no_number():
    text = real_transcript("no_numbers.txt")
    # "three to four years down the lane" is a horizon, not a result.
    assert rules.numbers_mentioned(text) == ["three", "four"]
    assert rules.result_numbers(text) == []
    assert follow("vp2", text).rule_id == "no_number"  # approach, director
    assert follow("dh2", text).rule_id == "no_number"  # behavioral, architect: before personal role
    assert follow("cf3", text).rule_id == "no_number"  # approach, executive


def test_real_300_word_answer_is_too_long():
    text = real_transcript("long_300_words.txt")
    f = facts("dh2", text)
    assert f.word_count > rules.LONG_ANSWER_WORDS
    assert f.first_person_action  # "I built out something like a medallion..."
    assert "eight hours" in f.result_numbers  # "eight hours or six hours later than the SLA"
    assert matching("dh2", text, "architect") == ["too_long"]
    assert follow("dh2", text).rule_id == "too_long"


def test_real_jargon_heavy_answer_as_behavioral():
    text = real_transcript("jargon_heavy.txt")
    assert rules.result_numbers(text) == ["30%"]  # "fell by about like 30%": no_number quiet
    assert {"medallion", "bronze", "silver", "gold"} <= set(
        rules.jargon_hits(text, BANK.jargon_terms)
    )
    # Whisper wrote "So, the design is new data platform" (likely "So I designed..."), so
    # there is no "I + verb": no_personal_role matches at every level.
    assert follow("dh2", text).rule_id == "no_personal_role"  # architect
    assert follow("pa5", text).rule_id == "no_personal_role"  # architect
    # Directors and executives check too_technical first (priority_by_level).
    assert matching("vp7", text, "director") == ["too_technical", "no_personal_role"]
    assert follow("vp7", text).rule_id == "too_technical"  # director
    assert follow("ce6", text).rule_id == "too_technical"  # executive


def test_real_jargon_heavy_answer_as_approach():
    text = real_transcript("jargon_heavy.txt")
    assert follow("vp2", text).rule_id == "too_technical"  # director
    assert follow("cf3", text).rule_id == "too_technical"  # executive
    # too_technical only applies to director and executive panels (applies_to_levels), so
    # an architect gets no rule-based follow-up here, only the random persona probe.
    assert matching("pa8", text, "architect") == []
