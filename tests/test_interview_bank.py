import pytest
import yaml

import config
from interview_bank import LEVELS, InterviewBankError, load_bank, parse_bank


def real_data() -> dict:
    return yaml.safe_load(config.INTERVIEW_BANK_FILE.read_text(encoding="utf-8"))


def parse(data: dict):
    return parse_bank(yaml.safe_dump(data, sort_keys=False))


def test_real_bank_loads():
    bank = load_bank()
    assert len(bank.personas) == 6
    assert {p.level for p in bank.personas} <= set(LEVELS)
    assert [r.id for r in bank.follow_ups][:2] == ["missed_the_question", "no_number"]
    assert "delta lake" in bank.jargon_terms
    assert "led" in bank.action_verbs
    question = bank.question("cf1")
    assert question.persona_id == "cfo" and bank.time_limit(question.type) == 90
    probe = next(r for r in bank.follow_ups if r.id == "persona_probe")
    assert probe.wording("executive") and probe.types is None


def test_yaml_syntax_error_names_line():
    with pytest.raises(InterviewBankError, match=r"not valid YAML at line 3, column 1: expected"):
        parse_bank("personas:\n  - id: [unclosed\n")


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(InterviewBankError, match="Could not read"):
        load_bank(tmp_path / "missing.yaml")


def test_missing_field_names_its_place():
    data = real_data()
    del data["personas"][2]["opening"]
    with pytest.raises(InterviewBankError, match=r"personas\[2\]: 'opening' is a required"):
        parse(data)


def test_wrong_type_names_its_place():
    data = real_data()
    data["personas"][0]["voice_rate"] = "fast"
    with pytest.raises(InterviewBankError, match=r"personas\[0\]\.voice_rate: 'fast' is not"):
        parse(data)


def test_unknown_level_is_rejected():
    data = real_data()
    data["personas"][1]["level"] = "intern"
    with pytest.raises(InterviewBankError, match=r"personas\[1\]\.level"):
        parse(data)


def test_unknown_field_is_rejected():
    data = real_data()
    data["personas"][0]["questions"][0]["txt"] = "typo"
    with pytest.raises(InterviewBankError, match=r"questions\[0\]: Additional properties"):
        parse(data)


def test_duplicate_question_id():
    data = real_data()
    data["personas"][1]["questions"][0]["id"] = "pa1"
    with pytest.raises(InterviewBankError, match=r"duplicate question id 'pa1'"):
        parse(data)


def test_question_type_without_time_limit():
    data = real_data()
    data["personas"][0]["questions"][3]["type"] = "quiz"
    with pytest.raises(InterviewBankError, match=r"questions\[3\]\.type: 'quiz' has no entry"):
        parse(data)


def test_rule_without_python_implementation():
    data = real_data()
    data["follow_ups"][0]["id"] = "no_numbers_typo"
    with pytest.raises(InterviewBankError, match=r"no Python rule named 'no_numbers_typo'"):
        parse(data)


def test_rule_needs_text_or_by_level():
    data = real_data()
    del data["follow_ups"][0]["text"]
    with pytest.raises(InterviewBankError, match=r"follow_ups\[0\]: needs either 'text'"):
        parse(data)


def test_by_level_must_cover_every_level():
    data = real_data()
    del data["follow_ups"][-1]["by_level"]["executive"]
    with pytest.raises(InterviewBankError, match=r"no wording for level 'executive'"):
        parse(data)


def test_several_problems_are_listed_together():
    data = real_data()
    data["personas"][0]["voice_rate"] = 9
    data["personas"][1]["level"] = "intern"
    with pytest.raises(InterviewBankError, match=r"2 problem\(s\)"):
        parse(data)


def test_action_verbs_default_when_missing():
    data = real_data()
    del data["action_verbs"]
    assert "designed" in parse(data).action_verbs


def test_every_persona_has_a_voice():
    voices = {p.id: p.voice for p in load_bank().personas}
    assert voices["cfo"] == "male" and voices["vp_data_ai"] == "female"
    assert set(voices.values()) == {"male", "female"}


def test_unknown_voice_is_rejected():
    data = real_data()
    data["personas"][0]["voice"] = "robot"
    with pytest.raises(InterviewBankError, match=r"personas\[0\]\.voice: 'robot' is not one of"):
        parse(data)


def test_voice_is_optional():
    data = real_data()
    del data["personas"][0]["voice"]
    assert parse(data).personas[0].voice is None


def test_priority_by_level_orders_rules_per_level():
    bank = load_bank()
    director = [r.id for r in bank.rules_for("director")]
    assert director.index("too_technical") < director.index("no_personal_role")
    assert [r.id for r in bank.rules_for("executive")] == director
    architect = [r.id for r in bank.rules_for("architect")]
    assert architect == [r.id for r in bank.follow_ups]  # file order
    assert architect.index("no_personal_role") < architect.index("too_technical")


def test_priority_by_level_is_optional():
    data = real_data()
    del data["priority_by_level"]
    bank = parse(data)
    assert bank.rules_for("director") == bank.follow_ups


def test_priority_must_list_every_rule():
    data = real_data()
    data["priority_by_level"]["director"].remove("hedging")
    with pytest.raises(InterviewBankError, match=r"priority_by_level.director: must list every"):
        parse(data)


def test_priority_rejects_unknown_and_duplicate_rules():
    data = real_data()
    data["priority_by_level"]["executive"].append("typo_rule")
    with pytest.raises(InterviewBankError, match=r"unknown rule id\(s\) typo_rule"):
        parse(data)
    data = real_data()
    data["priority_by_level"]["executive"].append("hedging")
    with pytest.raises(InterviewBankError, match=r"priority_by_level\.executive: .* non-unique"):
        parse(data)


def test_priority_rejects_unknown_level():
    data = real_data()
    data["priority_by_level"]["intern"] = ["no_number"]
    with pytest.raises(InterviewBankError, match=r"priority_by_level"):
        parse(data)


def test_must_address_and_restatement_load():
    bank = load_bank()
    pa9 = bank.question("pa9")
    assert pa9.must_address == ("blocking", "block", "fail", "quarantine", "threshold", "severity")
    assert pa9.restatement.startswith("catching real problems")
    assert bank.question("pa6").must_address == ("human", "approve", "review", "steward")
    assert bank.question("pa2").must_address == ()


def test_must_address_needs_a_restatement():
    data = real_data()
    question = data["personas"][0]["questions"][8]
    assert question["id"] == "pa9"
    del question["restatement"]
    with pytest.raises(
        InterviewBankError, match=r"questions\[8\]: must_address needs a restatement"
    ):
        parse(data)


def test_priority_lists_include_missed_the_question():
    data = real_data()
    data["priority_by_level"]["director"].remove("missed_the_question")
    with pytest.raises(InterviewBankError, match=r"missing missed_the_question"):
        parse(data)
