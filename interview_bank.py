"""Load and validate the interview question bank (interview_bank.yaml).

The file is checked in two steps: a JSON Schema for its shape (fields, types, allowed
values), then cross-checks a schema can't express (unique ids, a time limit for every
question type, a Python implementation for every follow-up rule). Any problem raises
InterviewBankError with the place in the file, e.g. "personas[2].questions[3].type".
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema
import yaml

import config

LEVELS = ("architect", "director", "executive")
VOICES = ("male", "female")

DEFAULT_ACTION_VERBS = (
    "designed design led lead built build decided decide created drove delivered owned "
    "implemented migrated architected launched proposed recommended introduced reduced "
    "cut saved fixed hired mentored managed ran started changed automated presented chose"
).split()

_STRINGS = {"type": "array", "items": {"type": "string", "minLength": 1}}
_TEXTS = {**_STRINGS, "minItems": 1}

SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["time_limits_s", "personas", "follow_ups", "jargon_terms"],
    "additionalProperties": False,
    "properties": {
        "time_limits_s": {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": {"type": "integer", "minimum": 1},
        },
        "personas": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "name", "title", "level", "style", "voice_rate", "opening"]
                + ["questions"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "title": {"type": "string", "minLength": 1},
                    "level": {"enum": list(LEVELS)},
                    "style": {"type": "string"},
                    "voice_rate": {"type": "number", "minimum": 0.5, "maximum": 2.0},
                    "voice": {"enum": list(VOICES)},
                    "opening": {"type": "string", "minLength": 1},
                    "questions": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "required": ["id", "type", "text"],
                            "additionalProperties": False,
                            "properties": {
                                "id": {"type": "string", "minLength": 1},
                                "type": {"type": "string", "minLength": 1},
                                "text": {"type": "string", "minLength": 1},
                                "key_terms": _STRINGS,
                                "must_address": _STRINGS,
                                "restatement": {"type": "string", "minLength": 1},
                            },
                        },
                    },
                },
            },
        },
        "follow_ups": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "when"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "when": {"type": "string"},
                    "applies_to_types": _STRINGS,
                    "applies_to_levels": {"type": "array", "items": {"enum": list(LEVELS)}},
                    "text": _TEXTS,
                    "by_level": {
                        "type": "object",
                        "propertyNames": {"enum": list(LEVELS)},
                        "additionalProperties": _TEXTS,
                    },
                },
                "oneOf": [{"required": ["text"]}, {"required": ["by_level"]}],
            },
        },
        "jargon_terms": _STRINGS,
        "action_verbs": _TEXTS,
        "priority_by_level": {
            "type": "object",
            "propertyNames": {"enum": list(LEVELS)},
            "additionalProperties": {**_TEXTS, "uniqueItems": True},
        },
    },
}


class InterviewBankError(ValueError):
    """The question bank file is missing, not valid YAML, or not a valid bank."""


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    text: str
    persona_id: str
    key_terms: tuple[str, ...] = ()
    # Key phrases an on-topic answer mentions at least one of (missed_the_question rule)
    must_address: tuple[str, ...] = ()
    restatement: str = ""  # short restatement for "How does that address <restatement>?"


@dataclass(frozen=True)
class Persona:
    id: str
    name: str
    title: str
    level: str
    style: str
    voice_rate: float
    opening: str
    questions: tuple[Question, ...]
    voice: str | None = None  # "male" / "female"; None = the browser's default voice


@dataclass(frozen=True)
class FollowUpRule:
    id: str
    when: str
    texts: tuple[str, ...] = ()  # wording for every level
    by_level: dict[str, tuple[str, ...]] = field(default_factory=dict)
    types: tuple[str, ...] | None = None  # None = every type
    levels: tuple[str, ...] | None = None  # None = every level

    def applies(self, question_type: str, level: str) -> bool:
        if self.types is not None and question_type not in self.types:
            return False
        return self.levels is None or level in self.levels

    def wording(self, level: str) -> tuple[str, ...]:
        return self.by_level.get(level, ()) if self.by_level else self.texts


@dataclass(frozen=True)
class Bank:
    time_limits_s: dict[str, int]
    personas: tuple[Persona, ...]
    follow_ups: tuple[FollowUpRule, ...]
    jargon_terms: tuple[str, ...]
    action_verbs: tuple[str, ...]
    # level -> rule ids in the order they are checked; levels not listed use file order
    priority_by_level: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def persona(self, persona_id: str) -> Persona:
        return next(p for p in self.personas if p.id == persona_id)

    def question(self, question_id: str) -> Question:
        return next(q for p in self.personas for q in p.questions if q.id == question_id)

    def time_limit(self, question_type: str) -> int:
        return self.time_limits_s[question_type]

    def rules_for(self, level: str) -> tuple[FollowUpRule, ...]:
        """Follow-up rules in the order they are checked for this persona level."""
        order = self.priority_by_level.get(level)
        if not order:
            return self.follow_ups
        by_id = {rule.id: rule for rule in self.follow_ups}
        return tuple(by_id[rule_id] for rule_id in order)


def _where(path) -> str:
    out = ""
    for part in path:
        out += f"[{part}]" if isinstance(part, int) else f".{part}" if out else str(part)
    return out or "(top level)"


def _schema_errors(data: Any) -> list[str]:
    validator = jsonschema.Draft202012Validator(SCHEMA)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(map(str, e.absolute_path)))
    messages = []
    for error in errors:
        message = error.message
        if error.validator == "oneOf":
            message = "needs either 'text' or 'by_level' (not both)"
        messages.append(f"{_where(error.absolute_path)}: {message}")
    return messages


def _cross_check(data: dict[str, Any]) -> list[str]:
    from interview_rules import RULES  # imported here: interview_rules uses this module's types

    problems = []
    limits = data["time_limits_s"]
    persona_ids: set[str] = set()
    question_ids: set[str] = set()
    levels_used: set[str] = set()
    for i, persona in enumerate(data["personas"]):
        if persona["id"] in persona_ids:
            problems.append(f"personas[{i}].id: duplicate persona id '{persona['id']}'")
        persona_ids.add(persona["id"])
        levels_used.add(persona["level"])
        for j, question in enumerate(persona["questions"]):
            where = f"personas[{i}].questions[{j}]"
            if question["id"] in question_ids:
                problems.append(f"{where}.id: duplicate question id '{question['id']}'")
            question_ids.add(question["id"])
            if question.get("must_address") and not question.get("restatement"):
                problems.append(
                    f"{where}: must_address needs a restatement (used in the follow-up "
                    "'How does that address <restatement>?')"
                )
            if question["type"] not in limits:
                problems.append(
                    f"{where}.type: '{question['type']}' has no entry in time_limits_s "
                    f"(known types: {', '.join(sorted(limits))})"
                )
    rule_ids: set[str] = set()
    for i, rule in enumerate(data["follow_ups"]):
        where = f"follow_ups[{i}]"
        if rule["id"] in rule_ids:
            problems.append(f"{where}.id: duplicate rule id '{rule['id']}'")
        rule_ids.add(rule["id"])
        if rule["id"] not in RULES:
            problems.append(
                f"{where}.id: no Python rule named '{rule['id']}' (implemented: {', '.join(RULES)})"
            )
        for t in rule.get("applies_to_types", []):
            if t not in limits:
                problems.append(f"{where}.applies_to_types: unknown question type '{t}'")
        if "by_level" in rule:
            for level in sorted(levels_used - set(rule["by_level"])):
                levels = rule.get("applies_to_levels")
                if levels is None or level in levels:
                    problems.append(f"{where}.by_level: no wording for level '{level}'")
    for level, order in data.get("priority_by_level", {}).items():
        where = f"priority_by_level.{level}"
        unknown = [r for r in order if r not in rule_ids]
        missing = [r for r in rule_ids if r not in order]
        if unknown:
            problems.append(f"{where}: unknown rule id(s) {', '.join(unknown)}")
        if missing:
            problems.append(f"{where}: must list every rule; missing {', '.join(missing)}")
    return problems


def parse_bank(text: str, source: str = "interview_bank.yaml") -> Bank:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as err:
        mark = getattr(err, "problem_mark", None)
        place = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        problem = getattr(err, "problem", None) or str(err)
        raise InterviewBankError(f"{source} is not valid YAML{place}: {problem}") from err
    problems = _schema_errors(data)
    if not problems:
        problems = _cross_check(data)
    if problems:
        shown = "\n".join(f"- {p}" for p in problems[:10])
        more = f"\n- … and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise InterviewBankError(f"{source} has {len(problems)} problem(s):\n{shown}{more}")
    return _build(data)


def _build(data: dict[str, Any]) -> Bank:
    personas = tuple(
        Persona(
            id=p["id"],
            name=p["name"],
            title=p["title"],
            level=p["level"],
            style=p["style"],
            voice_rate=float(p["voice_rate"]),
            voice=p.get("voice"),
            opening=p["opening"],
            questions=tuple(
                Question(
                    id=q["id"],
                    type=q["type"],
                    text=q["text"],
                    persona_id=p["id"],
                    key_terms=tuple(q.get("key_terms", ())),
                    must_address=tuple(q.get("must_address", ())),
                    restatement=q.get("restatement", ""),
                )
                for q in p["questions"]
            ),
        )
        for p in data["personas"]
    )
    rules = tuple(
        FollowUpRule(
            id=r["id"],
            when=r["when"],
            texts=tuple(r.get("text", ())),
            by_level={k: tuple(v) for k, v in r.get("by_level", {}).items()},
            types=tuple(r["applies_to_types"]) if "applies_to_types" in r else None,
            levels=tuple(r["applies_to_levels"]) if "applies_to_levels" in r else None,
        )
        for r in data["follow_ups"]
    )
    return Bank(
        time_limits_s=dict(data["time_limits_s"]),
        personas=personas,
        follow_ups=rules,
        jargon_terms=tuple(t.lower() for t in data["jargon_terms"]),
        action_verbs=tuple(v.lower() for v in data.get("action_verbs", DEFAULT_ACTION_VERBS)),
        priority_by_level={k: tuple(v) for k, v in data.get("priority_by_level", {}).items()},
    )


def load_bank(path: Path | None = None) -> Bank:
    path = path or config.INTERVIEW_BANK_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as err:
        raise InterviewBankError(f"Could not read {path.name}: {err}") from err
    return parse_bank(text, path.name)
