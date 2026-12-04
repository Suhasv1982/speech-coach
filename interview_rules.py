"""Follow-up rules and the content checklist for interview answers.

Everything here works on the transcript text (plus duration), so it is cheap to test with
sample transcripts. Each follow-up rule id in interview_bank.yaml has one `when` function in
RULES; the bank loader refuses a rule id with no function.

Heuristics, in plain words:
- A number is digits, a spelled-out number ("forty percent", "two million"), a word such as
  half/double/twice/dozen/hundreds, or a time period ("a quarter", "last year"). A bare
  "one" doesn't count, so "no one" or "the one thing" isn't read as a number.
- A result number (what the no_number rule and the "Result" part of a structure look for) is
  narrower: a percentage, money ("$2M", "two million dollars"), a change word (doubled,
  halved, twice, 10x), a count of a business outcome ("400 reports", "20 engineers", "3000
  active users"; see OUTCOME_UNITS), or a count or time period tied to a change: within ~6
  words of a result word (saved, reduced, cut, faster, earlier, pays back, from ... to,
  improved, fell, rose, within ...). So "two metadata tables" is not a result, but "cut
  from six tables to two" is. A bare horizon or phase ("three to four years", "next
  quarter", "first phase") and a year ("in 2024") don't count.
- Intro answers: a greeting ("Hi, I'm Sam.", "Thanks for having me") is skipped when checking
  whether the first sentence answers the question.
- must_address: an answer addresses the question when it mentions at least one of the
  question's key phrases; a word also matches with a simple ending (s, es, d, ed, ing), and
  a phrase ending in * matches any word starting with it.
- A first-person action is "I" or "we" (also "I've", "we'd"…), optionally one word such as
  "then" or "personally", then a verb from the bank's action_verbs list.
- Jargon terms are matched as whole words, longest first, so "delta lake" counts once.
- Hedges: "I think maybe", "kind of", "sort of" (not after "a"/"what"…), "I just want",
  "probably", "I guess".
- A recommendation: "recommend…", "I'd choose/go with/pick", "I would", "my answer is",
  "my recommendation", "yes", "no".
"""

import random
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from analysis import KIND_DETERMINERS, TENS, UNITS, Token, canonicalise, normalise

if TYPE_CHECKING:
    from interview_bank import Bank, Question

LONG_ANSWER_WORDS = 300
LONG_ANSWER_FACTOR = 1.5  # times the type's time limit
JARGON_THRESHOLD = 3
JARGON_LEVELS = ("director", "executive")
HEDGE_THRESHOLD = 3
PROBE_CHANCE = 0.5

NUMBER_WORDS = {
    "half", "double", "doubled", "twice", "triple", "tripled", "dozen", "dozens",
    "hundreds", "thousands", "millions", "billion", "billions", "tenfold",
}  # fmt: skip
PERIOD_LEAD = {"a", "an", "one", "per", "each", "every", "last", "next", "this", "that"}
PERIODS = {"day", "days", "week", "weeks", "month", "months", "quarter", "quarters"}
PERIODS |= {"year", "years", "sprint", "sprints"}
TIME_UNITS = PERIODS | {"hour", "hours", "minute", "minutes", "second", "seconds", "decade"}
TIME_UNITS |= {"decades", "weekend", "weekends", "night", "nights"}
CHANGE_WORDS = {"doubled", "tripled", "halved", "twice", "tenfold", "quadrupled"}
MONEY_AFTER = {"dollar", "dollars", "usd", "pounds", "euros", "million", "billion", "bucks"}
NUMBER_PARTS = set(UNITS) | set(TENS) | {"hundred", "thousand", "million", "to", "or", "and"}
RESULT_WINDOW = 6  # words between a time period and a result word
RESULT_WORDS = (
    "saved", "save", "saves", "saving", "savings", "reduced", "reduce", "reduces", "reducing",
    "reduction", "cut", "cuts", "cutting", "slashed", "faster", "quicker", "sooner", "earlier",
    "later", "payback", "pays back", "paid back", "pay back", "improved", "improve",
    "improvement", "fell", "rose", "dropped", "increased", "decreased", "grew", "within",
    "shorter", "down from", "up from",
)  # fmt: skip
# Counts of these count as results on their own: they are business outcomes. Time units
# (hours, days...) follow the time-period rule instead: only near a result word, so "saved
# 300 hours" counts and "we spent 3 days" doesn't. Money ("dollars") counts via MONEY_AFTER.
OUTCOME_UNITS = {"report", "reports", "user", "users", "engineer", "engineers"}
UNIT_SKIP = {"a", "an", "of", "more", "extra", "additional", "fewer", "full", "new", "other"}
FIRST_PERSON = {"i", "we", "i've", "we've", "i'd", "we'd", "i'll", "we'll"}
BETWEEN = {"have", "had", "then", "also", "personally", "actually", "just", "first", "finally"}
BETWEEN |= {"quickly", "eventually", "really", "initially", "immediately", "basically"}
HEDGES = ("i think maybe", "kind of", "sort of", "i just want", "probably", "i guess")
RECOMMENDATIONS = (
    "recommend*", "my recommendation", "i'd choose", "i'd go with", "i'd pick", "i would",
    "my answer is", "yes", "no",
)  # fmt: skip
STARTERS = ("so", "and")
STOPWORDS = set(
    """a an the and or but if of to in on at for with by from as is are was were be been being
    do does did have has had i you we they he she it me my your our their this that these those
    what which who whom whose why how when where there here would could should will can may
    might must shall not no yes than then so too very just about into over under again more most
    some any each every all both few other such only own same also tell walk give make take get
    keep put let think know want need like feel see look say said one two us it's that's i'd
    you'd we'd don't isn't aren't instead without within through during before after between
    me""".split()
)
CLOSERS = ("so my recommendation", "that's why", "bottom line", "in short", "overall")

# Marker phrases for the expected structure of each question type, in order.
# "@first" = the first sentence itself, "@action" = a first-person action, "@number" = a
# result number, "@recommend" = a recommendation phrase, "@reasons" = two or more reason markers.
STRUCTURES: dict[str, tuple[str, tuple[tuple[str, tuple[str, ...]], ...]]] = {
    "behavioral": (
        "Problem → What I did → Result",
        (
            ("Problem", ("problem", "challenge", "issue", "situation", "slipping", "failing",
                         "risk", "when i joined", "we had", "had to", "deadline", "broken")),
            ("What I did", ("@action",)),
            ("Result", ("result*", "outcome", "impact", "in the end", "saved", "reduced",
                        "increased", "improved", "cut", "@number")),
        ),
    ),
    "decision": (
        "Answer → 3 reasons → recommendation",
        (
            ("Answer", ("@recommend",)),
            ("Reasons", ("@reasons",)),
            ("Recommendation", ("@recommend", *CLOSERS)),
        ),
    ),
    "opinion": (
        "What → So what → Now what",
        (
            ("What", ("@first",)),
            ("So what", ("which means", "that means", "this means", "so what", "matters",
                         "the impact", "the risk", "important", "because")),
            ("Now what", ("we should", "you should", "i would", "i'd", "next", "start by",
                          "first step", "recommend*", "my advice")),
        ),
    ),
    "approach": (
        "Situation → options → recommendation",
        (
            ("Situation", ("today", "currently", "right now", "the situation", "the problem",
                           "understand", "assess", "start by", "first", "baseline")),
            ("Options", ("option*", "either", "alternatively", "one approach",
                         "another approach", "we could", "you could", "or we", "choice")),
            ("Recommendation", ("@recommend", *CLOSERS)),
        ),
    ),
    "technical": (
        "Headline → design → trade-offs",
        (
            ("Headline", ("@first",)),
            ("Design", ("layer*", "design", "architecture", "ingest*", "bronze", "silver",
                        "gold", "pipeline*", "catalog", "framework", "table*", "zone*",
                        "component*", "model", "contract*")),
            ("Trade-offs", ("trade off*", "tradeoff*", "downside", "cost of", "versus", "vs",
                            "instead of", "on the other hand", "the risk", "the catch",
                            "at the expense", "but")),
        ),
    ),
    "intro": (
        "Who I am → proof → what I bring",
        (
            ("Who I am", ("i'm", "i am", "my name", "i've been", "i have been", "i've spent",
                          "years")),
            ("Proof", ("@number", "@action", "for example", "most recently", "recently")),
            ("What I bring", ("bring", "this role", "for you", "here", "i can help",
                              "excited", "looking for", "why i'm", "what i'd")),
        ),
    ),
}  # fmt: skip
REASON_MARKERS = ("because", "first*", "second*", "third*", "one reason", "another", "also")
REASON_MARKERS += ("the reason", "plus")


def _phrases(markers) -> list[tuple[list[str], bool]]:
    """Marker strings as (words, last word is a prefix)."""
    out = []
    for marker in markers:
        prefix = marker.endswith("*")
        words = normalise(marker.rstrip("*"))
        if words:
            out.append((words, prefix))
    return out


def _match_at(words: list[str], i: int, phrase: list[str], prefix: bool) -> bool:
    n = len(phrase)
    if i + n > len(words):
        return False
    if words[i : i + n - 1] != phrase[:-1]:
        return False
    last = words[i + n - 1]
    return last.startswith(phrase[-1]) if prefix else last == phrase[-1]


def phrase_hits(words: list[str], markers, skip=None) -> list[tuple[int, str]]:
    """Non-overlapping matches, longest phrase first: [(index, matched text)] in order.

    skip(words, i, phrase) can veto a match (e.g. "a kind of" is not a hedge).
    """
    phrases = sorted(_phrases(markers), key=lambda p: -len(p[0]))
    used: set[int] = set()
    hits = []
    for phrase, prefix in phrases:
        n = len(phrase)
        for i in range(len(words)):
            if any(k in used for k in range(i, i + n)):
                continue
            if _match_at(words, i, phrase, prefix) and not (skip and skip(words, i, phrase)):
                used.update(range(i, i + n))
                hits.append((i, " ".join(words[i : i + n])))
    return sorted(hits)


def text_tokens(text: str) -> list[Token]:
    """Normalised words that keep the raw text around them ("30%", "$2M").

    The order matches normalise(text); start holds the word index.
    """
    tokens: list[Token] = []
    for piece in text.split():
        for word in normalise(piece):
            tokens.append(Token(word, start=float(len(tokens)), raw=piece))
    return tokens


def number_positions(tokens: list[Token]) -> list[tuple[int, str]]:
    """[(word index, as spoken)] for every number, number word and time period."""
    words = [t.word for t in tokens]
    found: dict[int, str] = {}
    for token in canonicalise(tokens):
        index = int(token.start or 0)
        if token.display == "one":  # "no one", "the one thing"
            continue
        if token.word.rstrip("%").isdigit():
            found[index] = token.display or token.word
        elif token.word[:1].isdigit():  # "2m", "10x", "40k"
            found[index] = token.word
        elif token.word in NUMBER_WORDS:
            found[index] = token.word
    for i in range(len(words) - 1):
        if words[i] in PERIOD_LEAD and words[i + 1] in PERIODS and i not in found:
            found[i] = f"{words[i]} {words[i + 1]}"
    return sorted(found.items())


def result_word_positions(words: list[str]) -> list[int]:
    """Indexes of result words; "from" counts only when a "to" follows within the window."""
    found = [i for i, _ in phrase_hits(words, RESULT_WORDS)]
    for i, word in enumerate(words):
        if word == "from" and "to" in words[i + 1 : i + 1 + RESULT_WINDOW]:
            found.append(i)
    return sorted(found)


def _unit_after(words: list[str], j: int) -> int | None:
    """Index of the word a number counts, skipping "a", "of"...: "hundreds of reports"."""
    while j < len(words) and words[j] in UNIT_SKIP:
        j += 1
    return j if j < len(words) else None


def _noun_like(word: str) -> bool:
    return word.isalpha() and word not in STOPWORDS and word not in NUMBER_PARTS


def result_positions(text: str) -> list[tuple[int, str]]:
    """[(word index, as spoken)] for numbers that state a result (see the module docstring)."""
    tokens = text_tokens(text)
    words = [t.word for t in tokens]
    results = result_word_positions(words)

    def near_result(i: int) -> bool:
        return any(abs(i - r) <= RESULT_WINDOW for r in results)

    found: dict[int, str] = {}
    canonical = canonicalise(tokens)
    for k, token in enumerate(canonical):
        i = int(token.start or 0)
        after = int(canonical[k + 1].start or 0) if k + 1 < len(canonical) else len(words)
        shown = token.display or token.word
        if token.display == "one":
            continue
        if token.word in CHANGE_WORDS:
            found[i] = shown
            continue
        is_number = token.word.rstrip("%").isdigit()
        if token.word[:1].isdigit() and not is_number:  # "2m", "10x", "40k"
            found[i] = shown
            continue
        if not is_number and token.word not in NUMBER_WORDS:
            continue
        money = any(sign in token.raw for sign in "$€£")
        unit_at = _unit_after(words, after)
        if unit_at is not None:  # "3000 active users", "two metadata tables": the head noun
            for j in range(unit_at, min(unit_at + 3, len(words))):
                if words[j] in OUTCOME_UNITS or words[j] in TIME_UNITS or words[j] in MONEY_AFTER:
                    unit_at = j
                    break
                if j > unit_at and not _noun_like(words[j]):
                    break
                unit_at = j
        unit = None if unit_at is None else words[unit_at]
        spoken = shown if unit_at is None else f"{shown} {' '.join(words[after : unit_at + 1])}"
        if token.word.endswith("%") or money or unit in MONEY_AFTER:
            found[i] = shown
        elif is_number and len(token.word) == 4 and 1900 <= int(token.word) <= 2100:
            continue  # a year: "in 2024" is a date, not a result
        elif unit in TIME_UNITS:
            if near_result(i):
                found[i] = spoken
        elif unit and unit not in STOPWORDS and unit not in NUMBER_PARTS and unit.isalpha():
            if unit in OUTCOME_UNITS or near_result(i):  # "400 reports", "cut to two tables"
                found[i] = spoken
    for i in range(len(words) - 1):  # "within a quarter", "a year earlier"
        if words[i] in PERIOD_LEAD and words[i + 1] in PERIODS and near_result(i):
            found.setdefault(i, f"{words[i]} {words[i + 1]}")
    return sorted(found.items())


def result_numbers(text: str) -> list[str]:
    return [shown for _, shown in result_positions(text)]


def numbers_mentioned(text: str) -> list[str]:
    return [shown for _, shown in number_positions(text_tokens(text))]


def action_positions(words: list[str], verbs) -> list[int]:
    verbs = set(verbs)
    found = []
    for i, word in enumerate(words):
        if word not in FIRST_PERSON:
            continue
        nxt = words[i + 1 : i + 3]
        if nxt and nxt[0] in verbs or len(nxt) == 2 and nxt[0] in BETWEEN and nxt[1] in verbs:
            found.append(i)
    return found


def has_first_person_action(text: str, verbs) -> bool:
    return bool(action_positions(normalise(text), verbs))


def jargon_hits(text: str, terms) -> list[str]:
    return [hit for _, hit in phrase_hits(normalise(text), terms)]


def _determiner_before(words: list[str], i: int, phrase: list[str]) -> bool:
    return phrase in (["kind", "of"], ["sort", "of"]) and i > 0 and words[i - 1] in KIND_DETERMINERS


def hedge_hits(text: str) -> list[str]:
    return [hit for _, hit in phrase_hits(normalise(text), HEDGES, skip=_determiner_before)]


def has_recommendation(text: str) -> bool:
    return bool(phrase_hits(normalise(text), RECOMMENDATIONS))


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s.strip()]


def sentence_starters(text: str) -> dict[str, int]:
    counts = dict.fromkeys(STARTERS, 0)
    for sentence in sentences(text):
        words = normalise(sentence)
        if words and words[0] in counts:
            counts[words[0]] += 1
    return {word.capitalize(): n for word, n in counts.items()}


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 4 and word.endswith("s") else word


def key_terms(question: "Question") -> list[str]:
    """The question's key words: its key_terms, or its content words (no stopwords)."""
    if question.key_terms:
        return [t.lower() for t in question.key_terms]
    seen = []
    for word in normalise(question.text):
        if len(word) >= 4 and word not in STOPWORDS and not word.isdigit() and word not in seen:
            seen.append(word)
    return seen


# ---------------------------------------------------------------------------------------
# Facts about one answer, shared by the rules and the checklist


@dataclass
class AnswerFacts:
    text: str
    question_type: str
    level: str
    duration_s: float
    time_limit_s: int
    word_count: int
    numbers: list[str] = field(default_factory=list)
    result_numbers: list[str] = field(default_factory=list)
    first_person_action: bool = False
    jargon: list[str] = field(default_factory=list)
    hedges: list[str] = field(default_factory=list)
    recommendation: bool = False
    must_address: tuple[str, ...] = ()
    addressed: list[str] = field(default_factory=list)  # must_address phrases found


WORD_ENDINGS = ("", "s", "es", "d", "ed", "ing")


def addressed_phrases(text: str, phrases) -> list[str]:
    """The must_address phrases the answer mentions (simple word endings allowed)."""
    words = normalise(text)
    found = []
    for phrase in phrases:
        prefix = phrase.endswith("*")
        target = normalise(phrase.rstrip("*"))
        if not target:
            continue
        n = len(target)
        for i in range(len(words) - n + 1):
            head, last = words[i : i + n - 1], words[i + n - 1]
            if head != target[:-1]:
                continue
            if (
                last.startswith(target[-1])
                if prefix
                else last in {target[-1] + e for e in WORD_ENDINGS}
            ):
                found.append(phrase)
                break
    return found


def answer_facts(
    bank: "Bank", question: "Question", level: str, text: str, duration_s: float
) -> AnswerFacts:
    return AnswerFacts(
        text=text,
        question_type=question.type,
        level=level,
        duration_s=duration_s,
        time_limit_s=bank.time_limit(question.type),
        word_count=len(normalise(text)),
        numbers=numbers_mentioned(text),
        result_numbers=result_numbers(text),
        first_person_action=has_first_person_action(text, bank.action_verbs),
        jargon=jargon_hits(text, bank.jargon_terms),
        hedges=hedge_hits(text),
        recommendation=has_recommendation(text),
        must_address=question.must_address,
        addressed=addressed_phrases(text, question.must_address),
    )


# ---------------------------------------------------------------------------------------
# Follow-up rules: one `when` function per rule id in interview_bank.yaml


def missed_the_question(facts: AnswerFacts, rng: random.Random) -> bool:
    """The question lists key phrases (must_address) and the answer mentions none of them."""
    return bool(facts.must_address) and bool(facts.text.strip()) and not facts.addressed


def no_number(facts: AnswerFacts, rng: random.Random) -> bool:
    return not facts.result_numbers


def no_personal_role(facts: AnswerFacts, rng: random.Random) -> bool:
    return not facts.first_person_action


def too_long(facts: AnswerFacts, rng: random.Random) -> bool:
    over_time = facts.duration_s > LONG_ANSWER_FACTOR * facts.time_limit_s
    return over_time or facts.word_count > LONG_ANSWER_WORDS


def too_technical(facts: AnswerFacts, rng: random.Random) -> bool:
    return len(facts.jargon) >= JARGON_THRESHOLD


def no_recommendation(facts: AnswerFacts, rng: random.Random) -> bool:
    return not facts.recommendation


def hedging(facts: AnswerFacts, rng: random.Random) -> bool:
    return len(facts.hedges) >= HEDGE_THRESHOLD


def persona_probe(facts: AnswerFacts, rng: random.Random) -> bool:
    return rng.random() < PROBE_CHANCE


RULES = {
    "missed_the_question": missed_the_question,
    "no_number": no_number,
    "no_personal_role": no_personal_role,
    "too_long": too_long,
    "too_technical": too_technical,
    "no_recommendation": no_recommendation,
    "hedging": hedging,
    "persona_probe": persona_probe,
}


@dataclass(frozen=True)
class FollowUp:
    rule_id: str  # a rule id, or "smart" for a Claude follow-up
    text: str


def choose_follow_up(
    bank: "Bank",
    facts: AnswerFacts,
    rng: random.Random,
    persona_title: str = "",
    restatement: str = "",
) -> FollowUp | None:
    """The first rule that applies to this type/level and matches.

    Rules are checked in file order, or in the level's order from priority_by_level.
    {persona_title} and {restatement} in the wording are filled in.
    """
    for rule in bank.rules_for(facts.level):
        if not rule.applies(facts.question_type, facts.level):
            continue
        wording = rule.wording(facts.level)
        if wording and RULES[rule.id](facts, rng):
            text = rng.choice(wording).replace("{persona_title}", persona_title)
            text = text.replace("{restatement}", restatement)
            return FollowUp(rule.id, text)
    return None


# ---------------------------------------------------------------------------------------
# Content checklist for the report


def _part_positions(words: list[str], markers, verbs, start: int, results: list[int]) -> int | None:
    """First index >= start where any marker of a structure part matches."""
    candidates = []
    plain = [m for m in markers if not m.startswith("@")]
    for i, _ in phrase_hits(words, plain):
        candidates.append(i)
    for marker in markers:
        if marker == "@first":
            candidates.append(0 if words else None)
        elif marker == "@action":
            candidates += action_positions(words, verbs)
        elif marker == "@number":
            candidates += results
        elif marker == "@recommend":
            candidates += [i for i, _ in phrase_hits(words, RECOMMENDATIONS)]
        elif marker == "@reasons":
            hits = [i for i, _ in phrase_hits(words, REASON_MARKERS)]
            if len(hits) >= 2:
                candidates += hits
    after = [i for i in candidates if i is not None and i >= start]
    return min(after) if after else None


def structure_check(question_type: str, text: str, verbs) -> dict[str, Any] | None:
    """Which parts of the type's expected structure were found, and in order or not."""
    if question_type not in STRUCTURES:
        return None
    label, parts = STRUCTURES[question_type]
    words = normalise(text)
    results = [i for i, _ in result_positions(text)]
    found = []
    position = 0
    in_order = True
    for name, markers in parts:
        at = _part_positions(words, markers, verbs, position, results)
        anywhere = at is not None or _part_positions(words, markers, verbs, 0, results) is not None
        if at is None:
            in_order = False
        else:
            position = at + 1
        found.append({"part": name, "found": anywhere})
    followed = in_order and all(part["found"] for part in found)
    return {"expected": label, "parts": found, "followed": followed}


# A greeting, then optionally a name intro ("Hi, I'm Sam Patel"). Names must be capitalised,
# so "I am a data architect" is not taken for a name.
GREETING = re.compile(
    r"^(?:(?:"
    r"(?i:(?:hi|hello|hey)(?: (?:everyone|all|there|team))?"
    r"|good (?:morning|afternoon|evening)(?: (?:everyone|all))?"
    r"|thanks?(?: you)?(?: (?:so much|for having me|for the opportunity|for inviting me))?"
    r"|nice to (?:meet|see) you(?: all)?)"
    r"|(?:[Ii]'m|[Ii] am|[Mm]y name is) [A-Z][\w'-]*(?: [A-Z][\w'-]*){0,2}"
    r")\b[\s,.!;:-]*)+"
)
GREETING_LEFTOVER = 2  # words a greeting sentence may still have (e.g. a surname)


def strip_greeting(sentence: str) -> str:
    """The sentence without a leading greeting; "" when it was only a greeting."""
    match = GREETING.match(sentence.strip())
    if not match or not match.group(0).strip():
        return sentence.strip()
    rest = sentence.strip()[match.end() :].strip()
    return "" if len(normalise(rest)) <= GREETING_LEFTOVER else rest


def first_answer_sentence(question_type: str, text: str) -> tuple[str, bool]:
    """(first sentence that answers, whether a greeting was skipped). Greetings: intro only."""
    parts = sentences(text) if text.strip() else []
    if not parts:
        return "", False
    if question_type != "intro":
        return parts[0], False
    for i, sentence in enumerate(parts):
        rest = strip_greeting(sentence)
        if rest:
            return rest, i > 0 or rest != sentence.strip()
    return parts[0], False  # nothing but greetings: judge the first one


def first_sentence_check(question: "Question", text: str) -> dict[str, Any]:
    first, after_greeting = first_answer_sentence(question.type, text)
    words = {_stem(w) for w in normalise(first)}
    because = None
    if has_recommendation(first):
        because = "a recommendation"
    elif numbers_mentioned(first):
        because = "a number"
    else:
        for term in key_terms(question):
            if all(_stem(w) in words for w in normalise(term)):
                because = f"the key word “{term}”"
                break
    return {
        "text": first,
        "answers": because is not None,
        "because": because,
        "after_greeting": after_greeting,
    }


def content_checklist(bank: "Bank", question: "Question", facts: AnswerFacts) -> dict[str, Any]:
    flag_jargon = facts.level in JARGON_LEVELS and len(facts.jargon) >= JARGON_THRESHOLD
    return {
        "first_sentence": first_sentence_check(question, facts.text),
        "structure": structure_check(question.type, facts.text, bank.action_verbs),
        "numbers": facts.numbers,
        "result_numbers": facts.result_numbers,
        "must_address": {"phrases": list(facts.must_address), "found": facts.addressed},
        "jargon": {
            "terms": facts.jargon,
            "count": len(facts.jargon),
            "limit": JARGON_THRESHOLD - 1 if facts.level in JARGON_LEVELS else None,
            "too_many": flag_jargon,
        },
        "hedges": facts.hedges,
        "starters": sentence_starters(facts.text),
    }
