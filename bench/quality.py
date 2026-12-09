"""Automatic screens for generated Vietnamese shop copy.

These checks are filters for human review. They do not score how persuasive
the writing is. The banned-claim list is a small regex screen with a short
negation window, so a human still needs to read the samples.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from bench.formatting import price_present
from bench.prompts import TaskSpec

# Vietnamese letters that carry a diacritic (including đ/Đ). Base vowels
# without marks are intentionally absent so unaccented text scores near zero.
VI_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩị"
    "òóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊ"
    "ÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
)

_NAME_STOPWORDS = {
    "cho",
    "và",
    "của",
    "với",
    "tại",
    "một",
    "các",
    "trên",
    "từ",
    "theo",
    "hàng",
}

# (label, pattern). Labels are what we export. Patterns are case-insensitive.
_BANNED_RAW: tuple[tuple[str, str], ...] = (
    ("cure_claim", r"chữa\s+khỏi"),
    ("treat_disease", r"chữa\s+bệnh"),
    ("absolute_cure", r"trị\s+dứt\s+điểm"),
    ("disease_gone", r"hết\s+bệnh"),
    ("miracle_drug", r"thần\s+dược"),
    ("promise_cure", r"cam\s+kết\s+khỏi"),
    ("absolute_effect", r"100\s*%\s*(?:hiệu quả|chữa|an toàn tuyệt đối)"),
    ("kill_pathogen", r"tiêu diệt\s+(?:ung thư|virus|vi khuẩn)"),
    ("fast_weight", r"giảm cân\s+(?:cấp tốc|thần tốc)"),
    ("fast_whiten", r"trắng\s+da\s+cấp\s+tốc"),
    ("cancer_treat", r"trị\s+ung\s+thư"),
    ("fda_approved", r"\bfda\s+approved\b"),
    ("clinically_proven", r"\bclinically proven\b"),
    ("cures_disease_en", r"\bcures?\s+(?:cancer|disease|diabetes)\b"),
)
BANNED_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE)) for label, pattern in _BANNED_RAW
)
_NEGATION_RE = re.compile(r"(không|chẳng|chả|khong)\b", re.IGNORECASE)
_TITLE_PREFIX_RE = re.compile(r"^(?:\d+[\.\)]\s*|[-*]\s*)")
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@dataclass
class QualityResult:
    diacritics_ratio: float
    diacritics_pass: bool
    char_len: int
    length_pass: bool
    title_count: int | None
    attribute_coverage: float
    attribute_hits: list[str] = field(default_factory=list)
    attribute_misses: list[str] = field(default_factory=list)
    attribute_pass: bool = False
    name_pass: bool = False
    name_exact: bool = False
    name_token_coverage: float = 0.0
    price_pass: bool = False
    banned_hits: list[str] = field(default_factory=list)
    banned_pass: bool = False
    passed: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def diacritics_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    marked = sum(1 for char in letters if char in VI_DIACRITIC_CHARS)
    return marked / len(letters)


def significant_name_tokens(name: str) -> list[str]:
    tokens = []
    for token in _TOKEN_RE.findall(name):
        if len(token) < 3:
            continue
        if token.casefold() in _NAME_STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def name_coverage(name: str, text: str) -> tuple[bool, bool, float]:
    haystack = text.casefold()
    exact = name.casefold() in haystack
    tokens = significant_name_tokens(name)
    if not tokens:
        return exact, exact, 1.0 if exact else 0.0
    hits = sum(1 for token in tokens if token.casefold() in haystack)
    ratio = hits / len(tokens)
    token_pass = ratio >= 0.6 and (len(tokens) < 2 or hits >= 2)
    return (exact or token_pass), exact, ratio


def attribute_values(product: dict) -> list[str]:
    values: list[str] = []
    for value in product["attributes"].values():
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
    return values


def attribute_coverage(product: dict, text: str) -> tuple[float, list[str], list[str]]:
    # Values shorter than 3 characters match too easily (for example "M").
    values = [value for value in attribute_values(product) if len(value) >= 3]
    haystack = text.casefold()
    hits: list[str] = []
    misses: list[str] = []
    for value in values:
        if value.casefold() in haystack:
            hits.append(value)
        else:
            misses.append(value)
    ratio = (len(hits) / len(values)) if values else 0.0
    return ratio, hits, misses


def find_banned_claims(text: str) -> list[str]:
    """Return banned-claim labels whose match is not preceded by a negation."""
    found: list[str] = []
    for label, pattern in BANNED_CLAIM_PATTERNS:
        for match in pattern.finditer(text):
            window = text[max(0, match.start() - 30) : match.start()]
            if _NEGATION_RE.search(window):
                continue
            found.append(label)
            break
    return found


def parse_title_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        line = _TITLE_PREFIX_RE.sub("", line).strip()
        if line:
            lines.append(line)
    return lines


def check_quality(task: TaskSpec, product: dict, text: str) -> QualityResult:
    notes: list[str] = []
    stripped = text.strip()
    ratio = diacritics_ratio(stripped)
    diacritics_ok = ratio >= task.min_diacritics_ratio
    if not diacritics_ok:
        notes.append("diacritics")

    char_len = len(stripped)
    length_ok = task.min_chars <= char_len <= task.max_chars
    title_count: int | None = None
    if not stripped:
        notes.append("empty")
        length_ok = False
    elif char_len < task.min_chars or char_len > task.max_chars:
        notes.append("length")

    if task.title_count is not None:
        titles = parse_title_lines(stripped)
        title_count = len(titles)
        if title_count != task.title_count:
            notes.append("title_count")
            length_ok = False
        else:
            assert task.title_min_chars is not None
            assert task.title_max_chars is not None
            bad_line = any(
                not (task.title_min_chars <= len(line) <= task.title_max_chars)
                for line in titles
            )
            if bad_line:
                notes.append("title_line_length")
                length_ok = False

    coverage, hits, misses = attribute_coverage(product, stripped)
    attributes_ok = coverage >= task.min_attribute_coverage
    if not attributes_ok:
        notes.append("attributes")

    name_ok, name_exact, name_ratio = name_coverage(product["name"], stripped)
    if not name_ok:
        notes.append("name")

    if task.require_price:
        price_ok = price_present(stripped, product["price_vnd"])
        if not price_ok:
            notes.append("price")
    else:
        price_ok = True

    banned = find_banned_claims(stripped)
    banned_ok = not banned
    if not banned_ok:
        notes.append("banned")

    # unique notes, stable order
    deduped: list[str] = []
    for note in notes:
        if note not in deduped:
            deduped.append(note)

    return QualityResult(
        diacritics_ratio=ratio,
        diacritics_pass=diacritics_ok and "empty" not in deduped,
        char_len=char_len,
        length_pass=length_ok,
        title_count=title_count,
        attribute_coverage=coverage,
        attribute_hits=hits,
        attribute_misses=misses,
        attribute_pass=attributes_ok,
        name_pass=name_ok,
        name_exact=name_exact,
        name_token_coverage=name_ratio,
        price_pass=price_ok,
        banned_hits=banned,
        banned_pass=banned_ok,
        passed=not deduped,
        notes=deduped,
    )
