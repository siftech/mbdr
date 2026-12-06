"""Text segmentation for the chunker: scripts, sentences, quotations, splits.

Pure Python, with no model and no third-party dependency, so every rule here
can be tested exhaustively without weights. Offsets are Unicode code points
throughout -- Python string indices, never bytes or UTF-16 code units -- so
``text[span.start:span.end]`` is always the span.

Version 1 limits, all deliberate (see docs/chunk-spec.md):

- Sentence splitting goes by script, not language. Latin-script abbreviations
  are recognized from a short, English-leaning list plus single-letter
  initials. Another language's abbreviations may over-split, which adds a
  boundary candidate; it never costs coverage.
- Thai and Lao have no sentence punctuation and are reported as unsegmented.
  They reach the chunker as one over-long "sentence" and take the last-resort
  splits: clause marks, then whitespace, then characters.
- Quotations never span a blank line. The quotation stack resets at
  paragraph breaks, so a quotation opened and never closed can't swallow the
  rest of the text.
"""

from __future__ import annotations

import bisect
import functools
import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Span:
    """A half-open range of code points: ``text[start:end]``."""

    start: int
    end: int


# --------------------------------------------------------------------------
# Scripts
# --------------------------------------------------------------------------

# (first code point, last code point, ISO 15924 code), sorted and disjoint.
# Coverage is deliberately the scripts that change how sentences split, not
# all of Unicode: an unlisted script counts as no script at all.
_SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0041, 0x005A, "Latn"),
    (0x0061, 0x007A, "Latn"),
    (0x00C0, 0x024F, "Latn"),
    (0x0370, 0x03FF, "Grek"),
    (0x0400, 0x052F, "Cyrl"),
    (0x0530, 0x058F, "Armn"),
    (0x0590, 0x05FF, "Hebr"),
    (0x0600, 0x06FF, "Arab"),
    (0x0750, 0x077F, "Arab"),
    (0x08A0, 0x08FF, "Arab"),
    (0x0900, 0x097F, "Deva"),
    (0x0980, 0x09FF, "Beng"),
    (0x0A00, 0x0A7F, "Guru"),
    (0x0A80, 0x0AFF, "Gujr"),
    (0x0B00, 0x0B7F, "Orya"),
    (0x0B80, 0x0BFF, "Taml"),
    (0x0C00, 0x0C7F, "Telu"),
    (0x0C80, 0x0CFF, "Knda"),
    (0x0D00, 0x0D7F, "Mlym"),
    (0x0D80, 0x0DFF, "Sinh"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x0E80, 0x0EFF, "Laoo"),
    (0x0F00, 0x0FFF, "Tibt"),
    (0x1000, 0x109F, "Mymr"),
    (0x10A0, 0x10FF, "Geor"),
    (0x1100, 0x11FF, "Hang"),
    (0x1200, 0x137F, "Ethi"),
    (0x1780, 0x17FF, "Khmr"),
    (0x1C80, 0x1C8F, "Cyrl"),
    (0x1E00, 0x1EFF, "Latn"),
    (0x1F00, 0x1FFF, "Grek"),
    (0x2C60, 0x2C7F, "Latn"),
    (0x2DE0, 0x2DFF, "Cyrl"),
    (0x2E80, 0x2FDF, "Hani"),
    (0x3040, 0x309F, "Hira"),
    (0x30A0, 0x30FF, "Kana"),
    (0x3130, 0x318F, "Hang"),
    (0x31F0, 0x31FF, "Kana"),
    (0x3400, 0x4DBF, "Hani"),
    (0x4E00, 0x9FFF, "Hani"),
    (0xA640, 0xA69F, "Cyrl"),
    (0xA720, 0xA7FF, "Latn"),
    (0xAC00, 0xD7AF, "Hang"),
    (0xF900, 0xFAFF, "Hani"),
    (0xFB50, 0xFDFF, "Arab"),
    (0xFE70, 0xFEFF, "Arab"),
    (0xFF21, 0xFF3A, "Latn"),
    (0xFF41, 0xFF5A, "Latn"),
    (0xFF66, 0xFF9F, "Kana"),
    (0x20000, 0x2FA1F, "Hani"),  # supplementary-plane Han: the rare characters
    (0x30000, 0x3134F, "Hani"),
)
_RANGE_FIRSTS = [first for first, _, _ in _SCRIPT_RANGES]

_KANA = frozenset({"Hira", "Kana"})

# Scripts with no sentence punctuation, which v1 does not segment.
UNSEGMENTED_SCRIPTS = frozenset({"Thai", "Laoo"})


def script_of(char: str) -> str | None:
    """The ISO 15924 script of one character, or None if unlisted."""
    code = ord(char)
    position = bisect.bisect_right(_RANGE_FIRSTS, code) - 1
    if position < 0:
        return None
    _, last, script = _SCRIPT_RANGES[position]
    return script if code <= last else None


def detect_script(text: str) -> str | None:
    """The text's dominant script by count of letters, as ISO 15924.

    Japanese mixes Han with kana, so kana alongside a Han-dominant text makes
    it ``Jpan``. Ties go to the alphabetically first code, for determinism.
    None for a text with no letters at all.
    """
    counts: dict[str, int] = {}
    for char in text:
        if not unicodedata.category(char).startswith("L"):
            continue
        script = script_of(char)
        if script is not None:
            counts[script] = counts.get(script, 0) + 1
    if not counts:
        return None
    dominant = min(counts, key=lambda script: (-counts[script], script))
    if dominant in _KANA or (dominant == "Hani" and _KANA & counts.keys()):
        return "Jpan"
    return dominant


# --------------------------------------------------------------------------
# Sentences
# --------------------------------------------------------------------------

# End a sentence wherever they appear, no space needed: CJK full stops and
# their full-width kin, plus the dedicated sentence marks of other scripts
# (Devanagari danda, Arabic question mark, Urdu full stop, Armenian,
# Ethiopic, Myanmar, Khmer, Tibetan). Between two digits they're a decimal
# point instead ("３．１４"), and don't.
_STRONG_TERMINATORS = frozenset("。！？；｡．।॥؟۔։።။។།")

# End a sentence only before whitespace or the end of the text, so the full
# stop in "3.14" or "example.com" doesn't. The emphatic marks (‼ ⁇ ⁈ ⁉ ‽)
# belong here, not above: they're used in Latin-script text, where a
# lowercase continuation ("Really⁉ yes") means the sentence goes on.
_SPACED_TERMINATORS = frozenset(".!?…‼⁇⁈⁉‽")

# Closing marks that belong to the sentence they follow: 他说：“你好。”
_TRAILING_CLOSERS = frozenset("\"'”’»›」』）)]】》〉〕｝}＂")

# A run of any of these after a terminator is one sentence end: "!!!",
# "!!?!", "...?", "?...", "。」".
_SENTENCE_TAIL = _STRONG_TERMINATORS | _SPACED_TERMINATORS | _TRAILING_CLOSERS

# A blank line: a paragraph break, which ends a sentence even without
# punctuation (headlines, list items, captions).
_BLANK_LINE = re.compile(r"\n[^\S\n]*\n")

# German month names and their abbreviations, for "am 3. Oktober": German
# writes ordinals as a number and a full stop, and capitalizes its months, so
# a day number before a month would otherwise end a sentence. Other languages
# that write ordinals this way (Danish, Norwegian, Finnish, Czech, Polish,
# Hungarian, ...) lowercase their months, which the lowercase-continuation
# rule already covers. Part of a rule, so it changes with CHUNKER_VERSION,
# unlike the abbreviation list, which is data.
_ORDINAL_MONTHS = frozenset(
    {
        "Januar",
        "Jänner",
        "Februar",
        "Feber",
        "März",
        "April",
        "Mai",
        "Juni",
        "Juli",
        "August",
        "September",
        "Oktober",
        "November",
        "Dezember",
        "Jan",
        "Feb",
        "Mär",
        "Apr",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Sept",
        "Okt",
        "Nov",
        "Dez",
    }
)

_LEADING_LETTERS = re.compile(r"[^\W\d_]+")

# Languages that write ordinals as a number and a full stop ("1. FC Köln",
# "2. Weltkrieg", "Wilhelm II."), keyed by every common code: ISO 639-1, and
# ISO 639-2's terminological and bibliographic forms. Not Swedish, which
# writes "1:a"; not Polish, for now. Applied only when the caller states the
# language -- never guessed. Part of a rule, so a change bumps CHUNKER_VERSION.
_ORDINAL_LANGUAGE_CODES = frozenset(
    {
        "de",
        "deu",
        "ger",  # German
        "da",
        "dan",  # Danish
        "no",
        "nor",
        "nb",
        "nob",
        "nn",
        "nno",  # Norwegian, Bokmål, Nynorsk
        "fi",
        "fin",  # Finnish
        "is",
        "isl",
        "ice",  # Icelandic
        "fo",
        "fao",  # Faroese
        "et",
        "est",  # Estonian
        "lv",
        "lav",  # Latvian
        "cs",
        "ces",
        "cze",  # Czech
        "sk",
        "slk",
        "slo",  # Slovak
        "sl",
        "slv",  # Slovenian
        "hr",
        "hrv",  # Croatian
        "sr",
        "srp",  # Serbian
        "bs",
        "bos",  # Bosnian
        "hu",
        "hun",  # Hungarian
        "tr",
        "tur",  # Turkish
    }
)

# A valid uppercase Roman numeral, 1 to 3999: "II", "XIV", "MCMXCIX".
_ROMAN_NUMERAL = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")


def writes_period_ordinals(language: str | None) -> bool:
    """Whether a caller's language code is one whose ordinals take a period.

    Lenient: two- or three-letter codes, any case, with region and script
    subtags ignored ("de", "DE", "de-AT", "de_CH", "deu", "ger"). None, an
    empty string, or an unknown code means no -- it adds no rules, and isn't
    an error.
    """
    if not language:
        return False
    primary = re.split(r"[-_]", language.strip(), maxsplit=1)[0].lower()
    return primary in _ORDINAL_LANGUAGE_CODES


def split_sentences(
    text: str,
    abbreviations: Collection[str] = frozenset(),
    period_ordinals: bool = False,
) -> list[Span]:
    """Split by script-appropriate sentence punctuation and blank lines.

    ``abbreviations`` are matched case-sensitively against the word before a
    full stop; pass the loaded list (``mbdr.abbreviations.DEFAULT``) --
    the empty default keeps this module free of file I/O, not because no
    abbreviations is a sensible setting.

    ``period_ordinals`` applies the rule for languages that write ordinals
    with a full stop -- see ``writes_period_ordinals`` -- so a number of one
    to three digits, or an uppercase Roman numeral, before a full stop doesn't
    end a sentence. A blank line after it still does, since paragraph breaks
    end sentences regardless of punctuation.

    The spans are trimmed of whitespace and, between them, cover every
    non-whitespace character of the text exactly once. A span made only of
    punctuation or symbols ("! ! !", a "***" divider, a closing 🎉) joins the
    sentence before it, so no "sentence" is ever just punctuation.
    """
    sentence_ends: set[int] = set()
    length = len(text)
    index = 0
    while index < length:
        char = text[index]
        if char not in _STRONG_TERMINATORS and char not in _SPACED_TERMINATORS:
            index += 1
            continue
        if char in _STRONG_TERMINATORS and _between_digit_chars(text, index):
            index += 1  # a full-width decimal point: "３．１４"
            continue
        tail_end = _absorb_tail(text, index + 1)
        strong = any(mark in _STRONG_TERMINATORS for mark in text[index:tail_end])
        if strong or _ends_spaced_sentence(
            text, index, tail_end, abbreviations, period_ordinals
        ):
            sentence_ends.add(tail_end)
        index = tail_end
    sentence_ends.update(match.start() for match in _BLANK_LINE.finditer(text))
    spans = _trimmed_segments(text, 0, length, sorted(sentence_ends))
    return _merge_symbol_only(text, spans)


def whole_text(text: str) -> list[Span]:
    """The whole text as one trimmed span, or no span if it is all whitespace."""
    span = _trim(text, 0, len(text))
    return [] if span is None else [span]


def _absorb_tail(text: str, position: int) -> int:
    """Extend past a run of terminators and closing marks -- "!!?!",
    "...?", "。」" -- including a spaced ellipsis, ". . .", whose spaces
    would otherwise make each dot a sentence end of its own."""
    while position < len(text):
        if text[position] in _SENTENCE_TAIL:
            position += 1
        elif _spaced_ellipsis_dot(text, position):
            position += 2  # the space and the dot after it
        else:
            break
    return position


def _spaced_ellipsis_dot(text: str, position: int) -> bool:
    """A space then a full stop, continuing ". . .": the dot must itself be
    followed by a space, the end, or more of the tail -- so the dot of
    ".NET" in "We ship code. .NET is fine." still starts a sentence."""
    if not (
        position >= 1
        and text[position - 1] == "."
        and position + 1 < len(text)
        and text[position] == " "
        and text[position + 1] == "."
    ):
        return False
    after = position + 2
    return after == len(text) or text[after].isspace() or text[after] in _SENTENCE_TAIL


def _ends_spaced_sentence(
    text: str,
    terminator: int,
    tail_end: int,
    abbreviations: Collection[str],
    period_ordinals: bool,
) -> bool:
    if tail_end >= len(text):
        return True
    if not text[tail_end].isspace():
        return False
    following = _word_after(text, tail_end)
    if following[:1].islower():
        return False  # "e.g. the", "I thought... maybe": the sentence goes on
    if _is_listed(text, terminator, abbreviations):
        return False  # "Dr.", "e.g.", "Yahoo!", "Mamma Mia!"
    if text[terminator] == ".":
        token = _token_before(text, terminator)
        last_part = token.rsplit(".", 1)[-1]
        if len(last_part) == 1 and last_part.isalpha():
            return False  # an initial: "J. Smith", "U.S. officials", "I... I"
        if period_ordinals and _is_period_ordinal(text, terminator, token):
            return False  # "1. FC Köln", "Wilhelm II.": the caller said so
        # The month safety net, which needs no stated language: a German date,
        # "am 3. Oktober", is almost never a sentence end anywhere else.
        month = _leading_letters(following)
        if month in _ORDINAL_MONTHS and _is_day_ordinal(text, terminator):
            return False
    return True


def _is_listed(text: str, terminator: int, abbreviations: Collection[str]) -> bool:
    """Whether the words before ``terminator`` are a listed entry for the mark
    there. Entries are matched case-sensitively, word by word, across any run
    of whitespace in the text ("Mamma\nMia!" matches "Mamma Mia!")."""
    mark = text[terminator]
    if mark not in ".!?":
        return False
    token = _token_before(text, terminator)
    index = _entry_index(frozenset(abbreviations))
    return any(
        _preceded_by(text, terminator - len(token), words)
        for words in index.get((token, mark), ())
    )


@functools.lru_cache(maxsize=64)
def _entry_index(
    entries: frozenset[str],
) -> dict[tuple[str, str], tuple[tuple[str, ...], ...]]:
    """(last word, mark) -> the words each entry needs before its last.

    "Dr" -> ("Dr", "."): (); "Yahoo!" -> ("Yahoo", "!"): ();
    "Mamma Mia!" -> ("Mia", "!"): ("Mamma",). Built once per set of entries:
    a request's set is the same frozenset for every text it holds, and the
    default set is the same for every request without extras.
    """
    index: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    for entry in entries:
        mark = entry[-1] if entry[-1] in "!?" else "."
        body = entry[:-1] if mark != "." else entry
        words = body.split(" ")
        index.setdefault((words[-1], mark), []).append(tuple(words[:-1]))
    return {key: tuple(preceding) for key, preceding in index.items()}


def _preceded_by(text: str, position: int, words: tuple[str, ...]) -> bool:
    """Whether ``words`` come, in order and each after whitespace, just before
    ``position`` -- the start of an entry's last word."""
    for word in reversed(words):
        if position == 0 or not text[position - 1].isspace():
            return False
        while position > 0 and text[position - 1].isspace():
            position -= 1
        if _token_before(text, position) != word:
            return False
        position -= len(word)
    return True


def _word_after(text: str, position: int) -> str:
    """The next run of non-whitespace at or after ``position``."""
    while position < len(text) and text[position].isspace():
        position += 1
    end = position
    while end < len(text) and not text[end].isspace():
        end += 1
    return text[position:end]


def _leading_letters(word: str) -> str:
    match = _LEADING_LETTERS.match(word)
    return match.group() if match else ""


def _token_before(text: str, position: int) -> str:
    """The run of letters and full stops ending just before ``position``."""
    start = position
    while start > 0 and (text[start - 1].isalpha() or text[start - 1] == "."):
        start -= 1
    return text[start:position]


def _standalone_number(text: str, terminator: int) -> str:
    """The ASCII digits just before ``terminator``, if they stand alone --
    not part of a word, a decimal, or a dotted number ("v1.3.", "1.000.") --
    or an empty string."""
    start = terminator
    while start > 0 and text[start - 1].isdigit():
        start -= 1
    digits = text[start:terminator]
    if not digits.isascii():
        return ""
    if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "."):
        return ""
    return digits


def _is_day_ordinal(text: str, terminator: int) -> bool:
    """A day number, 1 to 31: "3." and "31." count; "2024." doesn't."""
    digits = _standalone_number(text, terminator)
    return 1 <= len(digits) <= 2 and 1 <= int(digits) <= 31


def _is_period_ordinal(text: str, terminator: int, token: str) -> bool:
    """An ordinal in a language that writes them with a period: one to three
    digits ("1.", "19.", "100."), so a year ("seit 2019.") still ends a
    sentence; or a valid uppercase Roman numeral ("II.", "XIV.")."""
    if 1 <= len(_standalone_number(text, terminator)) <= 3:
        return True
    # Non-empty: every part of the numeral pattern is optional, so it matches
    # "" -- which is what precedes the full stop in "seit 2019.".
    return bool(token) and "." not in token and bool(_ROMAN_NUMERAL.fullmatch(token))


def _between_digit_chars(text: str, index: int) -> bool:
    return (
        0 < index < len(text) - 1
        and text[index - 1].isdigit()
        and text[index + 1].isdigit()
    )


def _merge_symbol_only(text: str, spans: list[Span]) -> list[Span]:
    """Join each span with no letter or digit in it to the sentence before it
    (or, at the start of a text, after it)."""
    merged: list[Span] = []
    leading_start: int | None = None
    for span in spans:
        if not any(char.isalnum() for char in text[span.start : span.end]):
            if merged:
                merged[-1] = Span(merged[-1].start, span.end)
            elif leading_start is None:
                leading_start = span.start
            continue
        if leading_start is not None:
            span = Span(leading_start, span.end)
            leading_start = None
        merged.append(span)
    if leading_start is not None:  # nothing but symbols in the whole text
        merged.append(Span(leading_start, spans[-1].end))
    return merged


def _trim(text: str, start: int, end: int) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return Span(start, end) if start < end else None


def _trimmed_segments(
    text: str, start: int, end: int, cut_points: list[int]
) -> list[Span]:
    """Cut ``text[start:end]`` at sorted ``cut_points``; trim; drop empties."""
    spans = []
    segment_start = start
    for segment_end in [*cut_points, end]:
        span = _trim(text, segment_start, segment_end)
        if span is not None:
            spans.append(span)
        segment_start = max(segment_start, segment_end)
    return spans


# --------------------------------------------------------------------------
# Last-resort splits, for a sentence longer than max_size
# --------------------------------------------------------------------------

_CLAUSE_MARKS = frozenset(",;:，、：—–")
_WORD = re.compile(r"\S+")

_ZERO_WIDTH_JOINER = "\u200d"


def split_at_clauses(text: str, span: Span) -> list[Span]:
    """Split after each clause mark (keeping it, and any closer, with the
    preceding piece). Digit groups ("1,000", "10:30") are left alone."""
    cut_points = []
    index = span.start
    while index < span.end:
        char = text[index]
        if char in _CLAUSE_MARKS and not _between_digits(text, index, span):
            tail = index + 1
            while tail < span.end and text[tail] in _TRAILING_CLOSERS:
                tail += 1
            cut_points.append(tail)
            index = tail
        else:
            index += 1
    return _trimmed_segments(text, span.start, span.end, cut_points)


def split_at_points(text: str, span: Span, points: list[int]) -> list[Span]:
    """Cut ``span`` at sorted ``points`` inside it; trim; drop empties."""
    return _trimmed_segments(text, span.start, span.end, points)


def split_at_whitespace(text: str, span: Span) -> list[Span]:
    """Each run of non-whitespace inside ``span``."""
    return [
        Span(match.start(), match.end())
        for match in _WORD.finditer(text, span.start, span.end)
    ]


def split_characters(text: str, span: Span) -> list[Span]:
    """Each user-perceived character inside ``span``, skipping whitespace.

    Combining marks, emoji modifiers and joiner sequences, variation
    selectors, and flag pairs stay with their base, so the last-resort split
    never strands half a character.
    """
    clusters = []
    index = span.start
    while index < span.end:
        if text[index].isspace():
            index += 1
            continue
        cluster_end = index + 1
        while cluster_end < span.end and _continues_cluster(text, index, cluster_end):
            cluster_end += 1
        clusters.append(Span(index, cluster_end))
        index = cluster_end
    return clusters


def _between_digits(text: str, index: int, span: Span) -> bool:
    return (
        text[index] in ",:"
        and index > span.start
        and index + 1 < span.end
        and text[index - 1].isdigit()
        and text[index + 1].isdigit()
    )


def _continues_cluster(text: str, cluster_start: int, position: int) -> bool:
    char = text[position]
    previous = text[position - 1]
    code = ord(char)
    if unicodedata.category(char).startswith("M"):
        return True  # combining mark (includes Thai vowel and tone marks)
    if char == _ZERO_WIDTH_JOINER or previous == _ZERO_WIDTH_JOINER:
        return True
    if 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF:
        return True  # variation selectors
    if 0x1F3FB <= code <= 0x1F3FF or 0xE0020 <= code <= 0xE007F:
        return True  # skin-tone modifiers, emoji tag sequences
    if _is_regional_indicator(char) and _is_regional_indicator(previous):
        # Flags are pairs of regional indicators: join the second of each pair.
        run = position - cluster_start
        return run % 2 == 1
    return False


def _is_regional_indicator(char: str) -> bool:
    return 0x1F1E6 <= ord(char) <= 0x1F1FF


# --------------------------------------------------------------------------
# Quotations
# --------------------------------------------------------------------------

# Opening mark -> the marks that may close it. „ is closed by “ in German and
# by ” in Polish, which is why “ must be tried as a closer before an opener.
_PAIRED_QUOTES: dict[str, frozenset[str]] = {
    "“": frozenset("”"),
    "„": frozenset("“”"),
    "«": frozenset("»"),
    "「": frozenset("」"),
    "『": frozenset("』"),
    "《": frozenset("》"),  # a quotation or a title mark: atomic either way
}
_SYMMETRIC_QUOTES = frozenset('"＂')  # the same mark opens and closes

# Single quotes double as apostrophes ("don’t … isn’t" would pair up), so they
# count only on request, and only at word edges even then.
_SINGLE_PAIRED: dict[str, frozenset[str]] = {"‘": frozenset("’")}
_SINGLE_SYMMETRIC = frozenset("'＇")
_SINGLE_MARKS = frozenset("‘’") | _SINGLE_SYMMETRIC

_OPENING_CONTEXT = frozenset("([{<“‘«「『《")


def find_quotations(text: str, include_single: bool = False) -> list[Span]:
    """Every balanced quotation, as a span from its opening mark through its
    closing mark, sorted by start.

    Marks that never balance are ignored, and the search resets at each blank
    line, so a stray opening mark can't swallow the rest of the text.
    """
    openers = dict(_PAIRED_QUOTES)
    symmetric = set(_SYMMETRIC_QUOTES)
    if include_single:
        openers.update(_SINGLE_PAIRED)
        symmetric |= _SINGLE_SYMMETRIC
    paragraph_breaks = [match.start() for match in _BLANK_LINE.finditer(text)]
    next_break = 0
    stack: list[tuple[str, int]] = []  # (opening mark, its index)
    quotations = []

    for index, char in enumerate(text):
        while next_break < len(paragraph_breaks):
            if index < paragraph_breaks[next_break]:
                break
            stack.clear()  # a blank line: nothing quoted carries across it
            next_break += 1

        # Single marks only reach the tables above when include_single is
        # set; when they do, they must also sit at a word edge to count.
        is_single = char in _SINGLE_MARKS

        # Try closing first: “ closes „ before it can open anything.
        if not is_single or _can_close(text, index):
            depth = _matching_opener(stack, char, openers, symmetric)
            if depth is not None:
                opener_index = stack[depth][1]
                del stack[depth:]
                quotations.append(Span(opener_index, index + 1))
                continue

        if char in openers or char in symmetric:
            if not is_single or _can_open(text, index):
                stack.append((char, index))

    quotations.sort()
    return quotations


# Punctuation that belongs with a quotation when the text is cut at its edges:
# an opening bracket directly before it, and closing marks, terminators, and
# clause marks directly after it -- so a cut leaves "“Stop.”, he said" as
# "“Stop.”," and "he said", never a chunk starting with a comma.
_ATTACHED_BEFORE = frozenset("([{（【〔")
_ATTACHED_AFTER = _SENTENCE_TAIL | _CLAUSE_MARKS


def quotation_edges(text: str, quotation: Span) -> Span:
    """The quotation with the punctuation attached to it, for cutting the
    text at its edges. Only directly attached marks: whitespace ends it."""
    start = quotation.start
    while start > 0 and text[start - 1] in _ATTACHED_BEFORE:
        start -= 1
    end = quotation.end
    while end < len(text) and text[end] in _ATTACHED_AFTER:
        end += 1
    return Span(start, end)


def _matching_opener(
    stack: list[tuple[str, int]],
    char: str,
    openers: dict[str, frozenset[str]],
    symmetric: set[str],
) -> int | None:
    """Stack depth of the innermost opener ``char`` closes, or None.

    Openers above it on the stack are unbalanced and get discarded.
    """
    for depth in range(len(stack) - 1, -1, -1):
        opening_mark = stack[depth][0]
        if opening_mark in symmetric:
            if opening_mark == char:
                return depth
        elif char in openers.get(opening_mark, ()):
            return depth
    return None


def _can_open(text: str, index: int) -> bool:
    before_ok = index == 0 or (
        text[index - 1].isspace() or text[index - 1] in _OPENING_CONTEXT
    )
    after_ok = index + 1 < len(text) and not text[index + 1].isspace()
    return before_ok and after_ok


def _can_close(text: str, index: int) -> bool:
    before_ok = index > 0 and not text[index - 1].isspace()
    after_ok = index + 1 == len(text) or not text[index + 1].isalnum()
    return before_ok and after_ok
