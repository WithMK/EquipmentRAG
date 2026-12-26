"""Offline query rules. Never rewrite the question, indexed text or scope filters."""
import re
from collections.abc import Sequence

Aliases = Sequence[tuple[str, tuple[str, ...]]]
# ASCII boundaries allow Korean particles directly after an alarm or C# name.
_AXIS = re.compile(
    r"(?<![A-Za-z0-9_.-])AX[-_]?([0-9]{1,8})(?![A-Za-z0-9_-]|\.[A-Za-z0-9])", re.ASCII | re.I,
)
_IO = re.compile(
    r"(?<![A-Za-z0-9_.-])(DI|DO|IO)[-_]?([0-9]{1,8})(?![A-Za-z0-9_-]|\.[A-Za-z0-9])", re.ASCII | re.I,
)
ALARM = re.compile(
    r"(?<![A-Za-z0-9_.-])((?!(?:AX|DI|DO|IO)-)[A-Za-z]{1,8}-[0-9]{1,8}|"
    r"(?:E|W|ALM|ERR)_?[0-9]{3,8})(?![A-Za-z0-9_-]|\.[A-Za-z0-9])",
    re.ASCII | re.I,
)
_WORD = re.compile(r"[A-Za-z0-9_]+|[가-힣]+")
_QUALIFIED = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_]*(?:[-.][A-Za-z0-9_]+)+")
_PARTICLE = re.compile(
    r"(?:으로부터|에서부터|에서는|에서도|으로는|으로|에서|까지|부터|에게|보다|이랑|이나|이란|에는|"
    r"은|는|이|가|을|를|의|과|와|에|도|만|로)$"
)
_GENERIC = frozenset("알려줘 설명해 주세요 무엇 문서 관련 코드 어떤 확인 기록 경우 발생 조건 방법 알려주세요".split())


def axes(text: str) -> set[str]:
    """Preserve leading zeros and never infer an axis from a model suffix."""
    return {"AX" + digits for digits in _AXIS.findall(text)}


def io_tags(text: str) -> set[str]:
    return {kind.upper() + digits for kind, digits in _IO.findall(text)}


def normalize_tags(text: str) -> str:
    text = _AXIS.sub(lambda m: "AX" + m[1], text)
    return _IO.sub(lambda m: m[1].upper() + m[2], text)


def alarms(text: str) -> set[str]:
    return {item.upper().replace("-", "").replace("_", "") for item in ALARM.findall(text)}


def signal_ids(text: str) -> set[str]:
    """Comparison keys only. Keep I/O directions and leading zeroes distinct."""
    return alarms(text) | io_tags(text)


def exact_terms(query: str) -> tuple[str, ...]:
    query = normalize_tags(query)
    values = list(ALARM.findall(query))
    for token in _QUALIFIED.findall(query):
        if any(c.isdigit() for c in token):
            values.append(token)
        elif "." in token:
            values.extend(part for part in token.split(".") if re.search(r"[a-z][A-Z]", part))
    for word in _WORD.findall(_QUALIFIED.sub(" ", query)):
        if len(word) < 3 or not word.isascii() or not word[0].isalpha():
            continue
        if (re.search(r"[a-z0-9][A-Z]", word) or "_" in word or
                (word[0].isupper() and any(c.isdigit() for c in word))):
            values.append(word)
    return tuple(dict.fromkeys(values))[:8]


def exact_hit(terms: Sequence[str], text: str) -> bool:
    """Chroma $contains is a candidate generator, not a boundary check."""
    for term in terms:
        if _AXIS.fullmatch(term):
            if axes(term) & axes(text):
                return True
        elif _IO.fullmatch(term) or ALARM.fullmatch(term):
            if signal_ids(term) & signal_ids(text):
                return True
        elif "-" in term and any(c.isdigit() for c in term):
            pattern = r"(?<![A-Za-z0-9_.-])" + re.escape(term) + r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9])"
            if re.search(pattern, text, re.ASCII | re.I):
                return True
        elif re.search(r"(?<![A-Za-z0-9_])" + re.escape(term) + r"(?![A-Za-z0-9_])", text):
            return True
    return False


def words(text: str) -> set[str]:
    result = set()
    for word in _WORD.findall(text.casefold()):
        result.add(word)
        if not word.isascii():
            stem = _PARTICLE.sub("", word)
            if len(stem) >= 2:
                result.add(stem)
    return result


def expand_aliases(query: str, aliases: Aliases) -> str:
    """One-way, one-hop expansion from operator-approved tokens only."""
    if not aliases:
        return query
    original = words(query)
    additions = dict.fromkeys(value for key, values in aliases if key in original for value in values)
    return " ".join([query, *list(additions)[:32]])


def _domain_terms(query: str) -> list[str]:
    # Restore nouns in inflected questions for both FTS and the evidence filter.
    # Never treat a discussion (협의) as proof of a decision (합의).
    terms = re.findall(r"(합의|협의|반영)(?=한|했|된|됐|되었|하였|하는|되나|되었나)", query)
    if "개정" in query and re.search(r"바뀌|바뀐|바뀔|달라졌|달라진", query):
        terms.append("변경")
    return terms


def query_terms(query: str) -> set[str]:
    return {w for w in words(query) if len(w) >= 2 and w not in _GENERIC} | set(_domain_terms(query))


def fts_terms(query: str) -> list[str]:
    """Emit bounded literal terms, never user-supplied MATCH syntax."""
    query = normalize_tags(query)
    tokens = sorted(value.casefold() for value in signal_ids(query))
    if tokens:
        # Avoid a flood of generic "alarm" or "check" hits displacing the ID.
        return list(dict.fromkeys(tokens))[:96]
    tokens.extend(_domain_terms(query))
    for identifier in _QUALIFIED.findall(query):
        tokens.append(identifier.replace("-", "").replace(".", "").casefold())
        if "." in identifier:
            tokens.extend(part.casefold() for part in identifier.split(".") if len(part) >= 3)
    stems = {}
    for token in _WORD.findall(_QUALIFIED.sub(" ", query).casefold()):
        if len(token) < 2 and not token.isascii():
            continue
        tokens.append(token)
        if not token.isascii():
            stem = _PARTICLE.sub("", token)
            if len(stem) >= 2:
                tokens.append(stem)
                if stem not in _GENERIC:
                    stems[stem] = None
    # Older indexes contain inflected words. Probe common particles as whole
    # tokens instead of using an unrestricted prefix (센서 vs 센서함).
    primary = list(dict.fromkeys(tokens))
    for stem in list(stems)[:6]:
        primary.extend(stem + suffix for suffix in ("은", "는", "이", "가", "을", "를", "의", "에", "에서", "으로"))
    return list(dict.fromkeys(primary))[:96]
