"""Folder conventions and bounded search preferences shared by the API and CLI."""
from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path
import re

from app.retrieval.terms import alarms, axes, exact_hit, exact_terms, io_tags, query_terms, words

FOLDERS = {"01_work": "work", "02_equipment": "equipment", "03_reference": "reference"}
DOMAINS = frozenset(FOLDERS.values())
_VERSION = re.compile(r"(?i)(?:^|[ _.-])((?:v|rev|r)\d+(?:\.\d+)*)(?:[_ -]\d{8})?$")
_FIELDS = {"유닛": "unit", "unit": "unit", "제조사": "manufacturer", "manufacturer": "manufacturer",
           "형번": "model_number", "model": "model_number", "model_number": "model_number",
           "발신일": "created_date", "회의일": "created_date", "보고일": "created_date",
           "작성자": "author", "발신자": "author"}
_ALLOWED = frozenset(_FIELDS.values()) | {"domain", "document_id", "revision", "document_status",
                                         "is_latest", "title", "document_type", "encoding"}


def folder_domain(root_name, relative):
    """Use the configured root itself or its first child, never a deeper folder."""
    return FOLDERS.get(root_name.casefold()) or FOLDERS.get(relative.split("/")[0].casefold(), "")


def document_metadata(domain, relative, raw, sidecar):
    # Only explicitly labelled values can be inferred. A label cannot grant
    # approval, change ownership or override a sidecar.
    if not domain:
        return {k: v for k, v in sidecar.items() if k != "domain"}
    data = {**sidecar, "domain": domain}
    path = Path(relative)
    if path.suffix.lower() in (".md", ".txt"):
        labels = {}
        for line in raw[:8192].decode("utf-8-sig", errors="replace").splitlines():
            name, _, value = line.partition(":")
            key = _FIELDS.get(name.strip().casefold())
            value = value.strip()
            if key and 0 < len(value) <= 120 and "\ufffd" not in value:
                if key == "created_date":
                    try:
                        value = date.fromisoformat(value).isoformat()
                    except ValueError:
                        continue
                labels.setdefault(key, set()).add(value)
        for key, values in labels.items():
            if len(values) == 1:
                data.setdefault(key, next(iter(values)))
    version = _VERSION.search(path.stem)
    if version and domain != "work":
        data.setdefault("revision", version[1])
        if version.start() > 0:
            family = path.with_name(path.stem[:version.start()] + path.suffix).as_posix()
            data.setdefault("document_id", "document-" + hashlib.sha256(family.casefold().encode()).hexdigest())
    if domain == "equipment" and data.get("revision"):
        # A higher version or newer mtime never makes a document effective.
        if not data.get("document_status"):
            data["document_status"] = "review"
        data.setdefault("is_latest", data["document_status"] == "active")
    return data


def managed_metadata(values):
    """The launcher may pass scalar document hints, never paths or access bindings."""
    if not isinstance(values, dict) or set(values) - _ALLOWED:
        raise ValueError("Unknown document metadata")
    if not values:
        return {}
    if values.get("domain") not in DOMAINS:
        raise ValueError("Invalid document domain")
    result = {}
    for key, value in values.items():
        if key == "is_latest":
            if type(value) is not bool:
                raise ValueError("is_latest must be boolean")
        else:
            if not isinstance(value, (str, int, float, date)) or isinstance(value, bool):
                raise ValueError("Invalid document metadata")
            value = str(value).strip()
            if not value or len(value) > 512 or not value.isprintable():
                raise ValueError("Invalid document metadata")
        result[key] = value
    return result


# A preference is a tie-breaker for relevant candidates, never a read grant.
_WORK = re.compile(r"메일|회의|보고|협의|합의|업체|요청|결정|누가|왜|사유|이유|경위|배경")
_CODE = re.compile(r"소스|코드|구현|함수|메서드|클래스|커밋|빌드|(?<![a-z])(?:Git|S/?W)(?![a-z])|소프트웨어", re.I)
_PART = re.compile(r"형번|모델명|매뉴얼|카탈로그|데이터시트|부품|제조사|토크|정격|SDK", re.I)
_EQUIPMENT = re.compile(r"설비|사양|시퀀스|순서|동작|이송|인터록|인터락|트러블|조치|기준|개정|변경|I/?O", re.I)
_MOUNTED = re.compile(r"장착|탑재|설치된|사용 중인|적용된|실장")
_FIELD = re.compile(r"실제|배포|현장|적용 중|가동 중|양산")
_MODEL = re.compile(
    r"(?<![\w.\-])([A-Za-z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)+|[A-Z]{2,}\d+[A-Z][A-Z0-9]*)"
    r"(?![\w\-]|\.[A-Za-z0-9])", re.ASCII)
_COMMIT = re.compile(r"(?<![a-z0-9])[0-9a-f]{40}(?![a-z0-9])", re.I)


def requested_models(query):
    return {m.upper() for m in _MODEL.findall(query) if any(c.isdigit() for c in m)
            and not re.fullmatch(r"(?:E|W|ALM|ERR|AX|DI|DO|IO)-\d+", m, re.I)
            and not re.fullmatch(r"(?:v|rev|r)\d+(?:\.\d+)+", m, re.I)}


_PART_ID = re.compile(r"형번|품번|모델|제조사")
_PART_SPEC = re.compile(r"사양|정격|토크|출력|용량|전압|전류|회전수|매뉴얼|카탈로그|데이터시트")


def part_axes(query):
    """Restrict the installation join to explicit, single-purpose equipment questions."""
    if not (_PART_ID.search(query) or _PART_SPEC.search(query)):
        return set()
    if _WORK.search(query) or _CODE.search(query) or io_tags(query):
        return set()
    # Legacy alarm syntax also matches catalog numbers such as TK-123.
    if alarms(query) - {m.replace("-", "") for m in requested_models(query)}:
        return set()
    return axes(query)


def preferences(query):
    if part_axes(query):
        return ("equipment", "reference") if _PART_SPEC.search(query) else ("equipment",)
    if _WORK.search(query) and (_CODE.search(query) or "반영" in query):
        return ("work", "equipment", "code")
    if _WORK.search(query):
        return ("work", "equipment")
    if _CODE.search(query):
        return ("code", "equipment")
    if io_tags(query):
        return ("equipment", "code")
    if _PART.search(query) or requested_models(query):
        if _MOUNTED.search(query):
            return ("equipment", "reference")
        return ("reference", "equipment")
    if _EQUIPMENT.search(query):
        return ("equipment", "work") if "개정" in query else ("equipment",)
    return ()


def source_text(source):
    return " ".join((source.file_name, source.section, source.subsection, source.unit, source.class_name,
                     source.method_name, source.manufacturer, source.model_number, source.code))


def model_match(source, models):
    if source.model_number:
        return source.model_number.upper() in models
    return bool(models & requested_models(Path(source.file_name).stem + " " + source.code))


def attached_models(sources):
    return {s.model_number.upper() for s in sources if s.domain == "equipment" and s.model_number
            and s.document_status == "active" and s.is_latest and s.revision}


def installed_references(sources):
    models = attached_models(sources)
    vendors = {s.manufacturer.casefold() for s in sources if s.domain == "equipment" and s.manufacturer
               and s.model_number.upper() in models and s.is_latest and s.document_status == "active"}
    if len(models) != 1 or len(vendors) > 1:
        return None
    return [s for s in sources if s.domain == "reference" and model_match(s, models)
            and (not vendors or s.manufacturer.casefold() in vendors)]


def axis_installation(query, sources, *, history=False):
    """Resolve a single axis before top-k truncation or model-specific filtering."""
    requested = part_axes(query)
    if len(requested) != 1:
        return ()
    rows = []
    for source in sources:
        if source.domain != "equipment" or source.source_type != "document":
            continue
        found = axes(" ".join((source.unit, source.section, source.subsection, source.code)))
        if not requested & found:
            continue
        if not history and (not source.is_latest or source.document_status != "active"):
            continue
        if found != requested or not source.revision or not source.model_number:
            return ()
        # Never assign a second explicitly labelled part to the metadata's axis.
        labels = re.findall(r"^(?:형번|model(?:_number)?)[ \t]*:[ \t]*(.+)$", source.code, re.I | re.M)
        if any(label.strip().casefold() != source.model_number.casefold() for label in labels):
            return ()
        rows.append(source)
    models = {s.model_number.upper() for s in rows}
    expected = requested_models(query)
    vendors = {s.manufacturer.casefold() for s in rows if s.manufacturer}
    if (len(models) != 1 or len(vendors) > 1 or len({(s.equipment, s.project) for s in rows}) != 1
            or (expected and expected != models)):
        return ()
    return tuple(rows)


def _axis_evidence(query, sources, history):
    rows = axis_installation(query, sources, history=history)
    if not rows or history or not _PART_SPEC.search(query):
        return rows
    # A catalog alone cannot establish what is installed. Preserve one slot
    # for the exact manual even when several chunks describe the installation.
    catalog = [s for s in sources if s.domain == "reference" and s.model_number and s.revision
               and s.document_status == "active" and s.is_latest
               and (s.equipment, s.project) == (rows[0].equipment, rows[0].project)]
    manual = installed_references([*rows, *catalog]) or []
    if len({s.manufacturer.casefold() for s in manual if s.manufacturer}) > 1:
        return rows
    return rows[:1] + tuple(manual) + rows[1:]


def rank_sources(query, sources, *, history=False):
    """Preserve retrieval order inside tiers. Promote at most one hit per requested domain."""
    if part_axes(query):
        return _axis_evidence(query, sources, history)
    order = preferences(query)
    if not order or not any(s.domain in DOMAINS for s in sources):
        return sources
    models = requested_models(query)
    ids, terms = exact_terms(query), query_terms(query)
    rows = []
    for rank, source in enumerate(sources):
        text = source_text(source)
        if models and source.domain in ("equipment", "reference") and not model_match(source, models):
            continue
        exact = bool(ids and exact_hit(ids, text)) or bool(models and model_match(source, models))
        hits = terms & words(text)
        # Do not promote a weak semantic tail solely because its folder matches.
        eligible = exact or bool(hits and rank < 24)
        rows.append((source, exact, eligible, len(hits)))
    if order == ("equipment", "reference"):
        matches = installed_references([s for s, _, relevant, _ in rows if relevant]) or []
        rows = [row for row in rows if row[0].domain != "reference" or row[0] in matches]

    result = []
    for exact in (True, False):
        tier = [r for r in rows if r[1] == exact]
        for domain in order:
            matches = [r for r in tier if r[0].domain == domain and r[2]]
            if matches:
                choice = matches[0]
                if domain == "work":
                    # Use a declared event date only to break equal relevance.
                    choice = max((r for r in matches if r[3] == choice[3]),
                                 key=lambda r: r[0].created_date)
                result.append(choice[0])
                tier.remove(choice)
        result.extend(row[0] for row in tier)
    return tuple(result)


def policy_warnings(query, sources, build="", commit=""):
    warnings = []
    code = any(s.domain == "code" for s in sources)
    if _FIELD.search(query) and _CODE.search(query) and not (build and commit and code):
        warnings.append("DEPLOYMENT_UNCONFIRMED")
    if any(not code or sha.lower() != commit.lower() for sha in _COMMIT.findall(query)):
        warnings.append("COMMIT_UNCONFIRMED")
    if part_axes(query):
        evidence = _axis_evidence(query, sources, False)
        if not evidence:
            warnings.append("INSTALLED_MODEL_UNCONFIRMED")
        elif _PART_SPEC.search(query) and not any(s.domain == "reference" for s in evidence):
            warnings.append("MATCHING_REFERENCE_MISSING")
    elif _MOUNTED.search(query) and _PART.search(query):
        references = installed_references(sources)
        if references is None:
            warnings.append("INSTALLED_MODEL_UNCONFIRMED")
        elif not references:
            warnings.append("MATCHING_REFERENCE_MISSING")
    return warnings
