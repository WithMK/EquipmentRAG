"""Shared document ownership rules for diagnostics and folder writes."""

from collections import defaultdict
import hashlib
import json
import re

from app.models.document_models import NormalizedDocument
from app.parsers.document_parser import build_normalized_document


def legacy_key(equipment: str, document_id: str, index: int) -> str:
    identity = f"{equipment.casefold()}\0{document_id.casefold()}\0{index}"
    return "document-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def publication_key(doc: NormalizedDocument, index: int) -> str:
    """Folder edition keys cannot collide with managed or legacy records."""
    fields = [
        "folder", doc.equipment.casefold(), doc.project.casefold(),
        doc.document_id.casefold(), doc.revision.casefold(),
        doc.source_path.casefold(), doc.file_hash, index,
    ]
    return "edition-" + hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def conflicts(sources, equipment: str, *, versioned=False, previous=None) -> list[dict]:
    owners = defaultdict(set)
    families = defaultdict(list)
    issues = []
    if previous:
        for path, state in previous.files.items():
            for key in state.chunk_ids:
                owners[key].add(path)
    for source in sources:
        doc = build_normalized_document(source, [])
        machine = doc.equipment or equipment
        if not versioned and re.fullmatch(r"upload-[a-f0-9]{64}", doc.document_id.casefold()):
            issues.append({"reason": "managed_id", "paths": [source.relative_path]})
        if versioned or source.metadata.get("domain"):
            family = (machine.casefold(), (doc.project or source.root_name).casefold(),
                      doc.document_id.casefold())
            families[family].append(doc)
        else:
            owners[legacy_key(machine, doc.document_id, 0)].add(source.relative_path)
    for paths in owners.values():
        if len(paths) > 1:
            issues.append({"reason": "chunk_key", "paths": sorted(paths)})
    for editions in families.values():
        revisions = {doc.revision.casefold() for doc in editions}
        active = [d for d in editions if d.is_latest and d.document_status == "active"]
        if len(editions) > 1 and (
            len(revisions) != len(editions) or "" in revisions or len(active) != 1
        ):
            issues.append({
                "reason": "ambiguous_revision",
                "paths": sorted(d.source_path for d in editions),
            })
    return issues
