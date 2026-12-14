"""
MS-1118: a revised document uploaded to an analysis rechecks only the
requirements that use it (wired up in services/compliance.py).

The story of a new version:

- The user uploads the revised file (Word or PDF, a signed scan included)
  from an item or from the results page; it lands in Sources like any upload.
- The AI reads its first pages and the analysis's documents
  (recognise_document): the title, document number and revision, and the
  approval block. It is the new version of a document when the AI says so
  and the title or number really match (settle_recognition); the question
  "Replace Rev. 00 with this?" is asked only then. Otherwise the user picks
  which document it replaces, or says it is a different document.
- For a Missing item there is nothing to replace: its upload is checked
  against that requirement straight away.
- Once confirmed, only the requirements that use the replaced document
  (requirements_using), plus the item it was uploaded from, are checked
  again, against the analysis's documents with the new version in place of
  the old. The result is a new run: the other requirements are copied from
  the latest run (merge_recheck), so the trends and the banner
  ("Rechecked automatically after <document> was uploaded") compare with it.
- An approval block that is there but empty means the document is not
  signed off: the upload is kept, but a requirement resting on it is never
  Done, whatever the AI, evidence or a correction says, until a signed
  version replaces it (hold_unsigned, on every later run too). A document
  with no approval block at all is not held back.
- The replaced file stays in Sources, switched off; the version row is its
  history. A correction (MS-1115) or "is revising" mark (MS-1117) that rests
  on the replaced file no longer holds.
"""
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from services.analysis_setup import parse_json_object
from services.compliance_corrections import NOT_SIGNED_OFF as NOT_SIGNED, effective_status
from services.rag.processor import processor
from services.rag.shared import _extract_total_tokens

logger = logging.getLogger(__name__)

# The approval block of the uploaded document.
SIGNED = "signed"  # filled in: names, dates or a signature mark
# NOT_SIGNED ("not_signed"): there, but empty; imported above, as the status in use depends on it
NO_BLOCK = "no_block"  # the document has none, or the AI couldn't tell
SIGN_OFF_STATES = (SIGNED, NOT_SIGNED, NO_BLOCK)

# How much of each document the AI reads to recognise it, in characters.
NEW_DOCUMENT_CHARS = 5_000
CANDIDATE_CHARS = 1_200
MAX_CANDIDATES = 12

# Tokens held while the reading runs (services/analysis_setup.metered).
RECOGNISE_TOKEN_RESERVE = 6_000

Document = Tuple[str, str]  # (collection_id, file_name)


# ---------------------------------------------------------------------------
# Which requirements use a document
# ---------------------------------------------------------------------------

def documents_of(item: Dict[str, Any]) -> Set[Document]:
    """The documents an item rests on: where its findings point, and the
    document a person's correction named (MS-1115)."""
    places = [(f or {}).get("location") or {} for f in item.get("findings") or []]
    places.append(((item.get("correction") or {}).get("document")) or {})
    return {(p["collection_id"], p.get("file_name") or "") for p in places if p.get("collection_id")}


def uses_document(item: Dict[str, Any], document: Document) -> bool:
    return document in documents_of(item)


def requirements_using(items: Iterable[Dict[str, Any]], document: Optional[Document]) -> List[str]:
    """The keys of the checked requirements that use `document`, in run order."""
    if not document:
        return []
    return [
        item["requirement_key"] for item in items
        if item.get("requirement_key") and item.get("status") != "not_checked" and uses_document(item, document)
    ]


def recheck_keys(items: List[Dict[str, Any]], replaces: Optional[Document], from_key: Optional[str]) -> List[str]:
    """What a confirmed upload rechecks: the requirements that use the
    replaced document, and the one it was uploaded from."""
    keys = requirements_using(items, replaces)
    if from_key and from_key not in keys and any(i.get("requirement_key") == from_key for i in items):
        keys.append(from_key)
    return keys


# ---------------------------------------------------------------------------
# Recognising the document
# ---------------------------------------------------------------------------

def recognise_document(
    new_name: str, new_text: str, candidates: List[Dict[str, Any]], language: str
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Read the uploaded document's first pages: its title, number, revision
    and approval block, and which of `candidates` ({"file_name", "text"}) it
    is a newer version of. Returns (the AI's answer, tokens); the answer is
    None when the AI failed."""
    listed = "\n\n".join(
        f"[D{i + 1}] {c['file_name']}\n{(c.get('text') or '')[:CANDIDATE_CHARS]}" for i, c in enumerate(candidates)
    ) or "(none)"
    prompt = f"""A user uploaded a revised company document. Read its first pages.

UPLOADED: {new_name}
{new_text[:NEW_DOCUMENT_CHARS]}

The analysis already uses these documents (first lines of each):
{listed}

Answer:
- "title": the document's title as written in it.
- "number": its document number or code (e.g. "MLT-INF-P05"), or null.
- "revision": its revision number as written (e.g. "01"), or null.
- "approval": the approval / sign-off block (Disetujui oleh, Approved by, Pengesahan...):
  "signed" when it names who approved it or shows a date or signature, "not_signed" when the block is
  there but empty, "no_block" when there is none.
- "approved_by": who approved it, with their role, as written, or null. "approved_on": the date as written, or null.
- "same_as": the id of the listed document this is a newer version of (same title or number), e.g. "D2", or null.
- "previous_revision": that document's revision number as written in it, or null.
Write titles exactly as in the documents ({language} is the user's language; do not translate names).
Reply with ONLY JSON, no markdown:
{{"title": "...", "number": null, "revision": null, "approval": "no_block", "approved_by": null, "approved_on": null,
"same_as": null, "previous_revision": null}}"""
    try:
        llm, _ = processor.get_llm()
        result = llm.invoke(prompt)
        tokens = _extract_total_tokens(result)
        answer = parse_json_object(result.content if hasattr(result, "content") else str(result))
    except Exception as e:
        logger.warning("new version: recognising %s failed: %s", new_name, e)
        return None, 0
    return answer, tokens


def settle_recognition(
    answer: Optional[Dict[str, Any]], new_name: str, candidates: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """What the page shows, by the rules here rather than the model's word:
    the document matches a candidate only when the AI names it and their
    titles or numbers really agree; the revision is newer only when both
    numbers can be read and it is higher. A failed reading still lets the
    upload go on (the user picks the document): nothing about it is claimed."""
    answer = answer if isinstance(answer, dict) else {}
    title = _text(answer.get("title")) or _stem(new_name)
    number = _text(answer.get("number"))
    approval = answer.get("approval") if answer.get("approval") in SIGN_OFF_STATES else NO_BLOCK
    recognition = {
        "title": title,
        "number": number,
        "revision": _text(answer.get("revision")),
        "sign_off": {
            "state": approval,
            "approved_by": _text(answer.get("approved_by")) if approval == SIGNED else None,
            "approved_on": _text(answer.get("approved_on")) if approval == SIGNED else None,
        },
        "match": None,
        "previous_revision": None,
        "newer": None,
        "read": bool(answer),
    }
    index = _candidate_index(answer.get("same_as"), len(candidates))
    if index is None:
        return recognition
    candidate = candidates[index]
    if not _same_document(title, number, new_name, candidate):
        return recognition
    previous = _text(answer.get("previous_revision"))
    recognition["match"] = {"collection_id": candidate["collection_id"], "file_name": candidate["file_name"]}
    recognition["previous_revision"] = previous
    recognition["newer"] = is_newer(recognition["revision"], previous)
    return recognition


def is_newer(revision: Optional[str], previous: Optional[str]) -> Optional[bool]:
    """True when the revision number is higher; None when either can't be read."""
    new, old = _revision_number(revision), _revision_number(previous)
    if new is None or old is None:
        return None
    return new > old


def _same_document(title: str, number: Optional[str], new_name: str, candidate: Dict[str, Any]) -> bool:
    """The candidate shares the document number (in its name or first
    lines), or the title."""
    haystack = _normal(f"{candidate['file_name']} {(candidate.get('text') or '')[:CANDIDATE_CHARS]}")
    if number and _normal(number) and _normal(number) in haystack:
        return True
    for name in (title, _stem(new_name)):
        key = _normal(_strip_revision(name))
        if len(key) >= 6 and key in haystack:
            return True
    return False


def _candidate_index(value: Any, count: int) -> Optional[int]:
    match = re.fullmatch(r"\s*D?(\d+)\s*", str(value or ""), flags=re.IGNORECASE)
    if not match:
        return None
    index = int(match.group(1)) - 1
    return index if 0 <= index < count else None


def _revision_number(value: Optional[str]) -> Optional[int]:
    digits = re.findall(r"\d+", value or "")
    return int(digits[-1]) if digits else None


def _strip_revision(name: str) -> str:
    """A file name without its revision, signed or draft marks and extension."""
    name = _stem(name)
    name = re.sub(r"\b(rev(isi|ision)?\.?\s*\d+|r\d+|v\d+(\.\d+)?|ttd|signed|draft)\b", " ", name, flags=re.IGNORECASE)
    return re.sub(r"[()\[\]]", " ", name)


def _stem(file_name: str) -> str:
    return re.sub(r"\.[A-Za-z0-9]{2,5}$", "", file_name or "")


def _normal(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _text(value: Any, limit: int = 160) -> Optional[str]:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    return value[:limit] if value and value.lower() not in ("null", "none", "-") else None


# ---------------------------------------------------------------------------
# The recheck
# ---------------------------------------------------------------------------

def swap_document(collection_ids: List[str], replaces: Optional[Document], new: Document,
                  replaced_alone: bool) -> List[str]:
    """The documents the recheck reads: the new version in place of the old
    one (when the old file was the only one in its collection), else beside."""
    ids = list(collection_ids)
    if replaces and replaced_alone and replaces[0] in ids:
        ids = [new[0] if cid == replaces[0] else cid for cid in ids]
    if new[0] not in ids:
        ids.append(new[0])
    return list(dict.fromkeys(ids))


def unsigned_documents(versions: Iterable[Dict[str, Any]]) -> Set[Document]:
    """The new versions uploaded to an analysis whose approval block was
    empty, and that no later version replaced."""
    versions = list(versions)
    replaced = {(v.get("replaces_collection_id"), v.get("replaces_file_name")) for v in versions}
    return {
        (v["collection_id"], v["file_name"]) for v in versions
        if ((v.get("recognition") or {}).get("sign_off") or {}).get("state") == NOT_SIGNED
        and (v["collection_id"], v["file_name"]) not in replaced
    }


def hold_unsigned(items: List[Dict[str, Any]], unsigned: Set[Document]) -> None:
    """Mark the requirements that rest on a version nobody signed yet: their
    status in use is never done (compliance_corrections.effective_status),
    whatever the AI, evidence or a correction says, until the signed version
    is uploaded. Worked out again on every run, so the mark goes with it."""
    for item in items:
        item["sign_off"] = NOT_SIGNED if unsigned and documents_of(item) & unsigned else None


def merge_recheck(previous: List[Dict[str, Any]], rechecked: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The new run's items: the rechecked ones in place of their previous
    selves, every other requirement copied as it was (its correction kept;
    its trend and evidence worked out again like any run's)."""
    by_key = {item.get("requirement_key"): item for item in rechecked}
    merged = []
    for item in previous:
        key = item.get("requirement_key")
        if key in by_key:
            merged.append(by_key.pop(key))
            continue
        copy = {k: v for k, v in item.items() if k not in ("item_id", "created_at", "trend", "evidence_outcome", "sign_off")}
        merged.append(copy)
    merged.extend(by_key.values())
    return merged


def what_moved(items: List[Dict[str, Any]], previous: Dict[str, str], keys: List[str]) -> List[Dict[str, Any]]:
    """The rechecked requirements, for the banner: their status now, the one
    before, and the trend; the ones whose status changed first."""
    moved = []
    for item in items:
        key = item.get("requirement_key")
        if key not in keys:
            continue
        status = effective_status(item)
        moved.append({
            "requirement_key": key,
            "code": item.get("code"),
            "label": item.get("label") or "",
            "status": status,
            "previous_status": previous.get(key),
            "trend": item.get("trend"),
            "sign_off": item.get("sign_off"),
        })
    moved.sort(key=lambda m: 0 if m["status"] != m["previous_status"] else 1)
    return moved
