"""
MS-1116: proof that a procedure was actually carried out, attached to one
requirement of a gap analysis (services/compliance.py).

The story of a piece of evidence:

- Opening "Add evidence" on an item says, in plain words, what is needed to
  prove the requirement is carried out: a short list of needs, written once
  per requirement by the AI (write_needs) and kept, so the needs an
  evidence covers never change under it.
- A file (from Sources, uploaded, or one the AI suggests from the same
  folders) is read and rated by the AI: what it checked (filled in, dated,
  a reviewer present, matches the requirement), which needs it covers, and
  a verdict. The verdict is settled by the rules here, not by the model
  (settle_rating): an empty template is never evidence, and only a usable
  file covers a need.
- A written note is self-declared: it records who said what and where the
  original record is kept, and it never covers a need.
- The item's status follows its evidence (evidence_outcome): every need
  covered makes it done; usable proof for a missing item makes it
  incomplete. Evidence only ever raises a status, and a person's
  correction (MS-1115) still wins over it.
- Evidence belongs to the analysis, so a later run keeps it. A file that
  changed since it was rated covers nothing until it is rated again
  (is_stale); a deleted file covers nothing at all.
"""
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from services.analysis_setup import parse_json_object
from services.compliance_corrections import content_version
from services.rag.conversation.language import detect_reply_language
from services.rag.gap_check import _read_document_blocks
from services.rag.processor import processor
from services.rag.shared import _extract_total_tokens
from services.storage import supabase as supabase_storage

logger = logging.getLogger(__name__)

# What the AI checks in a file, in the order the page lists them.
CHECKS = ("filled_in", "dated", "reviewer", "matches")
CHECK_RESULTS = ("yes", "no", "unclear")
VERDICTS = ("usable", "needs_checking", "not_evidence", "self_declared")
FILE_SOURCES = ("sources", "upload", "suggested")

# The statuses evidence can raise. done and not_applicable need nothing more;
# not_checked says nothing about the documents.
RAISABLE_STATUSES = ("incomplete", "missing", "needs_decision")

# How much of a file the AI reads to rate it, in characters.
MAX_FILE_CHARS = 12_000
MAX_NEEDS = 4

# Tokens held while each call runs (services/analysis_setup.metered).
NEEDS_TOKEN_RESERVE = 3_000
RATE_TOKEN_RESERVE = 8_000


def reply_language(*texts: Optional[str]) -> str:
    """The language the user works in, from the analysis goal first."""
    for text in texts:
        if text and text.strip():
            return "Indonesian" if detect_reply_language(text) == "id" else "English"
    return "English"


def item_name(item: Dict[str, Any]) -> str:
    code, label = item.get("code"), item.get("label") or ""
    return f"{code} {label}" if code and not label.startswith(code) else label


# ---------------------------------------------------------------------------
# What a requirement needs as proof
# ---------------------------------------------------------------------------

def write_needs(item: Dict[str, Any], language: str) -> Tuple[Optional[Dict[str, Any]], int]:
    """{"headline", "explain", "needs": [{"key", "title", "note"}]}: what would
    prove, in records, that the requirement is carried out, in the user's
    language. Returns (needs, tokens); needs is None when the AI failed or
    gave no usable list. Nothing stands in for it: the needs are stored for
    good, and a stand-in (say, the requirement as its one need) would let a
    single file make the item done."""
    prompt = f"""A company is checking whether it really carries out this requirement:
{item_name(item)}
{('What the check found: ' + item['reason']) if item.get('reason') else ''}

An auditor wants proof that the procedure was actually done, not only written down: filled-in records,
logs, signed forms, minutes, screenshots. List what that proof must show, as 1 to {MAX_NEEDS} needs.
Each need is one record or fact a person can find in their files, in plain words (no jargon, no clause numbers).
Write in {language}:
- "headline": one sentence saying what is needed, addressed to the user (e.g. "Show that the backup is actually tested").
- "explain": one sentence on why a written procedure alone is not enough here.
- "needs": [{{"title": "short, under 10 words", "note": "one sentence: what such a record looks like"}}]
Reply with ONLY JSON, no markdown:
{{"headline": "...", "explain": "...", "needs": [{{"title": "...", "note": "..."}}]}}"""
    try:
        llm, _ = processor.get_llm()
        result = llm.invoke(prompt)
        tokens = _extract_total_tokens(result)
        answer = parse_json_object(result.content if hasattr(result, "content") else str(result))
    except Exception as e:
        logger.warning("evidence: writing needs failed: %s", e)
        return None, 0
    return settle_needs(answer), tokens


def settle_needs(answer: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The AI's needs, with keys n1..n4 and every text trimmed; None when it
    gave none."""
    raw = (answer or {}).get("needs")
    needs = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict):
            continue
        title = _sentence(entry.get("title"), 120)
        if title:
            needs.append({"key": f"n{len(needs) + 1}", "title": title, "note": _sentence(entry.get("note"))})
        if len(needs) == MAX_NEEDS:
            break
    if not needs:
        return None
    return {"headline": _sentence(answer.get("headline")), "explain": _sentence(answer.get("explain")), "needs": needs}


# ---------------------------------------------------------------------------
# Reading and rating a file
# ---------------------------------------------------------------------------

def document_text(collection_id: str, file_name: str) -> str:
    """The file's text as it was indexed (OCR included), in page order; read
    from the file itself when the index has none. Capped at MAX_FILE_CHARS."""
    pages = _indexed_text(collection_id, file_name)
    if not pages:
        from services.ingest.documents import DOCUMENT_EXTRACTORS

        extract = DOCUMENT_EXTRACTORS.get(_ext(file_name))
        if extract:
            try:
                blocks = _read_document_blocks(collection_id, file_name, extract) or []
            except Exception as e:
                logger.warning("evidence: reading %s failed: %s", file_name, e)
                blocks = []
            pages = [(str(b.get("page") or ""), b.get("text") or "") for b in blocks]
    text = "\n".join(f"[page {page}] {body}" if page else body for page, body in pages if body.strip())
    return text[:MAX_FILE_CHARS]


def _indexed_text(collection_id: str, file_name: str) -> List[Tuple[str, str]]:
    store = processor.get_vector_store(collection_id)
    if not store:
        return []
    try:
        docs = list(store.docstore._dict.values())
    except Exception:
        return []
    pages = [
        (str(doc.metadata.get("page") or ""), doc.page_content or "")
        for doc in docs
        if (doc.metadata or {}).get("source") == file_name
    ]

    def page_number(entry: Tuple[str, str]) -> int:
        return int(entry[0]) if entry[0].isdigit() else 0

    return sorted(pages, key=page_number)


def _ext(file_name: str) -> str:
    match = re.search(r"\.[^.]+$", file_name or "")
    return match.group(0).lower() if match else ""


def rate_file(
    item: Dict[str, Any], needs: Dict[str, Any], file_name: str, text: str, language: str
) -> Tuple[Optional[Dict[str, Any]], int]:
    """The AI's rating of one file as evidence for the item, settled by the
    rules in settle_rating. Returns (rating, tokens); rating is None when the
    AI failed or gave no usable answer, which says nothing about the file, so
    the caller stores no verdict for it. A file with no readable text is
    rated: it needs checking by a person."""
    if not text.strip():
        return unreadable_rating(language), 0
    needs_text = "\n".join(f"[{n['key']}] {n['title']}" for n in needs.get("needs") or [])
    prompt = f"""You check whether a file proves that a company actually carried out a procedure.

REQUIREMENT: {item_name(item)}
WHAT THE PROOF MUST SHOW:
{needs_text}

FILE: {file_name}
{text}

Answer each check with "yes", "no" or "unclear", plus one short sentence in {language} saying what you saw:
- "filled_in": the record is filled in with real entries, not an empty form or template.
- "dated": it shows when the activity happened.
- "reviewer": someone other than the author signed, approved or reviewed it.
- "matches": it is about this requirement (not another procedure).
"blank_template": true when the file is only an empty form or template.
"covers": the keys of the needs this file proves on its own.
"summary": one sentence in {language} for the user: what this file shows, and what is still missing.
Reply with ONLY JSON, no markdown:
{{"blank_template": false, "checks": {{"filled_in": {{"result": "yes", "note": "..."}}, "dated": {{"result": "...", "note": "..."}},
"reviewer": {{"result": "...", "note": "..."}}, "matches": {{"result": "...", "note": "..."}}}}, "covers": ["n1"], "summary": "..."}}"""
    try:
        llm, _ = processor.get_llm()
        result = llm.invoke(prompt)
        tokens = _extract_total_tokens(result)
        answer = parse_json_object(result.content if hasattr(result, "content") else str(result))
    except Exception as e:
        logger.warning("evidence: rating %s failed: %s", file_name, e)
        return None, 0
    if not isinstance(answer, dict):
        logger.warning("evidence: rating %s gave no usable answer", file_name)
        return None, tokens
    return settle_rating(answer, needs), tokens


def unreadable_rating(language: str) -> Dict[str, Any]:
    return {
        "verdict": "needs_checking",
        "checks": [{"key": key, "result": "unclear", "note": None} for key in CHECKS],
        "covers": [],
        "summary": "Tidak ada teks yang bisa dibaca dari file ini; cek isinya sendiri."
        if language == "Indonesian" else "No text could be read from this file; check it yourself.",
    }


def settle_rating(answer: Dict[str, Any], needs: Dict[str, Any]) -> Dict[str, Any]:
    """The verdict, by rule rather than by the model's say-so:

    - An empty template, a record that is not filled in, or one about
      another procedure is not evidence, and covers nothing.
    - Usable only when it is filled in and matches the requirement, and is
      not known to lack a date or a reviewer; anything less needs checking
      by a person, and covers nothing until then.
    - A usable file covers the needs it was said to (only real keys); with
      a single need, it covers that one."""
    raw_checks = answer.get("checks") if isinstance(answer.get("checks"), dict) else {}
    checks = []
    for key in CHECKS:
        entry = raw_checks.get(key)
        entry = entry if isinstance(entry, dict) else {"result": entry}
        result = str(entry.get("result") or "").strip().lower()
        checks.append({"key": key, "result": result if result in CHECK_RESULTS else "unclear", "note": _sentence(entry.get("note"))})
    result = {c["key"]: c["result"] for c in checks}

    if answer.get("blank_template") is True or result["filled_in"] == "no" or result["matches"] == "no":
        verdict = "not_evidence"
    elif result["filled_in"] == "yes" and result["matches"] == "yes" and "no" not in (result["dated"], result["reviewer"]):
        verdict = "usable"
    else:
        verdict = "needs_checking"

    covers: List[str] = []
    if verdict == "usable":
        keys = [n["key"] for n in needs.get("needs") or []]
        said = answer.get("covers") if isinstance(answer.get("covers"), list) else []
        covers = [k for k in keys if k in {str(s) for s in said}]
        if not covers and len(keys) == 1:
            covers = keys
    return {"verdict": verdict, "checks": checks, "covers": covers, "summary": _sentence(answer.get("summary"))}


# ---------------------------------------------------------------------------
# A file changing after it was rated
# ---------------------------------------------------------------------------

def file_state(evidence: Dict[str, Any], collections: Optional[Dict[str, Any]] = None) -> str:
    """"current", "changed" (rated before its file changed) or "gone" (the
    file or its collection was deleted). A note is always current.
    `collections` caches lookups across a list of evidence: one per collection."""
    if evidence.get("kind") != "file":
        return "current"
    collection_id = evidence.get("collection_id") or ""
    if collections is None:
        collection = supabase_storage.get_collection(collection_id)
    else:
        if collection_id not in collections:
            collections[collection_id] = supabase_storage.get_collection(collection_id)
        collection = collections[collection_id]
    if not collection or evidence.get("file_name") not in (collection.get("file_names") or []):
        return "gone"
    return "current" if content_version(collection) == evidence.get("content_version") else "changed"


# ---------------------------------------------------------------------------
# The item's status, as its evidence leaves it
# ---------------------------------------------------------------------------

def evidence_outcome(
    ai_status: str, needs: Optional[Dict[str, Any]], evidence: List[Dict[str, Any]], states: Dict[str, str]
) -> Optional[Dict[str, Any]]:
    """{"status", "needs_total", "needs_covered", "evidence_count",
    "usable_count", "self_declared_count"}, or None when there is no
    evidence. Only usable files whose file is unchanged cover needs; a note
    never does. Every need covered makes the item done; usable proof for a
    missing item makes it incomplete. A status evidence cannot raise is
    kept."""
    if not evidence:
        return None
    keys = [n["key"] for n in (needs or {}).get("needs") or []]
    usable = [
        e for e in evidence
        if e.get("kind") == "file" and e.get("verdict") == "usable" and states.get(e["evidence_id"], "current") == "current"
    ]
    covered: Set[str] = {k for e in usable for k in (e.get("covers") or []) if k in keys}
    status = ai_status
    if ai_status in RAISABLE_STATUSES:
        if keys and len(covered) == len(keys):
            status = "done"
        elif ai_status == "missing" and usable:
            status = "incomplete"
    return {
        "status": status,
        "needs_total": len(keys),
        "needs_covered": len(covered),
        "evidence_count": len(evidence),
        "usable_count": len(usable),
        "self_declared_count": sum(1 for e in evidence if e.get("verdict") == "self_declared"),
    }


def needs_checklist(needs: Dict[str, Any], evidence: List[Dict[str, Any]], states: Dict[str, str]) -> List[Dict[str, Any]]:
    """Each need with whether it is covered, and by which evidence."""
    listed = []
    for need in needs.get("needs") or []:
        by = [
            e["evidence_id"] for e in evidence
            if e.get("verdict") == "usable" and need["key"] in (e.get("covers") or [])
            and states.get(e["evidence_id"], "current") == "current"
        ]
        listed.append({**need, "covered": bool(by), "covered_by": by})
    return listed


# ---------------------------------------------------------------------------
# Files the AI suggests, from the same folders
# ---------------------------------------------------------------------------

# Words that make a file name sound like a record of something done rather than a policy.
_RECORD_WORDS = {
    "log", "logs", "record", "records", "report", "reports", "minutes", "evidence", "form", "checklist",
    "signed", "attendance", "register", "test", "result", "results", "review", "audit", "screenshot",
    "catatan", "laporan", "notulen", "notula", "bukti", "formulir", "daftar", "hadir", "absensi", "hasil",
    "uji", "tinjauan", "berita", "acara", "rekaman",
}
_STOP = {"the", "and", "for", "with", "of", "to", "in", "on", "a", "an", "is", "are", "be", "by",
         "yang", "dan", "untuk", "dengan", "dari", "di", "ke", "pada", "atau", "harus", "pdf", "docx", "xlsx"}


def _words(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2 and w not in _STOP}


def suggest_files(
    item: Dict[str, Any],
    needs: Dict[str, Any],
    candidates: Iterable[Dict[str, Any]],
    attached: Set[Tuple[str, str]],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Up to `limit` files (from `candidates`: collection_id, file_name,
    title, folder_path) that look like records of this requirement being
    done: sharing words with the requirement and its needs, and named like a
    record. A file already attached is left out; a file sharing no word with
    the requirement is never suggested."""
    topic = _words(" ".join([item.get("label") or "", item.get("code") or ""]
                            + [n["title"] for n in needs.get("needs") or []]))
    scored = []
    for c in candidates:
        if (c["collection_id"], c["file_name"]) in attached:
            continue
        name_words = _words(re.sub(r"[_\-.]", " ", c["file_name"]) + " " + (c.get("title") or ""))
        overlap = len(topic & name_words)
        if not overlap:
            continue
        record_like = bool(name_words & _RECORD_WORDS)
        scored.append((overlap + (2 if record_like else 0), record_like, c))
    scored.sort(key=lambda s: (-s[0], s[2]["file_name"]))
    return [
        {
            "collection_id": c["collection_id"],
            "file_name": c["file_name"],
            "folder_path": list(c.get("folder_path") or []),
            "record_like": record_like,
        }
        for _, record_like, c in scored[:limit]
    ]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _sentence(value: Any, limit: int = 280) -> Optional[str]:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit] or None
