"""
MS-1117: "Complete with AI": the AI proposes the missing parts of an
Incomplete requirement's Word document, the user goes through them one at a
time, and downloads a copy of the .docx with the ones they used written as
tracked changes (services/word/tracked_changes.py), to finish and sign in
Word as usual. Wired up in services/compliance.py.

The story of a revision:

- It is offered for an Incomplete item whose findings point into a .docx
  (revisable_document): only Word can carry tracked changes.
- The AI reads the document paragraph by paragraph and passages from the
  other documents of the analysis, and writes 1 to 4 suggestions
  (write_suggestions): a new section, a sentence added, or a sentence
  replaced, each with why it is needed and where its facts come from. A
  fact it does not have becomes a blank and one question, with answers it
  found in the other documents. The rules here, not the model, decide what
  is kept (settle_suggestions): a suggestion must point at a paragraph that
  is really there, and the ones the requirement needs come first.
- Per suggestion the user answers the question, edits the text, uses it or
  skips it (decide). It can't be used while its blank is unanswered
  (can_use). Edited text is marked as edited by the user.
- The download is a new file built from the original in Sources, which is
  never changed (tracked_changes_for). Downloading marks the requirement
  "<name> is revising" (revising_mark) until its document changes.
- The suggestions belong to the requirement of the analysis, so they carry
  to later runs, and they are written against one version of the document:
  when it changes, they are written again.
"""
import logging
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import config
from services.analysis_setup import parse_json_object
from services.compliance_evidence import item_name, reply_language
from services.rag.processor import processor
from services.rag.shared import _extract_total_tokens
from services.storage import supabase as supabase_storage
from services.word.tracked_changes import (
    Change,
    DocParagraph,
    InsertSection,
    InsertSentence,
    ReplaceSentence,
    shifted_number,
)

logger = logging.getLogger(__name__)

KINDS = ("new_section", "add_sentence", "replace_sentence")
DECISIONS = ("use", "skip")
MAX_SUGGESTIONS = 4
MAX_OPTIONS = 3
# Where the answer to a suggestion's question goes in its text.
ANSWER_SLOT = "{{answer}}"

MAX_DOCUMENT_CHARS = 14_000
MAX_PARAGRAPH_CHARS = 600
MAX_SOURCES = 6
MAX_SOURCE_CHARS = 700
MAX_ANSWER_CHARS = 200
MAX_EDIT_CHARS = 4_000

# Tokens held while the suggestions are written (services/analysis_setup.metered).
SUGGEST_TOKEN_RESERVE = 14_000


# ---------------------------------------------------------------------------
# Which items can be completed, and in which document
# ---------------------------------------------------------------------------

def revisable_document(item: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """{"collection_id", "file_name"} of the Word document the item's
    findings point into, the ones about what is missing or partial first;
    None when they point into no .docx (a PDF or a .doc can't carry tracked
    changes, so they get no "Complete with AI")."""
    findings = sorted(item.get("findings") or [], key=lambda f: 0 if (f or {}).get("verdict") in ("missing", "partial") else 1)
    for finding in findings:
        place = (finding or {}).get("location") or {}
        name, collection_id = place.get("file_name") or "", place.get("collection_id")
        if collection_id and name.lower().endswith(".docx"):
            return {"collection_id": collection_id, "file_name": name}
    return None


def can_complete(item: Dict[str, Any]) -> bool:
    """"Complete with AI" is offered on an Incomplete item (as it reads now:
    a correction or evidence may have changed it) whose document is a .docx."""
    return item.get("status") == "incomplete" and revisable_document(item) is not None


# ---------------------------------------------------------------------------
# Writing the suggestions
# ---------------------------------------------------------------------------

def document_language(paragraphs: Sequence[DocParagraph]) -> str:
    """The language the document is written in: what new text in it uses."""
    return reply_language(" ".join(p.text for p in paragraphs[:40]))


def fact_sources(item: Dict[str, Any], target_collection_ids: List[str], document: Dict[str, str]) -> List[Dict[str, Any]]:
    """Passages from the analysis's other documents that may hold the facts
    a suggestion needs (who reviews, how often), numbered S1, S2, ...; the
    document being completed is left out."""
    missing = " ".join(
        (f or {}).get("text") or "" for f in item.get("findings") or [] if (f or {}).get("verdict") != "met"
    )
    query = " ".join(filter(None, [item.get("code"), item.get("label"), item.get("reason"), missing]))[:600]
    if not target_collection_ids or not query.strip():
        return []
    try:
        docs = processor.search_across_collections(query, collection_ids=target_collection_ids, top_k=MAX_SOURCES * 2)
    except Exception as e:
        logger.warning("revision: finding facts for %s failed: %s", item.get("requirement_key"), e)
        return []
    sources = []
    for doc in docs:
        name = (doc.metadata or {}).get("source") or ""
        if not name or (name == document["file_name"] and (doc.metadata or {}).get("collection_id") == document["collection_id"]):
            continue
        sources.append({
            "id": f"S{len(sources) + 1}",
            "file_name": name,
            "collection_id": (doc.metadata or {}).get("collection_id"),
            "page": (doc.metadata or {}).get("page"),
            "text": (doc.page_content or "")[:MAX_SOURCE_CHARS],
        })
        if len(sources) == MAX_SOURCES:
            break
    return sources


def write_suggestions(
    item: Dict[str, Any],
    paragraphs: Sequence[DocParagraph],
    sources: List[Dict[str, Any]],
    user_language: str,
) -> Tuple[Optional[List[Dict[str, Any]]], int]:
    """The AI's suggestions to complete the document, settled by the rules in
    settle_suggestions. Returns (suggestions, tokens); suggestions is None
    when the AI failed or gave nothing usable, and nothing stands in for it:
    the page asks to try again."""
    doc_language = document_language(paragraphs)
    missing = "\n".join(
        f"- {f.get('text')}" + (f" (suggested place: {f['suggested_place']})" if f.get("suggested_place") else "")
        for f in item.get("findings") or [] if (f or {}).get("verdict") in ("missing", "partial") and f.get("text")
    )
    facts = "\n\n".join(
        f"[{s['id']}] {s['file_name']}" + (f", page {s['page']}" if s.get("page") else "") + f"\n{s['text']}"
        for s in sources
    ) or "(none)"
    prompt = f"""A company document does not yet fully meet a requirement. Propose the smallest changes to the
document that would make it meet the requirement, for the document owner to review.

REQUIREMENT: {item_name(item)}
WHAT IS MISSING:
{item.get('summary') or item.get('reason') or ''}
{missing}

THE DOCUMENT, one paragraph per line ([P..] is its id; "##" marks a heading; "(table)" a table cell):
{outline(paragraphs)}

OTHER DOCUMENTS OF THE COMPANY that may hold the facts you need ([S..] is its id):
{facts}

Write 1 to {MAX_SUGGESTIONS} suggestions. Each is one of:
- "new_section": a new heading and its text, after paragraph "after". Number the heading like the
  document's headings (the number the new section takes). "text": its paragraphs, separated by a blank line.
- "add_sentence": "text" added at the end of paragraph "paragraph".
- "replace_sentence": in paragraph "paragraph", the sentence "old" (copied exactly) replaced by "text".
Rules:
- Never change a table (the approval block) and never put a section inside one.
- Do not invent facts. Take each fact from the other documents and give its id in "source" (null when the
  text needs no fact). When ONE fact is unknown (who reviews, a role, a form number), write {ANSWER_SLOT}
  where it goes and ask about it in "question", with up to {MAX_OPTIONS} answers you saw in the other
  documents in "options" ([] when none). At most one {ANSWER_SLOT} per suggestion.
- "required": true when the requirement needs it; false for a helpful extra.
- "heading", "text" and "old" in {doc_language}, as the document is written. "title" (what the change is,
  under 10 words), "why" (one sentence: why the requirement needs it) and "question" in {user_language}.
Reply with ONLY JSON, no markdown:
{{"suggestions": [{{"kind": "new_section", "required": true, "title": "...", "why": "...", "after": "P12",
"paragraph": null, "heading": "5. ...", "old": null, "text": "...", "source": "S1",
"question": {{"text": "...", "options": ["..."]}}}}]}}"""
    try:
        llm, _ = processor.get_llm()
        result = llm.invoke(prompt)
        tokens = _extract_total_tokens(result)
        answer = parse_json_object(result.content if hasattr(result, "content") else str(result))
    except Exception as e:
        logger.warning("revision: writing suggestions failed: %s", e)
        return None, 0
    if not isinstance(answer, dict):
        logger.warning("revision: the suggestions gave no usable answer")
        return None, tokens
    return settle_suggestions(answer, paragraphs, sources), tokens


def outline(paragraphs: Sequence[DocParagraph]) -> str:
    """The document as the AI reads it: every heading, and body paragraphs
    until MAX_DOCUMENT_CHARS."""
    lines, used = [], 0
    for p in paragraphs:
        line = f"[P{p.index}] " + ("## " if p.heading else "") + ("(table) " if p.in_table else "") + p.text[:MAX_PARAGRAPH_CHARS]
        if used + len(line) > MAX_DOCUMENT_CHARS and not p.heading:
            continue
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


def settle_suggestions(
    answer: Dict[str, Any], paragraphs: Sequence[DocParagraph], sources: List[Dict[str, Any]]
) -> Optional[List[Dict[str, Any]]]:
    """The AI's suggestions, kept only when they can be written into the
    document: each points at a paragraph that is there ("P12"), a new
    section never goes into a table, a replaced sentence is in its paragraph
    exactly once. A blank ({{answer}}) keeps its question; a blank without a
    question is dropped with its suggestion, since nothing could fill it. The
    ones the requirement needs come first; ids s1..s4. None when none is left."""
    by_id = {f"P{p.index}": p for p in paragraphs}
    by_source = {s["id"]: s for s in sources}
    kept = []
    for raw in answer.get("suggestions") if isinstance(answer.get("suggestions"), list) else []:
        suggestion = _settle_one(raw, paragraphs, by_id, by_source) if isinstance(raw, dict) else None
        if suggestion:
            kept.append(suggestion)
    kept.sort(key=lambda s: 0 if s["required"] else 1)
    kept = kept[:MAX_SUGGESTIONS]
    for n, suggestion in enumerate(kept, 1):
        suggestion["id"] = f"s{n}"
    return kept or None


def _settle_one(raw, paragraphs, by_id, by_source) -> Optional[Dict[str, Any]]:
    kind = str(raw.get("kind") or "").strip().lower()
    if kind not in KINDS:
        return None
    anchor = by_id.get(str(raw.get("after" if kind == "new_section" else "paragraph") or "").strip().strip("[]").upper())
    # A new section's text is paragraphs, one per line; a sentence is one line.
    text = _text(raw.get("text"), MAX_EDIT_CHARS, keep_lines=kind == "new_section")
    if not anchor or not text:
        return None
    heading = old = None
    if kind == "new_section":
        heading = _text(raw.get("heading"), 200)
        if not heading or anchor.in_table or not _paragraphs_of(text):
            return None
    elif kind == "replace_sentence":
        old = _text(raw.get("old"), MAX_PARAGRAPH_CHARS)
        if not old or anchor.text.count(old) != 1:
            return None
    question = _question(raw.get("question"))
    has_slot = ANSWER_SLOT in text
    if has_slot and (not question or text.count(ANSWER_SLOT) > 1):
        return None
    if not has_slot:
        question = None
    source = by_source.get(str(raw.get("source") or "").strip().strip("[]").upper())
    return {
        "id": None,
        "kind": kind,
        "required": raw.get("required") is not False,
        "title": _text(raw.get("title"), 120) or _default_title(kind, heading),
        "why": _text(raw.get("why"), 400),
        "anchor": _ref(anchor),
        "heading": heading,
        "heading_like": _ref(_heading_like(paragraphs, anchor)) if kind == "new_section" else None,
        "old": old,
        "text": text,
        "source": _source_ref(source) if source else None,
        "question": question,
        "answer": None,
        "edited_text": None,
        "edited_by_name": None,
        "decision": None,
        "preview": _preview(kind, paragraphs, anchor, heading),
    }


def _question(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    text = _text(raw.get("text"), 300)
    if not text:
        return None
    options: List[str] = []
    for option in raw.get("options") if isinstance(raw.get("options"), list) else []:
        option = _text(option, 80)
        if option and option.lower() not in {o.lower() for o in options}:
            options.append(option)
    return {"text": text, "options": options[:MAX_OPTIONS]}


def _heading_like(paragraphs: Sequence[DocParagraph], anchor: DocParagraph) -> DocParagraph:
    """The heading a new section copies the look of: the one its anchor sits
    under, else the document's first heading, else the anchor itself."""
    before = [p for p in paragraphs if p.heading and p.index <= anchor.index]
    if before:
        return before[-1]
    return next((p for p in paragraphs if p.heading), anchor)


def _preview(kind: str, paragraphs: Sequence[DocParagraph], anchor: DocParagraph, heading: Optional[str]) -> Dict[str, Any]:
    """What the page shows around the change: the section it is in and the
    paragraph it follows or changes, and, for a new section, the heading
    after it with the number it moves to."""
    section = [p for p in paragraphs if p.heading and p.index <= anchor.index]
    # The section's heading, also when the suggestion follows that heading itself.
    context_heading = section[-1].text if section else None
    next_heading = None
    if kind == "new_section":
        after = next((p for p in paragraphs if p.heading and p.index > anchor.index), None)
        if after:
            next_heading = {"text": after.text, "becomes": shifted_number(after.text, heading or "")}
    return {
        "context_heading": context_heading,
        "context_text": None if anchor.heading else anchor.text[:MAX_PARAGRAPH_CHARS],
        "anchor_is_heading": anchor.heading,
        "next_heading": next_heading,
    }


def _ref(p: DocParagraph) -> Dict[str, Any]:
    return {"index": p.index, "para_id": p.para_id, "text": p.text}


def _source_ref(source: Dict[str, Any]) -> Dict[str, Any]:
    page = source.get("page")
    label = f"{source['file_name']}, p. {page}" if page not in (None, "") else source["file_name"]
    return {"label": label, "file_name": source["file_name"], "collection_id": source.get("collection_id"), "page": page}


def _default_title(kind: str, heading: Optional[str]) -> str:
    if kind == "new_section":
        return f"Add a new section: {heading}"
    return "Add a sentence" if kind == "add_sentence" else "Replace a sentence"


# ---------------------------------------------------------------------------
# What the user chooses
# ---------------------------------------------------------------------------

def can_use(suggestion: Dict[str, Any]) -> bool:
    """A suggestion with a blank can't be used until its question is
    answered, or the user wrote the text themselves."""
    return not (suggestion.get("question") and not suggestion.get("answer") and not suggestion.get("edited_text"))


def final_text(suggestion: Dict[str, Any]) -> str:
    """The text that goes into the document: the user's own when they edited
    it, else the AI's with the answer in its blank."""
    if suggestion.get("edited_text"):
        return suggestion["edited_text"]
    return suggestion["text"].replace(ANSWER_SLOT, suggestion.get("answer") or ANSWER_SLOT)


class ChoiceRefused(ValueError):
    """A choice that can't be made: the message says why, for the user."""


def decide(
    suggestions: List[Dict[str, Any]], suggestion_id: str, action: str, value: Optional[str], user_name: str
) -> List[Dict[str, Any]]:
    """The suggestions with one choice made: "answer" the question, "edit"
    the text (marked as edited by the user), "use" or "skip" it. Raises
    LookupError for an unknown suggestion and ChoiceRefused for a choice that
    can't be made."""
    updated = [dict(s) for s in suggestions]
    suggestion = next((s for s in updated if s.get("id") == suggestion_id), None)
    if suggestion is None:
        raise LookupError(suggestion_id)
    if action == "answer":
        if not suggestion.get("question"):
            raise ChoiceRefused("This suggestion has no question to answer")
        if value and len(value.strip()) > MAX_ANSWER_CHARS:
            raise ChoiceRefused(f"Keep the answer under {MAX_ANSWER_CHARS} characters, or edit the text instead")
        answer = _text(value, MAX_ANSWER_CHARS)
        if not answer:
            raise ChoiceRefused("Write an answer")
        suggestion["answer"] = answer
    elif action == "edit":
        text = _text(value, MAX_EDIT_CHARS, keep_lines=suggestion.get("kind") == "new_section")
        if not text:
            raise ChoiceRefused("The text can't be empty")
        if ANSWER_SLOT in text:
            raise ChoiceRefused("Fill in the blank before saving the text")
        suggestion["edited_text"] = text
        suggestion["edited_by_name"] = user_name
    elif action == "use":
        if not can_use(suggestion):
            raise ChoiceRefused("Answer the question first")
        suggestion["decision"] = "use"
    elif action == "skip":
        suggestion["decision"] = "skip"
    else:
        raise ChoiceRefused(f"Unknown choice: {action}")
    return updated


def restart(suggestions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Go through the suggestions again: every use or skip is undone; answers
    and edited text stay."""
    return [{**s, "decision": None} for s in suggestions]


def finished(suggestions: List[Dict[str, Any]]) -> bool:
    return bool(suggestions) and all(s.get("decision") in DECISIONS for s in suggestions)


# ---------------------------------------------------------------------------
# The download
# ---------------------------------------------------------------------------

def tracked_changes_for(suggestions: List[Dict[str, Any]]) -> List[Change]:
    """The used suggestions as tracked changes, in document order. Each finds
    its paragraph by its Word id first, its text second."""
    used = sorted((s for s in suggestions if s.get("decision") == "use"), key=lambda s: s["anchor"]["index"])
    changes: List[Change] = []
    for s in used:
        anchor, text = s["anchor"], final_text(s)
        if s["kind"] == "new_section":
            like = s.get("heading_like") or anchor
            changes.append(InsertSection(
                after=anchor["text"], after_id=anchor.get("para_id"),
                heading=s["heading"], paragraphs=_paragraphs_of(text),
                heading_like=like["text"], heading_like_id=like.get("para_id"),
            ))
        elif s["kind"] == "add_sentence":
            changes.append(InsertSentence(paragraph=anchor["text"], paragraph_id=anchor.get("para_id"), text=text))
        else:
            changes.append(ReplaceSentence(paragraph=anchor["text"], paragraph_id=anchor.get("para_id"), old=s["old"], new=text))
    return changes


def original_docx(collection_id: str, file_name: str) -> Optional[bytes]:
    """The document's bytes as stored in Sources: the local upload folder, or
    the bucket when the disk copy is gone. Read only: the original is never
    written to."""
    if ".." in file_name or file_name.startswith(("/", "\\")):
        return None
    path = os.path.join(os.path.abspath(config.upload_folder), collection_id, file_name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    if not supabase_storage.is_enabled():
        return None
    fd, temp_path = tempfile.mkstemp(suffix=".docx")
    os.close(fd)
    try:
        if not supabase_storage.download_document(collection_id, file_name, temp_path):
            return None
        with open(temp_path, "rb") as f:
            return f.read()
    finally:
        os.remove(temp_path)


def download_name(file_name: str) -> str:
    """"MLT-INF-P05.docx" -> "MLT-INF-P05 (draft).docx"."""
    stem = re.sub(r"\.docx$", "", os.path.basename(file_name), flags=re.I)
    return f"{stem} (draft).docx"


def revising_mark(revision: Optional[Dict[str, Any]], current_version: Optional[str]) -> Optional[Dict[str, Any]]:
    """{"by_name", "downloaded_at"} while the document someone downloaded to
    revise is unchanged; gone once a new version of it is in Sources."""
    if not revision or not revision.get("downloaded_at") or current_version != revision.get("content_version"):
        return None
    return {"by_name": revision.get("downloaded_by_name"), "downloaded_at": revision["downloaded_at"]}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _paragraphs_of(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n|\n", text or "") if p.strip()]


def _text(value: Any, limit: int, keep_lines: bool = False) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    text = re.sub(r"[ \t]+", " ", text).strip() if keep_lines else re.sub(r"\s+", " ", text).strip()
    if keep_lines:
        text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:limit] or None
