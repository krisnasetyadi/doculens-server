# services/compliance.py
"""
Generic "Reference Framework Gap Analysis" — the logic behind router/compliance.py.

Skill-agnostic by design: `skill_id` selects the behavior/output schema.
"compliance_gap_check" (Skill 1) is validated first via ISO 27001/9001 —
ISO is just the first `framework_name` a caller happens to use, nothing
here is ISO-specific. "scenario_regulatory_impact" (Skill 2) is scaffolded
so the endpoint/schema shape exists, but is NOT validated for real
decisions yet (see run_gap_analysis below).
"""
import asyncio
import logging
import uuid
import zipfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

from fastapi import HTTPException
from fastapi.responses import Response

from services.storage import supabase as supabase_storage
from config import config
from models import (
    EvidenceAddRequest,
    EvidencePage,
    GapAnalysisCorrectionRequest,
    GapAnalysisItem,
    GapAnalysisRequest,
    GapAnalysisResponse,
    GapAnalysisRun,
    GapAnalysisRunListItem,
    NewVersionConfirmRequest,
    NewVersionDocument,
    NewVersionPage,
    NewVersionRequest,
    NewVersionRequirement,
    RevisionChoiceRequest,
    RevisionPage,
    UserRecord,
)
from services.rag.processor import processor
from services.rag.gap_check import selected_document_names
from services.rag.gap_locations import NOT_CHECKED, STATUSES, normalize_status, trend, with_legacy_details
from services.billing.enforcement import enforce_gap_check_plan, enforce_member_allocation, enforce_plan_limit
from services.billing.inflight import begin_in_flight, end_in_flight, get_workspace_lock, in_flight_tokens, resolve_workspace_id
from services.billing.ledger import enforce_rate_limit, log_token_usage
from services import analysis_setup, notifications
from services.compliance_corrections import (
    ai_accuracy,
    basis_unchanged,
    build_correction,
    carry_corrections,
    content_version,
    correction_status,
    effective_status,
    present_item,
    remembered_direction,
)
from services.compliance_evidence import (
    FILE_SOURCES,
    NEEDS_TOKEN_RESERVE,
    RATE_TOKEN_RESERVE,
    document_text,
    evidence_outcome,
    file_state,
    needs_checklist,
    rate_file,
    reply_language,
    suggest_files,
    write_needs,
)
from services.compliance_revision import (
    SUGGEST_TOKEN_RESERVE,
    ChoiceRefused,
    can_complete,
    can_use,
    decide,
    download_name,
    fact_sources,
    final_text,
    finished,
    original_docx,
    restart,
    revisable_document,
    revising_mark,
    tracked_changes_for,
    write_suggestions,
)
from services.compliance_export import auditor_rows, render_xlsx
from services.compliance_new_version import (
    RECOGNISE_TOKEN_RESERVE,
    documents_of,
    hold_unsigned,
    merge_recheck,
    recheck_keys,
    recognise_document,
    settle_recognition,
    swap_document,
    unsigned_documents,
    what_moved,
)
from services.lens_guide.scope import load_scope
from services.word.tracked_changes import ChangeNotApplied, apply_tracked_changes, read_paragraphs

logger = logging.getLogger(__name__)

SUPPORTED_SKILLS = {"compliance_gap_check", "scenario_regulatory_impact"}
DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

SCENARIO_SCAFFOLD_DISCLAIMER = (
    "Skill scenario_regulatory_impact masih scaffold (belum divalidasi untuk keputusan nyata). "
    "Ini BUKAN nasihat pajak/hukum resmi — konsultasikan ke konsultan pajak/akuntan bersertifikat "
    "sebelum mengambil keputusan berdasarkan hasil ini."
)


def _normalize_item(item: dict) -> dict:
    """A stored item as the API returns it: runs stored before MS-1112 carry
    met / partial / not_met / unknown, which read as their new statuses, and
    their evidence, citation and recommendation read as a finding, a reason
    and a next step. A corrected item reads as its correction (MS-1115)."""
    item = dict(item)
    item["status"] = normalize_status(item.get("status"))
    item["findings"] = item.get("findings") or []
    item["answered"] = item.get("answered", True) is not False
    return present_item(with_legacy_details(item))


def _summarize(items: List[dict]) -> dict:
    """Counts per status. not_checked is left out: a requirement whose kind of
    document was not selected says nothing about the documents (MS-1112)."""
    summary = {status: 0 for status in STATUSES}
    for item in items:
        status = item.get("status")
        if status in summary:
            summary[status] += 1
    return summary


def _response(run_row: dict, items: List[dict], disclaimer: Optional[str]) -> GapAnalysisResponse:
    return GapAnalysisResponse(
        run=GapAnalysisRun(**run_row),
        items=[GapAnalysisItem(**it) for it in items],
        summary=_summarize(items),
        not_checked=sum(1 for it in items if it.get("status") == NOT_CHECKED),
        total_requirements=len(items),
        disclaimer=disclaimer,
        ai_accuracy=ai_accuracy(items),
    )


def _can_access_run(row: Optional[dict], user: UserRecord) -> bool:
    """Admins can access everything; everyone else only their own runs (or analyses)."""
    if user.role == "admin":
        return True
    if not row:
        return False
    return row.get("owner_id") == user.user_id


def _searched(folder_ids: List[str], collection_ids: List[str], user: UserRecord) -> dict:
    """Where the AI looked, as a missing item states it: the names of the
    folders the documents were picked from (only ones the user may open), and
    how many documents were checked (files, not collections)."""
    document_count = len(selected_document_names(collection_ids))
    names = []
    for folder_id in folder_ids:
        folder = supabase_storage.get_folder(folder_id)
        if folder and (user.role == "admin" or folder.get("owner_id") == user.user_id):
            names.append(folder.get("name") or folder_id)
    return {"folders": names, "document_count": document_count}


# Auditor wording for the downloaded report only; the API keeps the status keys.
EXPORT_STATUS_LABELS = {
    "done": "comply",
    "incomplete": "partially comply",
    "missing": "not comply",
    "needs_decision": "needs decision",
    "not_applicable": "not applicable",
    NOT_CHECKED: "not checked",
}


def _export_status_label(status: str) -> str:
    status = normalize_status(status)
    return EXPORT_STATUS_LABELS.get(status, status)


def _export_status(item: dict) -> str:
    """The status an auditor reads. A corrected item (MS-1115) says who
    corrected it, what the AI said, and why: "comply (dikoreksi Dewi; AI:
    not comply). Buktinya ada di MLT-PO-P03." """
    label = _export_status_label(item.get("status", ""))
    correction = item.get("correction")
    if not correction:
        return label
    ai = _export_status_label(item.get("ai_status") or "")
    who = correction.get("corrected_by_name") or "-"
    return f"{label} (dikoreksi {who}; AI: {ai}). {correction.get('reason') or ''}".strip()


def _item_name(item: dict) -> str:
    """"A.8.13 Information backup": MS-1112 keeps the code apart from the name."""
    code, label = item.get("code"), item.get("label", "")
    return f"{code} {label}" if code and not label.startswith(code) else label


def _render_markdown(run_row: dict, items: List[dict]) -> str:
    lines = [
        f"# Laporan Gap Analysis — {run_row.get('framework_name', '')}",
        "",
        f"- Skill: {run_row.get('skill_id', '')}",
        f"- Dibuat: {run_row.get('created_at', '')}",
        f"- Reference collection: {', '.join(run_row.get('reference_collection_ids') or [])}",
        f"- Target collection(s): {', '.join(run_row.get('target_collection_ids') or []) or '-'}",
        "",
        "> Catatan: laporan ini dihasilkan AI berdasarkan dokumen yang diupload user — "
        "bukan audit/sertifikasi resmi maupun nasihat pajak/hukum resmi.",
        "",
        "| Item | File | Status | Evidence | Rekomendasi |",
        "|---|---|---|---|---|",
    ]
    for item in items:
        source = (item.get("source_citation") or item.get("target_collection_id") or "").replace("|", "/")
        evidence = (item.get("evidence") or "").replace("\n", " ").replace("|", "/")
        recommendation = (item.get("recommendation") or "").replace("\n", " ").replace("|", "/")
        lines.append(f"| {_item_name(item)} | {source} | {_export_status(item).replace('|', '/')} | {evidence} | {recommendation} |")
    return "\n".join(lines)


XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _render_auditor_xlsx(run_row: dict, items: List[dict]) -> bytes:
    """The run as an Excel checklist (MS-1119), with each requirement's
    evidence from its analysis (MS-1116). Blocking: call through
    asyncio.to_thread."""
    evidence = supabase_storage.list_evidence(run_row["analysis_id"]) if run_row.get("analysis_id") else []
    by_key: Dict[str, List[dict]] = {}
    for e in evidence:
        by_key.setdefault(e["requirement_key"], []).append(e)
    rows = auditor_rows(items, by_key, _file_states(evidence))
    summary = _summarize(items)
    not_checked = sum(1 for it in items if it.get("status") == NOT_CHECKED)
    return render_xlsx(run_row, rows, summary, not_checked)


def _render_pdf(run_row: dict, items: List[dict], markdown_fallback: str) -> bytes:
    """Render the run as a PDF. Falls back to returning the markdown as raw
    bytes if reportlab isn't installed — library choice is an implementation
    detail, not a blocker for shipping this endpoint (per plan).

    Landscape + Paragraph cells (not raw strings) so Evidence/Rekomendasi —
    which can be several sentences of free-text from the LLM — wrap inside
    their column instead of forcing the table wider than the page or
    overlapping neighboring columns, which is what a plain reportlab Table
    does with unwrapped strings and no column widths."""
    try:
        import io
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.units import mm
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from xml.sax.saxutils import escape

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=landscape(A4),
            leftMargin=15 * mm,
            rightMargin=15 * mm,
            topMargin=15 * mm,
            bottomMargin=15 * mm,
        )
        styles = getSampleStyleSheet()
        cell_style = ParagraphStyle("GapCell", parent=styles["Normal"], fontSize=8, leading=10)
        header_style = ParagraphStyle(
            "GapHeader", parent=cell_style, textColor=colors.white, fontName="Helvetica-Bold",
        )

        def cell(text: str, style: ParagraphStyle = cell_style) -> Paragraph:
            # Paragraph markup treats bare "&"/"<"/">" as XML — escape first,
            # then restore line breaks as <br/> so multi-line evidence/
            # recommendation text doesn't collapse onto one line.
            safe = escape(text or "—").replace("\n", "<br/>")
            return Paragraph(safe, style)

        has_multiple_targets = len(run_row.get("target_collection_ids") or []) > 1

        story = [
            Paragraph(f"Laporan Gap Analysis — {run_row.get('framework_name', '')}", styles["Title"]),
            Spacer(1, 12),
            Paragraph(f"Dibuat: {run_row.get('created_at', '')}", styles["Normal"]),
            Paragraph(
                "Catatan: laporan ini dihasilkan AI berdasarkan dokumen yang diupload user — "
                "bukan audit/sertifikasi resmi maupun nasihat pajak/hukum resmi.",
                styles["Italic"],
            ),
            Spacer(1, 12),
        ]

        headers = ["Item", "File", "Status", "Evidence", "Rekomendasi"]
        col_widths = [100, 100, 60, 245, 245]  # sums to ~750pt, fits landscape A4 minus margins
        if not has_multiple_targets:
            headers.pop(1)
            col_widths.pop(1)
            col_widths[-2] += 50  # File's freed width goes to the two free-text columns,
            col_widths[-1] += 50  # not Item/Status which don't need it

        table_data = [[cell(h, header_style) for h in headers]]
        for item in items:
            row = [cell(_item_name(item))]
            if has_multiple_targets:
                source = item.get("source_citation") or item.get("target_collection_id") or ""
                row.append(cell(source))
            row.append(cell(_export_status(item)))
            row.append(cell(item.get("evidence", "")))
            row.append(cell(item.get("recommendation", "")))
            table_data.append(row)

        table = Table(table_data, colWidths=col_widths, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E6B4C")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(table)
        doc.build(story)
        return buffer.getvalue()
    except ImportError:
        logger.warning("reportlab not installed — export falling back to markdown bytes for PDF request")
        return markdown_fallback.encode("utf-8")


async def run_gap_analysis(body: GapAnalysisRequest, user: UserRecord):
    """Run a skill and store the result as a run of an analysis (MS-1112).

    The story: open the analysis being run again (if any), settle which rule
    set this run checks, make sure every document is the user's to read, run
    the metered check, file the run under its analysis, keep the corrections
    people made on the last run (MS-1115) and the evidence attached to its
    requirements (MS-1116), record how each requirement moved since then,
    and store it."""
    _check_request(body)
    analysis = await _open_analysis(body.analysis_id, user)
    rule_set = _rule_set_for(body, analysis)
    await _check_collection_access(
        user, rule_set.reference_collection_ids + body.target_collection_ids, checking_again=analysis is not None
    )

    if body.skill_id == "scenario_regulatory_impact":
        # Scaffold only: the endpoint works end to end (request validated, run
        # stored) so the structure exists, but it deliberately returns no
        # analysis: this skill is not validated for real tax/legal decisions.
        return await _store_run(body, user, rule_set, [], SCENARIO_SCAFFOLD_DISCLAIMER)

    # Paid-plan feature (a run costs 130k-260k tokens), checked before any LLM
    # work. See services.billing.plans.GAP_CHECK_PLAN_IDS.
    await asyncio.to_thread(enforce_gap_check_plan, user)
    if not body.target_collection_ids:
        raise HTTPException(status_code=400, detail="target_collection_ids is required for compliance_gap_check")

    folder_ids = body.target_folder_ids or list((analysis or {}).get("target_folder_ids") or [])
    searched = await asyncio.to_thread(_searched, folder_ids, body.target_collection_ids, user)
    # Files a new version replaced (MS-1118) are never read again.
    replaced = list(await asyncio.to_thread(supabase_storage.replaced_documents, body.target_collection_ids))
    items, disclaimer, requirements = await _run_metered_gap_check(
        user, rule_set, body.target_collection_ids, searched, replaced
    )

    filed = await _file_under_analysis(body, user, analysis, rule_set, requirements, folder_ids)
    await asyncio.to_thread(carry_corrections, items, filed.previous_corrections)
    await asyncio.to_thread(carry_evidence, items, filed.analysis_id if analysis else None)
    if analysis:
        # A new version nobody signed yet keeps its requirements from Done (MS-1118).
        hold_unsigned(items, await asyncio.to_thread(_unsigned_documents, filed.analysis_id, None))
    _record_trends(items, filed.previous_statuses)
    response = await _store_run(body, user, rule_set, items, disclaimer, filed, searched)
    # The bell (MS-1120): whoever started the check, also if they left the page.
    await asyncio.to_thread(
        notifications.notify, user.user_id, notifications.analysis_done_message,
        response.run.model_dump(mode="json"), response.summary,
    )
    return response


def _check_request(body: GapAnalysisRequest) -> None:
    if body.skill_id not in SUPPORTED_SKILLS:
        raise HTTPException(status_code=400, detail=f"Unknown skill_id. Supported: {sorted(SUPPORTED_SKILLS)}")
    if not body.reference_collection_ids:
        raise HTTPException(status_code=400, detail="reference_collection_ids is required")
    if body.requirements is not None:
        keys = [r.key for r in body.requirements]
        if not keys:
            raise HTTPException(status_code=400, detail="Keep at least one requirement to check")
        if len(set(keys)) != len(keys):
            raise HTTPException(status_code=400, detail="Each requirement in the list needs its own key")


async def _open_analysis(analysis_id: Optional[str], user: UserRecord) -> Optional[dict]:
    """The analysis this run belongs to, with its latest rule set; None for a new one."""
    if not analysis_id:
        return None
    analysis = await asyncio.to_thread(supabase_storage.get_analysis, analysis_id)
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")
    if not _can_access_run(analysis, user):
        raise HTTPException(status_code=403, detail="Not allowed to access this analysis")
    return analysis


@dataclass
class RuleSet:
    """What one run checks against: the reference, its requirement list (None
    until it has been read from the reference once) and the user's directions."""
    framework_name: str
    reference_collection_ids: List[str]
    requirements: Optional[List[dict]]
    directions: str


def _rule_set_for(body: GapAnalysisRequest, analysis: Optional[dict]) -> RuleSet:
    """A new analysis takes everything from the request: the requirement list
    the user approved (MS-1114), or none, so the check reads it from the
    reference. A run of an existing one keeps its reference and requirement
    list, so items compare by key with the last run; directions sent with the
    request replace the stored ones (and become a new rule-set version, see
    _file_under_analysis)."""
    if not analysis:
        approved = [r.model_dump(exclude={"applicable"}) for r in body.requirements] if body.requirements else None
        return RuleSet(body.framework_name, list(body.reference_collection_ids), approved, body.directions or "")
    return RuleSet(
        framework_name=analysis.get("framework_name") or body.framework_name,
        reference_collection_ids=list(analysis.get("reference_collection_ids") or body.reference_collection_ids),
        requirements=analysis.get("requirements") or None,
        directions=body.directions if body.directions is not None else (analysis.get("directions") or ""),
    )


async def _check_collection_access(user: UserRecord, collection_ids: List[str], checking_again: bool) -> None:
    """Admins can reach every PDF collection; everyone else only their own (the
    rule services/agnostic.py enforces for hybrid search). Without this, a
    non-admin could point reference/target ids at another user's private
    collection and read its content back out through the findings' quotes.

    When an analysis is checked again, a document refused because it no
    longer exists was deleted since its last run: that is said plainly, as
    it is not an access problem. A new run never says it, so a refusal does
    not reveal whether someone else's document exists."""
    allowed = set(await asyncio.to_thread(
        supabase_storage.list_collection_ids_for_user, user.user_id, user.role == "admin"
    ))
    refused = set(collection_ids) - allowed
    if not refused:
        return
    if not checking_again:
        raise HTTPException(status_code=403, detail="One or more collections are not accessible to you")
    deleted = [cid for cid in refused if await asyncio.to_thread(supabase_storage.get_collection, cid) is None]
    if len(deleted) == len(refused):
        raise HTTPException(
            status_code=404,
            detail="A document this analysis checks has been deleted. Start a new analysis with the documents you have now.",
        )
    raise HTTPException(status_code=403, detail="One or more collections are not accessible to you")


async def _run_metered_gap_check(
    user: UserRecord, rule_set: RuleSet, target_collection_ids: List[str], searched: dict,
    excluded_files: Optional[List[Tuple[str, str]]] = None,
) -> Tuple[List[dict], str, List[dict]]:
    """The check itself, metered like /agnostic/query (MS-248): otherwise the
    rate limit and per-member allocation would be opt-in by which feature you
    use. The workspace lock is held only to reserve
    config.gap_check_token_reserve tokens as in-flight; the multi-minute run
    happens outside it, so it does not freeze every other chat in the
    workspace (see services.billing.inflight.begin_in_flight).
    Returns (items, disclaimer, the requirement list the run used)."""
    workspace_id = await asyncio.to_thread(resolve_workspace_id, user)
    reserve = config.gap_check_token_reserve
    async with get_workspace_lock(workspace_id):
        pending_workspace, pending_user = in_flight_tokens(workspace_id, user.user_id)
        await asyncio.to_thread(enforce_rate_limit, user.user_id, pending_user)
        workspace_cap = await asyncio.to_thread(enforce_plan_limit, user, pending_workspace, reserve)
        user_cap = await asyncio.to_thread(enforce_member_allocation, user, pending_user, reserve)
        reservation = begin_in_flight(workspace_id, user.user_id, reserve, workspace_cap, user_cap)

    try:
        # Several blocking LLM calls: off the event loop, or one run freezes
        # every other request (health checks included) until it finishes.
        items, disclaimer, tokens_consumed, requirements = await asyncio.to_thread(
            processor.run_compliance_gap_check,
            reference_collection_ids=rule_set.reference_collection_ids,
            target_collection_ids=target_collection_ids,
            framework_name=rule_set.framework_name,
            requirements=rule_set.requirements,
            directions=rule_set.directions,
            searched=searched,
            excluded_files=excluded_files,
        )
        if tokens_consumed:
            try:
                await asyncio.to_thread(log_token_usage, user.user_id, tokens_consumed)
            except Exception:
                logger.warning("run_gap_analysis: failed to log token usage", exc_info=True)
    finally:
        end_in_flight(reservation)
    return items, disclaimer, requirements


@dataclass
class FiledRun:
    """Where a run is filed: its analysis, the rule-set version it checked,
    and, by requirement key, the statuses its trends compare against and the
    corrections people made on the analysis's previous run."""
    analysis_id: Optional[str] = None
    rule_set_version: Optional[int] = None
    previous_statuses: Dict[str, str] = field(default_factory=dict)
    previous_corrections: Dict[str, dict] = field(default_factory=dict)


async def _file_under_analysis(
    body: GapAnalysisRequest,
    user: UserRecord,
    analysis: Optional[dict],
    rule_set: RuleSet,
    requirements: List[dict],
    folder_ids: List[str],
) -> FiledRun:
    """A first run creates its analysis with rule set version 1. A later run
    reads the previous run's statuses first (before this run is stored), and
    saves a new rule-set version whenever the requirement list or directions
    it used differ from the stored ones: a rule set is never changed in place,
    so every run names exactly what it was checked against."""
    if not analysis:
        analysis_id = str(uuid.uuid4())
        created = await asyncio.to_thread(
            supabase_storage.create_analysis,
            analysis_id, user.user_id, body.goal or rule_set.framework_name, folder_ids,
            rule_set.framework_name, rule_set.reference_collection_ids, requirements, rule_set.directions,
        )
        return FiledRun(analysis_id, 1) if created else FiledRun()

    analysis_id = analysis["analysis_id"]
    previous_statuses = await asyncio.to_thread(supabase_storage.get_latest_run_statuses, analysis_id)
    previous_corrections = await asyncio.to_thread(supabase_storage.get_latest_corrections, analysis_id)
    version = analysis.get("rule_set_version")
    if requirements != (analysis.get("requirements") or []) or rule_set.directions != (analysis.get("directions") or ""):
        version = await asyncio.to_thread(
            supabase_storage.add_rule_set_version,
            analysis_id, rule_set.framework_name, rule_set.reference_collection_ids, requirements, rule_set.directions,
        ) or version
    if body.target_folder_ids and list(body.target_folder_ids) != list(analysis.get("target_folder_ids") or []):
        await asyncio.to_thread(supabase_storage.update_analysis_targets, analysis_id, body.target_folder_ids)
    return FiledRun(analysis_id, version, previous_statuses, previous_corrections)


def _record_trends(items: List[dict], previous_statuses: Dict[str, str]) -> None:
    """Each item's move since the previous run, by the status in use (a kept
    correction over the AI's): improved, worse or unchanged. None on a first
    run, for requirements that were not checked, and for ones the AI gave no
    answer for and nobody corrected, which say nothing about the documents."""
    for item in items:
        previous = previous_statuses.get(item.get("requirement_key"))
        status = effective_status(item)
        compared = status != NOT_CHECKED and (item.get("answered", True) or item.get("correction"))
        item["trend"] = trend(previous, status) if compared else None


async def _store_run(
    body: GapAnalysisRequest,
    user: UserRecord,
    rule_set: RuleSet,
    items: List[dict],
    disclaimer: str,
    filed: Optional[FiledRun] = None,
    searched: Optional[dict] = None,
) -> GapAnalysisResponse:
    filed = filed or FiledRun()
    run_id = str(uuid.uuid4())
    run = {
        "run_id": run_id,
        "skill_id": body.skill_id,
        "framework_name": rule_set.framework_name,
        "reference_collection_ids": rule_set.reference_collection_ids,
        "target_collection_ids": body.target_collection_ids,
        "scenario_input": body.scenario_input,
        "status": "completed",
        "analysis_id": filed.analysis_id,
        "rule_set_version": filed.rule_set_version,
        "searched": searched,
    }
    await asyncio.to_thread(supabase_storage.create_gap_analysis_run, owner_id=user.user_id, **run)
    await asyncio.to_thread(supabase_storage.save_gap_analysis_items, run_id, items)
    stored = await asyncio.to_thread(supabase_storage.get_gap_analysis_run, run_id)
    # Read back so each item has the id a correction addresses it by (MS-1115).
    stored_items = await asyncio.to_thread(supabase_storage.get_gap_analysis_items, run_id) if items else []
    shown = [_normalize_item(it) for it in stored_items] or [present_item(it) for it in items]
    await asyncio.to_thread(_mark_revisions, shown, filed.analysis_id)
    return _response(stored or {**run, "created_at": ""}, shown, disclaimer)


async def list_runs(user: UserRecord):
    is_admin = user.role == "admin"
    rows = supabase_storage.list_gap_analysis_runs(owner_id=user.user_id, is_admin=is_admin)
    return [
        GapAnalysisRunListItem(**row, run_by=row.get("owner_email") if is_admin else None)
        for row in rows
    ]


async def get_run(run_id: str, user: UserRecord):
    run_row = await asyncio.to_thread(supabase_storage.get_gap_analysis_run, run_id)
    if not run_row:
        raise HTTPException(status_code=404, detail="Run not found")
    if not _can_access_run(run_row, user):
        raise HTTPException(status_code=403, detail="Not allowed to access this run")

    stored = await asyncio.to_thread(supabase_storage.get_gap_analysis_items, run_id)
    items = [_normalize_item(it) for it in stored]
    await asyncio.to_thread(_mark_revisions, items, run_row.get("analysis_id"))
    return _response(run_row, items, None)


async def rename_run(run_id: str, name: str, user: UserRecord):
    run_row = await asyncio.to_thread(supabase_storage.get_gap_analysis_run, run_id)
    if not run_row:
        raise HTTPException(status_code=404, detail="Run not found")
    if not _can_access_run(run_row, user):
        raise HTTPException(status_code=403, detail="Not allowed to rename this run")

    ok = await asyncio.to_thread(supabase_storage.rename_gap_analysis_run, run_id, name)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to rename run")
    return {"run_id": run_id, "name": name}


async def delete_run(run_id: str, user: UserRecord):
    run_row = supabase_storage.get_gap_analysis_run(run_id)
    if not run_row:
        raise HTTPException(status_code=404, detail="Run not found")
    if not _can_access_run(run_row, user):
        raise HTTPException(status_code=403, detail="Not allowed to delete this run")

    ok = await asyncio.to_thread(supabase_storage.delete_gap_analysis_run, run_id)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to delete run")
    return {"run_id": run_id, "deleted": True}


async def export_run(run_id: str, format: str, user: UserRecord):
    run_row = await asyncio.to_thread(supabase_storage.get_gap_analysis_run, run_id)
    if not run_row:
        raise HTTPException(status_code=404, detail="Run not found")
    if not _can_access_run(run_row, user):
        raise HTTPException(status_code=403, detail="Not allowed to access this run")

    stored = await asyncio.to_thread(supabase_storage.get_gap_analysis_items, run_id)
    items = [_normalize_item(it) for it in stored]

    if format == "xlsx":
        # "Download for auditor" (MS-1119): a checklist the auditor can filter and annotate.
        content = await asyncio.to_thread(_render_auditor_xlsx, run_row, items)
        return Response(
            content=content,
            media_type=XLSX_MEDIA_TYPE,
            headers={"Content-Disposition": f'attachment; filename="gap-analysis-{run_id}.xlsx"'},
        )

    markdown = _render_markdown(run_row, items)
    if format == "markdown":
        return Response(
            content=markdown,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="gap-analysis-{run_id}.md"'},
        )

    pdf_bytes = _render_pdf(run_row, items, markdown)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="gap-analysis-{run_id}.pdf"'},
    )


# ---------------------------------------------------------------------------
# Correcting a status (MS-1115); the rules are in services/compliance_corrections.py
# ---------------------------------------------------------------------------

async def correct_item(run_id: str, item_id: int, body: GapAnalysisCorrectionRequest, user: UserRecord):
    """Store a person's correction of one item and return the run as it now
    reads, so its counts update at once. The story: open the item, check the
    correction makes sense (a status a person may set; for a missed document,
    one they can open that holds the file), store it beside the AI's status,
    and only then, when asked to remember it, add it to the rule set's
    directions (so a failed save never leaves a direction behind)."""
    run_row, item = await _open_item(run_id, item_id, user)
    if item.get("status") == NOT_CHECKED:
        raise HTTPException(status_code=400, detail="A requirement that was not checked can't be corrected")
    if correction_status(body) is None:
        raise HTTPException(status_code=400, detail="Choose done, incomplete, missing or not applicable")
    if body.kind == "missed_document":
        await _check_missed_document(body, user)

    correction = await asyncio.to_thread(build_correction, body, item, user)
    if not await asyncio.to_thread(supabase_storage.set_item_correction, run_id, item_id, correction):
        raise HTTPException(status_code=500, detail="Failed to save the correction")
    if body.remember:
        direction = await _remember(run_row, item, body)
        if direction:
            await asyncio.to_thread(
                supabase_storage.set_item_correction, run_id, item_id, {**correction, "direction": direction}
            )
    return await get_run(run_id, user)


async def undo_correction(run_id: str, item_id: int, user: UserRecord):
    """Take a correction back: the item reads as the AI said again. A
    direction it added to the rule set stays; it is edited with the rule set."""
    await _open_item(run_id, item_id, user)
    if not await asyncio.to_thread(supabase_storage.set_item_correction, run_id, item_id, None):
        raise HTTPException(status_code=500, detail="Failed to undo the correction")
    return await get_run(run_id, user)


async def _open_item(run_id: str, item_id: int, user: UserRecord) -> Tuple[dict, dict]:
    """The run and one of its items, as stored (status = the AI's), for
    someone allowed to change the run: its owner or an admin."""
    run_row = await asyncio.to_thread(supabase_storage.get_gap_analysis_run, run_id)
    if not run_row:
        raise HTTPException(status_code=404, detail="Run not found")
    if not _can_access_run(run_row, user):
        raise HTTPException(status_code=403, detail="Not allowed to change this run")
    items = await asyncio.to_thread(supabase_storage.get_gap_analysis_items, run_id)
    item = next((it for it in items if it.get("item_id") == item_id), None)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found in this run")
    item = with_legacy_details({**item, "status": normalize_status(item.get("status")), "findings": item.get("findings") or []})
    return run_row, item


async def _check_missed_document(body: GapAnalysisCorrectionRequest, user: UserRecord) -> None:
    """A missed document must be named, be one the user can open, and hold
    the file they name: its pointer has to open for whoever reads the item."""
    document = body.document
    if not document:
        raise HTTPException(status_code=400, detail="Choose the document the AI missed")
    await _check_collection_access(user, [document.collection_id], checking_again=False)
    collection = await asyncio.to_thread(supabase_storage.get_collection, document.collection_id)
    if not collection or document.file_name not in (collection.get("file_names") or []):
        raise HTTPException(status_code=400, detail="That file is not in the chosen document")


async def _remember(run_row: dict, item: dict, body: GapAnalysisCorrectionRequest) -> Optional[str]:
    """Add the correction as a direction to the analysis's rule set, as a new
    version (a rule set is never changed in place), and return the line
    added. None for a run that belongs to no analysis (stored before
    MS-1112), which has no rule set, or when the direction couldn't be
    stored."""
    analysis_id = run_row.get("analysis_id")
    if not analysis_id:
        return None
    line = remembered_direction(item, body)
    version = await asyncio.to_thread(supabase_storage.add_rule_set_direction, analysis_id, line)
    return line if version is not None else None


# ---------------------------------------------------------------------------
# Evidence that a procedure was carried out (MS-1116); the rules are in
# services/compliance_evidence.py. Evidence belongs to a requirement of an
# analysis, so it needs a run stored since MS-1112.
# ---------------------------------------------------------------------------

async def evidence_page(run_id: str, item_id: int, user: UserRecord) -> EvidencePage:
    """What the requirement needs as proof, the evidence so far (a file that
    changed since it was rated is rated again first), the status it leaves
    the item at, and files from the same folders worth adding."""
    run_row, item = await _open_evidence_item(run_id, item_id, user)
    needs = await _needs_for(run_row, item, user)
    await _rerate_changed_files(run_row, item, needs, user)
    return await _settle_and_show(run_row, item, needs, user)


async def add_evidence(run_id: str, item_id: int, body: EvidenceAddRequest, user: UserRecord) -> EvidencePage:
    """Attach a file (rated by the AI) or a self-declared note, store it at
    once and recalculate the item. A file must be one the user can open,
    and not attached to this requirement already."""
    run_row, item = await _open_evidence_item(run_id, item_id, user)
    needs = await _needs_for(run_row, item, user)
    if body.kind == "note":
        evidence = _note_evidence(body)
    else:
        evidence = await _rated_file_evidence(run_row, item, needs, body, user)
    stored = await asyncio.to_thread(supabase_storage.add_evidence, {
        **evidence,
        "analysis_id": run_row["analysis_id"],
        "requirement_key": item["requirement_key"],
        "added_by": user.user_id,
        "added_by_name": user.name or user.email,
    })
    if not stored:
        raise HTTPException(status_code=500, detail="Failed to save the evidence")
    return await _settle_and_show(run_row, item, needs, user)


async def remove_evidence(run_id: str, item_id: int, evidence_id: str, user: UserRecord) -> EvidencePage:
    """Take a piece of evidence off the requirement (an empty template, say)
    and recalculate the item."""
    run_row, item = await _open_evidence_item(run_id, item_id, user)
    removed = await asyncio.to_thread(
        supabase_storage.delete_evidence, run_row["analysis_id"], item["requirement_key"], evidence_id
    )
    if not removed:
        raise HTTPException(status_code=404, detail="Evidence not found for this requirement")
    needs = await _needs_for(run_row, item, user)
    return await _settle_and_show(run_row, item, needs, user)


def carry_evidence(items: List[dict], analysis_id: Optional[str]) -> None:
    """A new run of an analysis: give each requirement the status its
    evidence leaves it at, by the AI's new status. A file that changed or
    was deleted since it was rated covers nothing until it is rated again
    (on the evidence page). Blocking: call through asyncio.to_thread."""
    if not analysis_id:
        return
    evidence = supabase_storage.list_evidence(analysis_id)
    if not evidence:
        return
    needs = supabase_storage.get_evidence_needs(analysis_id)
    states = _file_states(evidence)
    by_key: Dict[str, List[dict]] = {}
    for e in evidence:
        by_key.setdefault(e["requirement_key"], []).append(e)
    for item in items:
        key = item.get("requirement_key")
        if key in by_key and item.get("status") != NOT_CHECKED:
            item["evidence_outcome"] = evidence_outcome(item.get("status"), needs.get(key), by_key[key], states)


async def _open_evidence_item(run_id: str, item_id: int, user: UserRecord) -> Tuple[dict, dict]:
    run_row, item = await _open_item(run_id, item_id, user)
    if not run_row.get("analysis_id") or not item.get("requirement_key"):
        raise HTTPException(
            status_code=400,
            detail="This result was stored before evidence could be added. Run the analysis again to add evidence.",
        )
    if item.get("status") == NOT_CHECKED:
        raise HTTPException(status_code=400, detail="Evidence can't be added to a requirement that was not checked")
    return run_row, item


async def _needs_for(run_row: dict, item: dict, user: UserRecord) -> dict:
    """The requirement's needs: the stored list, or a new one written by the
    AI (metered) and stored before anything refers to it. When the AI can't
    write it, nothing is stored and the page asks to try again."""
    analysis_id, key = run_row["analysis_id"], item["requirement_key"]
    stored = await asyncio.to_thread(supabase_storage.get_evidence_needs, analysis_id, key)
    if key in stored:
        return stored[key]
    await asyncio.to_thread(enforce_gap_check_plan, user)
    language = reply_language(run_row.get("goal"), item.get("label"))
    needs = await analysis_setup.metered(user, NEEDS_TOKEN_RESERVE, write_needs, item, language)
    if not needs:
        raise HTTPException(
            status_code=503, detail="The AI couldn't work out what this requirement needs. Try again in a moment."
        )
    return await asyncio.to_thread(supabase_storage.save_evidence_needs, analysis_id, key, needs)


def _note_evidence(body: EvidenceAddRequest) -> dict:
    note = (body.note or "").strip()
    if not note:
        raise HTTPException(status_code=400, detail="Write what was done")
    return {
        "kind": "note",
        "source": "note",
        "note": note,
        "record_location": (body.record_location or "").strip() or None,
        "verdict": "self_declared",
        "checks": [],
        "covers": [],
        "summary": None,
    }


async def _rated_file_evidence(run_row: dict, item: dict, needs: dict, body: EvidenceAddRequest, user: UserRecord) -> dict:
    if body.source not in FILE_SOURCES or not body.collection_id or not body.file_name:
        raise HTTPException(status_code=400, detail="Choose a file and where it comes from")
    await _check_collection_access(user, [body.collection_id], checking_again=False)
    collection = await asyncio.to_thread(supabase_storage.get_collection, body.collection_id)
    if not collection or body.file_name not in (collection.get("file_names") or []):
        raise HTTPException(status_code=400, detail="That file is not in the chosen document")
    attached = await asyncio.to_thread(supabase_storage.list_evidence, run_row["analysis_id"], item["requirement_key"])
    if any(e.get("collection_id") == body.collection_id and e.get("file_name") == body.file_name for e in attached):
        raise HTTPException(status_code=409, detail="This file is already attached as evidence")
    rating = await _rate(run_row, item, needs, body.collection_id, body.file_name, user)
    if rating is None:
        # Nothing is stored: a failed check says nothing about the file.
        raise HTTPException(status_code=503, detail="The AI couldn't check this file just now. Try again in a moment.")
    return {
        "kind": "file",
        "source": body.source,
        "collection_id": body.collection_id,
        "file_name": body.file_name,
        "content_version": content_version(collection),
        "note": None,
        "record_location": None,
        **rating,
    }


async def _rate(
    run_row: dict, item: dict, needs: dict, collection_id: str, file_name: str, user: UserRecord
) -> Optional[dict]:
    """The file's rating, or None when the AI could not rate it."""
    await asyncio.to_thread(enforce_gap_check_plan, user)
    language = reply_language(run_row.get("goal"), item.get("label"))

    def read_and_rate():
        return rate_file(item, needs, file_name, document_text(collection_id, file_name), language)

    return await analysis_setup.metered(user, RATE_TOKEN_RESERVE, read_and_rate)


async def _rerate_changed_files(run_row: dict, item: dict, needs: dict, user: UserRecord) -> None:
    """Rate again every file of this requirement that changed since it was
    rated, so its verdict and the needs it covers describe the file as it is.
    When the AI can't rate it now, its old rating and version stay: it still
    counts as changed (covering nothing) and is tried again next time."""
    evidence = await asyncio.to_thread(supabase_storage.list_evidence, run_row["analysis_id"], item["requirement_key"])
    states = await asyncio.to_thread(_file_states, evidence)
    for e in evidence:
        if states.get(e["evidence_id"]) != "changed":
            continue
        collection = await asyncio.to_thread(supabase_storage.get_collection, e["collection_id"])
        rating = await _rate(run_row, item, needs, e["collection_id"], e["file_name"], user)
        if rating is None:
            continue
        rating["content_version"] = content_version(collection) if collection else e.get("content_version")
        await asyncio.to_thread(supabase_storage.update_evidence_rating, e["evidence_id"], rating)


async def _settle_and_show(run_row: dict, item: dict, needs: dict, user: UserRecord) -> EvidencePage:
    """Recalculate the item from its evidence, store the outcome on this
    run's item, and return the page."""
    evidence = await asyncio.to_thread(supabase_storage.list_evidence, run_row["analysis_id"], item["requirement_key"])
    states = await asyncio.to_thread(_file_states, evidence)
    outcome = evidence_outcome(item["status"], needs, evidence, states)
    if outcome != item.get("evidence_outcome"):
        if not await asyncio.to_thread(supabase_storage.set_item_evidence_outcome, run_row["run_id"], item["item_id"], outcome):
            raise HTTPException(status_code=500, detail="Failed to update the requirement's status")
    shown = present_item({**item, "evidence_outcome": outcome})
    suggestions = await asyncio.to_thread(_suggestions, run_row, item, needs, evidence, user)
    return EvidencePage(
        run_id=run_row["run_id"],
        item_id=item["item_id"],
        requirement_key=item["requirement_key"],
        code=item.get("code"),
        label=item.get("label") or "",
        status=shown["status"],
        ai_status=item["status"],
        corrected=bool(item.get("correction")),
        headline=needs.get("headline"),
        explain=needs.get("explain"),
        needs=needs_checklist(needs, evidence, states),
        evidence=[{**e, "file_state": states.get(e["evidence_id"], "current")} for e in evidence],
        outcome=outcome,
        suggestions=suggestions,
    )


def _file_states(evidence: List[dict]) -> Dict[str, str]:
    collections: Dict[str, Any] = {}  # each collection looked up once
    return {e["evidence_id"]: file_state(e, collections) for e in evidence if e.get("kind") == "file"}


def _suggestions(run_row: dict, item: dict, needs: dict, evidence: List[dict], user: UserRecord) -> List[dict]:
    """Files from the folders the item's findings point into and the
    analysis's target folders (and their subfolders), plus the documents the
    run checked; never the rule file. Only files the user can open."""
    scope = load_scope(user, active_only=False)
    by_collection = {c.collection_id: c for c in scope.collections}
    folders = set(run_row.get("target_folder_ids") or [])
    for finding in item.get("findings") or []:
        place = (finding or {}).get("location") or {}
        collection = by_collection.get(place.get("collection_id"))
        if collection and collection.folder_id:
            folders.add(collection.folder_id)
    children: Dict[str, List[str]] = {}
    for folder in scope.folders:
        if folder.parent_folder_id:
            children.setdefault(folder.parent_folder_id, []).append(folder.folder_id)
    pending = list(folders)
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in folders:
                folders.add(child)
                pending.append(child)
    targets = set(run_row.get("target_collection_ids") or [])
    references = set(run_row.get("reference_collection_ids") or [])
    candidates = [
        {"collection_id": c.collection_id, "file_name": name, "title": c.title, "folder_path": c.folder_path}
        for c in scope.collections
        if c.collection_id not in references and (c.folder_id in folders or c.collection_id in targets)
        for name in c.file_names
    ]
    attached = {(e.get("collection_id"), e.get("file_name")) for e in evidence if e.get("kind") == "file"}
    return suggest_files(item, needs, candidates, attached)


# ---------------------------------------------------------------------------
# Completing a document with AI (MS-1117); the rules are in
# services/compliance_revision.py. The suggestions belong to a requirement of
# an analysis, and are written against one version of its Word document.
# ---------------------------------------------------------------------------

async def revision_page(run_id: str, item_id: int, user: UserRecord) -> RevisionPage:
    """The AI's suggestions to complete the item's Word document, one step
    each, with what was chosen so far. They are written on first open (and
    again once the document changed)."""
    run_row, item, document, collection = await _open_revision_item(run_id, item_id, user)
    revision = await _revision_for(run_row, item, document, collection, user)
    return _revision_page(run_row, item, revision, collection)


async def choose_on_suggestion(
    run_id: str, item_id: int, suggestion_id: str, body: RevisionChoiceRequest, user: UserRecord
) -> RevisionPage:
    """Answer a suggestion's question, edit its text, use it or skip it, and
    store the choice at once."""
    run_row, item, document, collection = await _open_revision_item(run_id, item_id, user)
    revision = await _current_revision(run_row, item, document, collection)
    name = user.name or user.email
    try:
        return await _store_choices(
            run_row, item, revision, collection,
            lambda suggestions: decide(suggestions, suggestion_id, body.action, body.value, name),
        )
    except LookupError:
        raise HTTPException(status_code=404, detail="Suggestion not found")
    except ChoiceRefused as e:
        # 422, not 409: 409 means "the document changed", which the page answers by reloading.
        raise HTTPException(status_code=422 if body.action == "use" else 400, detail=str(e))


async def restart_revision(run_id: str, item_id: int, user: UserRecord) -> RevisionPage:
    """Go through the suggestions again from the first: uses and skips are
    undone, answers and edited text stay."""
    run_row, item, document, collection = await _open_revision_item(run_id, item_id, user)
    revision = await _current_revision(run_row, item, document, collection)
    return await _store_choices(run_row, item, revision, collection, restart)


async def download_revision(run_id: str, item_id: int, user: UserRecord) -> Response:
    """A copy of the document with the used suggestions as tracked changes by
    the user, built from the original in Sources, which is not changed. The
    requirement is then marked as being revised by them."""
    run_row, item, document, collection = await _open_revision_item(run_id, item_id, user)
    revision = await _current_revision(run_row, item, document, collection)
    changes = tracked_changes_for(revision["suggestions"])
    if not changes:
        raise HTTPException(status_code=400, detail="Use at least one suggestion to download the document")
    original = await asyncio.to_thread(original_docx, document["collection_id"], document["file_name"])
    if original is None:
        raise HTTPException(status_code=404, detail="The document could not be read from Sources")
    author = user.name or user.email
    try:
        result = await asyncio.to_thread(apply_tracked_changes, original, changes, author)
    except ChangeNotApplied as e:
        raise HTTPException(
            status_code=409,
            detail=f"A suggestion could not be placed in the document ({e.reason}). Skip or edit it, then download again.",
        )
    except (ValueError, zipfile.BadZipFile, KeyError):
        raise HTTPException(status_code=400, detail="This file can't be opened as a Word document")
    await asyncio.to_thread(
        supabase_storage.mark_revision_downloaded,
        run_row["analysis_id"], item["requirement_key"], revision["content_version"], user.user_id, author,
    )
    name = download_name(document["file_name"])
    return Response(
        content=result.docx,
        media_type=DOCX_MEDIA_TYPE,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"},
    )


async def _open_revision_item(run_id: str, item_id: int, user: UserRecord) -> Tuple[dict, dict, dict, dict]:
    """The run, the item as it reads now, its Word document and that
    document's collection, for an Incomplete item of an analysis whose
    document the user can open."""
    run_row, stored = await _open_item(run_id, item_id, user)
    if not run_row.get("analysis_id") or not stored.get("requirement_key"):
        raise HTTPException(
            status_code=400,
            detail="This result was stored before documents could be completed with AI. Run the analysis again.",
        )
    item = present_item(stored)
    if not can_complete(item):
        raise HTTPException(
            status_code=400,
            detail="Complete with AI is for an Incomplete requirement whose document is a Word (.docx) file",
        )
    document = revisable_document(item)
    await _check_collection_access(user, [document["collection_id"]], checking_again=False)
    collection = await asyncio.to_thread(supabase_storage.get_collection, document["collection_id"])
    if not collection or document["file_name"] not in (collection.get("file_names") or []):
        raise HTTPException(status_code=404, detail="The document is no longer in Sources")
    return run_row, item, document, collection


async def _revision_for(run_row: dict, item: dict, document: dict, collection: dict, user: UserRecord) -> dict:
    """The stored suggestions when they were written for this version of the
    document, else new ones written by the AI (metered) and stored. When the
    AI can't write them, nothing is stored and the page asks to try again.
    Opened twice at once (two tabs, a reload while the AI writes), the AI is
    asked once: the second request waits and gets what the first stored."""
    stored = await _stored_revision(run_row, item)
    if _is_current(stored, document, collection):
        return stored
    async with _revision_lock(run_row["analysis_id"], item["requirement_key"]):
        stored = await _stored_revision(run_row, item)
        if _is_current(stored, document, collection):
            return stored
        return await _write_revision(run_row, item, document, collection, user)


# One lock per requirement of an analysis while its suggestions are written.
# In-process, like services/billing/inflight.py; across workers, save_revision
# never replaces suggestions already written for the same version of the file.
_revision_locks: Dict[Tuple[str, str], asyncio.Lock] = {}


def _revision_lock(analysis_id: str, requirement_key: str) -> asyncio.Lock:
    return _revision_locks.setdefault((analysis_id, requirement_key), asyncio.Lock())


async def _write_revision(run_row: dict, item: dict, document: dict, collection: dict, user: UserRecord) -> dict:
    await asyncio.to_thread(enforce_gap_check_plan, user)
    original = await asyncio.to_thread(original_docx, document["collection_id"], document["file_name"])
    try:
        paragraphs = await asyncio.to_thread(read_paragraphs, original) if original else None
    except (ValueError, zipfile.BadZipFile, KeyError):
        paragraphs = None
    if not paragraphs:
        raise HTTPException(status_code=400, detail="This file can't be opened as a Word document")
    sources = await asyncio.to_thread(fact_sources, item, list(run_row.get("target_collection_ids") or []), document)
    language = reply_language(run_row.get("goal"), item.get("label"))
    suggestions = await analysis_setup.metered(
        user, SUGGEST_TOKEN_RESERVE, write_suggestions, item, paragraphs, sources, language
    )
    if not suggestions:
        raise HTTPException(
            status_code=503, detail="The AI couldn't prepare suggestions for this document. Try again in a moment."
        )
    saved = await asyncio.to_thread(supabase_storage.save_revision, {
        "analysis_id": run_row["analysis_id"],
        "requirement_key": item["requirement_key"],
        "collection_id": document["collection_id"],
        "file_name": document["file_name"],
        "content_version": content_version(collection),
        "headline": item.get("reason"),
        "suggestions": suggestions,
        "created_by": user.user_id,
    })
    if not saved:
        raise HTTPException(status_code=500, detail="Failed to save the suggestions")
    return saved


async def _current_revision(run_row: dict, item: dict, document: dict, collection: dict) -> dict:
    """The stored suggestions, which a choice or a download needs to be the
    ones written for the document as it is now."""
    stored = await _stored_revision(run_row, item)
    if not stored:
        raise HTTPException(status_code=404, detail="Open the suggestions for this requirement first")
    if not _is_current(stored, document, collection):
        raise HTTPException(
            status_code=409, detail="The document changed since these suggestions were written. Open them again."
        )
    return stored


async def _stored_revision(run_row: dict, item: dict) -> Optional[dict]:
    rows = await asyncio.to_thread(supabase_storage.list_revisions, run_row["analysis_id"], item["requirement_key"])
    return rows[0] if rows else None


def _is_current(revision: Optional[dict], document: dict, collection: dict) -> bool:
    return bool(revision) and (
        revision["collection_id"] == document["collection_id"]
        and revision["file_name"] == document["file_name"]
        and revision["content_version"] == content_version(collection)
    )


async def _store_choices(
    run_row: dict, item: dict, revision: dict, collection: dict, change: Callable[[List[dict]], List[dict]]
) -> RevisionPage:
    """Apply one choice to the suggestions as stored at that moment (not as
    read before), so a choice made at the same time in another tab is kept."""
    saved = await asyncio.to_thread(
        supabase_storage.change_revision_suggestions,
        run_row["analysis_id"], item["requirement_key"], revision["content_version"], change,
    )
    if not saved:
        raise HTTPException(
            status_code=409, detail="The document changed since these suggestions were written. Open them again."
        )
    return _revision_page(run_row, item, saved, collection)


def _revision_page(run_row: dict, item: dict, revision: dict, collection: dict) -> RevisionPage:
    suggestions = revision.get("suggestions") or []
    return RevisionPage(
        run_id=run_row["run_id"],
        item_id=item["item_id"],
        requirement_key=item["requirement_key"],
        code=item.get("code"),
        label=item.get("label") or "",
        status=item["status"],
        headline=revision.get("headline") or item.get("reason"),
        collection_id=revision["collection_id"],
        file_name=revision["file_name"],
        suggestions=[{**s, "final_text": final_text(s), "can_use": can_use(s)} for s in suggestions],
        finished=finished(suggestions),
        revising=revising_mark(revision, content_version(collection)),
    )


def _mark_revisions(items: List[dict], analysis_id: Optional[str]) -> None:
    """Each item says whether "Complete with AI" is offered, and who is
    revising its document, while that document is unchanged. Blocking: call
    through asyncio.to_thread."""
    for item in items:
        item["can_complete"] = bool(analysis_id) and bool(item.get("requirement_key")) and can_complete(item)
    if not analysis_id:
        return
    revisions = {r["requirement_key"]: r for r in supabase_storage.list_revisions(analysis_id) if r.get("downloaded_at")}
    if not revisions:
        return
    # A document replaced by a new version (MS-1118) is no longer being revised.
    replaced = supabase_storage.replaced_documents([r["collection_id"] for r in revisions.values()])
    versions: Dict[str, Optional[str]] = {}
    for item in items:
        revision = revisions.get(item.get("requirement_key"))
        if not revision:
            continue
        cid = revision["collection_id"]
        if cid not in versions:
            collection = supabase_storage.get_collection(cid)
            versions[cid] = (
                content_version(collection)
                if collection and revision["file_name"] in (collection.get("file_names") or []) else None
            )
        current = None if (cid, revision["file_name"]) in replaced else versions[cid]
        item["revising"] = revising_mark(revision, current)


# ---------------------------------------------------------------------------
# A new version of a document rechecks the requirements that use it (MS-1118);
# the rules are in services/compliance_new_version.py
# ---------------------------------------------------------------------------

async def recognise_new_version(run_id: str, body: NewVersionRequest, user: UserRecord) -> NewVersionPage:
    """The file the user just uploaded, read by the AI: its title, number,
    revision and approval block, the analysis's document it is a newer
    version of (if the AI found one and it really matches), and the
    requirements confirming it would recheck. Stored until confirmed."""
    opened = await _open_new_version(run_id, body, user)
    candidates = [] if opened.missing_item else await asyncio.to_thread(_candidates, opened)
    await asyncio.to_thread(enforce_gap_check_plan, user)
    new_text = await asyncio.to_thread(document_text, body.collection_id, body.file_name)
    language = reply_language(opened.base_row.get("goal"))
    answer = await analysis_setup.metered(
        user, RECOGNISE_TOKEN_RESERVE, recognise_document, body.file_name, new_text, candidates, language
    )
    recognition = settle_recognition(answer, body.file_name, candidates)
    stored = await asyncio.to_thread(
        supabase_storage.save_recognised_version, opened.analysis_id, body.collection_id, body.file_name, recognition
    )
    if not stored:
        raise HTTPException(status_code=409, detail="This file was already added to the analysis")
    return _new_version_page(opened, body, recognition)


async def confirm_new_version(run_id: str, body: NewVersionConfirmRequest, user: UserRecord) -> GapAnalysisResponse:
    """The user's answer to "Replace Rev. NN with this?" (or the document
    they picked, or "a different document"): the version is recorded once,
    only the requirements that use the replaced document (and the item it
    was uploaded from) are checked again, as a new run, and then the old
    file is switched off in Sources."""
    first = await _open_new_version(run_id, body, user)
    new = (body.collection_id, body.file_name)
    async with _new_version_lock(first.analysis_id):
        # Read again inside the lock: another version may have been added meanwhile.
        opened = await _open_new_version(run_id, body, user)
        version = await asyncio.to_thread(
            supabase_storage.get_document_version, opened.analysis_id, body.collection_id, body.file_name
        )
        if not version:
            raise HTTPException(status_code=409, detail="Read the uploaded file first")
        replaces = _replaced_document(opened, body)
        claimed = await asyncio.to_thread(
            supabase_storage.claim_document_version, opened.analysis_id, body.collection_id, body.file_name,
            {"collection_id": replaces[0], "file_name": replaces[1]} if replaces else None, user.user_id,
        )
        if not claimed:
            raise HTTPException(status_code=409, detail="This file was already added to the analysis")
        try:
            response = await _recheck(opened, version.get("recognition") or {}, new, replaces, user)
        except BaseException:
            await asyncio.to_thread(
                supabase_storage.release_document_version, opened.analysis_id, body.collection_id, body.file_name
            )
            raise
    await asyncio.to_thread(_retire_replaced, opened, new, replaces, response.run.run_id)
    # The bell (MS-1120): whoever uploaded the new version, with what changed.
    await asyncio.to_thread(
        notifications.notify, user.user_id, notifications.recheck_done_message, response.run.model_dump(mode="json"),
    )
    return response


@dataclass
class OpenedNewVersion:
    """A new version offered to an analysis: the analysis, its latest run
    (where the recheck starts from) with its items, and the item it was
    uploaded from, if any."""
    analysis_id: str
    base_row: dict
    base_items: List[dict]
    from_item: Optional[dict]
    missing_item: bool


async def _open_new_version(run_id: str, body: NewVersionRequest, user: UserRecord) -> OpenedNewVersion:
    """The run's analysis and its latest run, for its owner or an admin, and
    the uploaded file: one the user may open, holding that file, and not
    already one of the analysis's documents."""
    run_row = await asyncio.to_thread(supabase_storage.get_gap_analysis_run, run_id)
    if not run_row:
        raise HTTPException(status_code=404, detail="Run not found")
    if not _can_access_run(run_row, user):
        raise HTTPException(status_code=403, detail="Not allowed to change this run")
    if not run_row.get("analysis_id"):
        raise HTTPException(
            status_code=400, detail="This result was stored before new versions could be added. Run the analysis again."
        )
    base_id = run_row.get("latest_run_id") or run_id
    base_row = run_row if base_id == run_id else await asyncio.to_thread(supabase_storage.get_gap_analysis_run, base_id)
    base_items = [
        with_legacy_details({**it, "status": normalize_status(it.get("status")), "findings": it.get("findings") or []})
        for it in await asyncio.to_thread(supabase_storage.get_gap_analysis_items, base_id)
    ]

    from_item = None
    if body.item_id is not None:
        opened_items = base_items if base_id == run_id else await asyncio.to_thread(supabase_storage.get_gap_analysis_items, run_id)
        key = next((it.get("requirement_key") for it in opened_items if it.get("item_id") == body.item_id), None)
        from_item = next((it for it in base_items if key and it.get("requirement_key") == key), None)
        if not from_item:
            raise HTTPException(status_code=404, detail="Item not found in this run")

    await _check_collection_access(user, [body.collection_id], checking_again=False)
    collection = await asyncio.to_thread(supabase_storage.get_collection, body.collection_id)
    if not collection or body.file_name not in (collection.get("file_names") or []):
        raise HTTPException(status_code=400, detail="That file is not in the uploaded document")
    if body.collection_id in (base_row.get("target_collection_ids") or []):
        raise HTTPException(status_code=409, detail="This file is already one of the analysis's documents")
    missing = bool(from_item) and effective_status(from_item) == "missing"
    return OpenedNewVersion(run_row["analysis_id"], base_row, base_items, from_item, missing)


def _run_documents(opened: OpenedNewVersion) -> List[dict]:
    """Every file the analysis's latest run checked, with its collection's
    name. Blocking."""
    documents = []
    labels = opened.base_row.get("collection_labels") or {}
    targets = opened.base_row.get("target_collection_ids") or []
    replaced = supabase_storage.replaced_documents(targets)
    for cid in targets:
        collection = supabase_storage.get_collection(cid)
        for name in (collection or {}).get("file_names") or []:
            if (cid, name) not in replaced:
                documents.append({"collection_id": cid, "file_name": name, "label": name or labels.get(cid) or cid})
    return documents


def _candidates(opened: OpenedNewVersion) -> List[dict]:
    """The documents the upload may be a new version of, with their first
    lines for the AI: the ones the item it came from rests on first.
    Blocking."""
    first = documents_of(opened.from_item) if opened.from_item else set()
    documents = sorted(_run_documents(opened), key=lambda d: 0 if (d["collection_id"], d["file_name"]) in first else 1)
    return [
        {**d, "text": document_text(d["collection_id"], d["file_name"])[:1_200]}
        for d in documents[:12]
    ]


def _new_version_page(opened: OpenedNewVersion, body: NewVersionRequest, recognition: dict) -> NewVersionPage:
    documents = _run_documents(opened)
    match = recognition.get("match")
    matched = None
    rechecks: List[dict] = []
    if match:
        label = next((d["label"] for d in documents if (d["collection_id"], d["file_name"]) == (match["collection_id"], match["file_name"])), match["file_name"])
        matched = NewVersionDocument(**match, label=label, revision=recognition.get("previous_revision"))
        # What confirming would recheck: the requirements using it, and the item it came from.
        keys = recheck_keys(opened.base_items, (match["collection_id"], match["file_name"]),
                            (opened.from_item or {}).get("requirement_key"))
        rechecks = [it for it in opened.base_items if it.get("requirement_key") in keys]
    return NewVersionPage(
        run_id=opened.base_row["run_id"],
        collection_id=body.collection_id,
        file_name=body.file_name,
        title=recognition.get("title") or "",
        number=recognition.get("number"),
        revision=recognition.get("revision"),
        sign_off=recognition.get("sign_off") or {"state": "no_block"},
        read=bool(recognition.get("read")),
        match=matched,
        newer=recognition.get("newer"),
        documents=[NewVersionDocument(**d) for d in documents],
        rechecks=[_requirement(it) for it in rechecks],
        from_item=_requirement(opened.from_item) if opened.from_item else None,
        missing_item=opened.missing_item,
    )


def _requirement(item: dict) -> NewVersionRequirement:
    return NewVersionRequirement(
        item_id=item.get("item_id"), requirement_key=item.get("requirement_key") or "",
        code=item.get("code"), label=item.get("label") or "", status=effective_status(item),
    )


def _replaced_document(opened: OpenedNewVersion, body: NewVersionConfirmRequest) -> Optional[Tuple[str, str]]:
    """The document the user says this replaces: one the analysis checks."""
    if not body.replaces:
        return None
    replaces = (body.replaces.collection_id, body.replaces.file_name)
    if replaces not in {(d["collection_id"], d["file_name"]) for d in _run_documents(opened)}:
        raise HTTPException(status_code=400, detail="Choose a document this analysis checks")
    return replaces


async def _recheck(
    opened: OpenedNewVersion, recognition: dict, new: Tuple[str, str], replaces: Optional[Tuple[str, str]], user: UserRecord
) -> GapAnalysisResponse:
    """Check again only the requirements that use the replaced document (and
    the item the upload came from), with the new version in its place, and
    store the result as a new run with the others copied from the latest."""
    analysis = await _open_analysis(opened.analysis_id, user)
    base = opened.base_row
    keys = recheck_keys(opened.base_items, replaces, (opened.from_item or {}).get("requirement_key"))
    replaced_alone = False
    if replaces:
        old = await asyncio.to_thread(supabase_storage.get_collection, replaces[0])
        replaced_alone = (old or {}).get("file_names") == [replaces[1]]
    targets = swap_document(list(base.get("target_collection_ids") or []), replaces, new, replaced_alone)
    # Files replaced before, and this one: never read again, even beside others in their collection.
    excluded = list(await asyncio.to_thread(supabase_storage.replaced_documents, targets)) + ([replaces] if replaces else [])
    rule_set = _rule_set_for(GapAnalysisRequest(
        skill_id=base["skill_id"], reference_collection_ids=list(base.get("reference_collection_ids") or []),
        framework_name=base.get("framework_name") or "", target_collection_ids=targets,
    ), analysis)
    folder_ids = list(base.get("target_folder_ids") or [])
    searched = await asyncio.to_thread(_searched, folder_ids, targets, user)

    rechecked: List[dict] = []
    if keys:
        await asyncio.to_thread(enforce_gap_check_plan, user)
        requirements = [r for r in rule_set.requirements or [] if r.get("key") in keys]
        if requirements:
            rule_set.requirements = requirements
            rechecked, _, _ = await _run_metered_gap_check(user, rule_set, targets, searched, excluded)
            if any(not item.get("answered", True) for item in rechecked):
                # Nothing is stored: the confirm is released and the user can try again.
                raise HTTPException(
                    status_code=502, detail="The AI couldn't check the requirements again. Try again in a moment."
                )

    previous_statuses = await asyncio.to_thread(supabase_storage.get_latest_run_statuses, opened.analysis_id)
    previous_corrections = await asyncio.to_thread(supabase_storage.get_latest_corrections, opened.analysis_id)
    # A correction that rested on the replaced document no longer holds.
    await asyncio.to_thread(
        carry_corrections, rechecked, previous_corrections,
        lambda basis: not any((d.get("collection_id"), d.get("file_name")) == replaces for d in basis) and basis_unchanged(basis),
    )
    items = merge_recheck(opened.base_items, rechecked)
    await asyncio.to_thread(carry_evidence, items, opened.analysis_id)
    unsigned = await asyncio.to_thread(_unsigned_documents, opened.analysis_id, replaces)
    if (recognition.get("sign_off") or {}).get("state") == "not_signed":
        unsigned.add(new)
    hold_unsigned(items, unsigned)
    _record_trends(items, previous_statuses)

    match = recognition.get("match") or {}
    recheck = {
        "document": {"collection_id": new[0], "file_name": new[1], "label": recognition.get("title") or new[1],
                     "revision": recognition.get("revision")},
        # The revision the AI read belongs to the document it matched, not to one the user picked.
        "replaced": {"collection_id": replaces[0], "file_name": replaces[1],
                     "revision": recognition.get("previous_revision")
                     if (match.get("collection_id"), match.get("file_name")) == replaces else None} if replaces else None,
        "sign_off": recognition.get("sign_off"),
        "rechecked": what_moved(items, previous_statuses, keys),
    }
    run = {
        "run_id": str(uuid.uuid4()), "skill_id": base["skill_id"], "framework_name": rule_set.framework_name,
        "reference_collection_ids": rule_set.reference_collection_ids, "target_collection_ids": targets,
        "owner_id": user.user_id, "analysis_id": opened.analysis_id,
        "rule_set_version": analysis.get("rule_set_version") if analysis else base.get("rule_set_version"),
        "searched": searched, "recheck": recheck,
    }
    try:
        stored = await asyncio.to_thread(supabase_storage.store_run_after, run, items, base["run_id"])
    except supabase_storage.RunMovedOn:
        raise HTTPException(
            status_code=409, detail="This analysis changed while it was being checked. Open the latest result and try again."
        )
    if not stored:
        raise HTTPException(status_code=500, detail="Failed to save the result")
    return await get_run(run["run_id"], user)


def _unsigned_documents(analysis_id: str, replaces: Optional[Tuple[str, str]]) -> set:
    """Versions of this analysis whose approval block was empty, except the
    one being replaced now. Blocking."""
    unsigned = unsigned_documents(supabase_storage.list_document_versions(analysis_id))
    unsigned.discard(replaces)
    return unsigned


def _retire_replaced(opened: OpenedNewVersion, new: Tuple[str, str], replaces: Optional[Tuple[str, str]], run_id: str) -> None:
    """After the recheck is stored: the version is history, the replaced
    file (when it is the only one in its collection) is switched off in
    Sources, and the new one goes in the folder the old one was in.
    Blocking."""
    supabase_storage.finish_document_version(opened.analysis_id, new[0], new[1], run_id)
    if not replaces:
        return
    old = supabase_storage.get_collection(replaces[0])
    if not old or old.get("file_names") != [replaces[1]]:
        return
    supabase_storage.set_collection_status(replaces[0], False)
    added = supabase_storage.get_collection(new[0])
    if added is not None and not added.get("folder_id") and old.get("folder_id"):
        supabase_storage.set_collection_folder(new[0], old["folder_id"])


_new_version_locks: Dict[str, asyncio.Lock] = {}


def _new_version_lock(analysis_id: str) -> asyncio.Lock:
    """One new version at a time per analysis in this process: two recheck
    runs started together would both start from the same latest run."""
    return _new_version_locks.setdefault(analysis_id, asyncio.Lock())
