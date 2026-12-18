# router/compliance.py
"""Gap analysis endpoints. Each route reads the request and calls
services/compliance.py, where runs are checked, metered, stored and exported."""
from typing import List

from fastapi import APIRouter, Depends, Query

from models import (
    EvidenceAddRequest,
    EvidencePage,
    GapAnalysisCorrectionRequest,
    GapAnalysisRequest,
    ReusableAnalysis,
    RevisionChoiceRequest,
    NewVersionConfirmRequest,
    NewVersionPage,
    NewVersionRequest,
    RevisionPage,
    SetupDraft,
    SetupDraftRequest,
    SetupSuggestRequest,
    SetupSuggestion,
    GapAnalysisResponse,
    GapAnalysisRenameRequest,
    GapAnalysisRunListItem,
    RunDeletedResponse,
    RunRenamedResponse,
    UserRecord,
)
from services import analysis_setup
from services import compliance as compliance_service
from services.auth import get_current_user

router = APIRouter()


@router.post("/analysis/gap-analysis", response_model=GapAnalysisResponse)
async def run_gap_analysis(
    body: GapAnalysisRequest,
    user: UserRecord = Depends(get_current_user),
):
    """Run a Skill against reference (+ optional target) collections and
    persist the result as a run. Generic across skills — not ISO-specific."""
    return await compliance_service.run_gap_analysis(body, user)


@router.get("/analysis/gap-analysis/runs", response_model=List[GapAnalysisRunListItem])
async def list_gap_analysis_runs(user: UserRecord = Depends(get_current_user)):
    """History of runs visible to the current user (own runs, or all for admins)."""
    return await compliance_service.list_runs(user)


@router.post("/analysis/gap-analysis/setup/suggest", response_model=SetupSuggestion)
async def suggest_analysis_setup(body: SetupSuggestRequest, user: UserRecord = Depends(get_current_user)):
    """From "What do you want to check?": the rule file and the folders the AI
    suggests (MS-1114)."""
    return await analysis_setup.suggest_for(body.goal, user)


@router.post("/analysis/gap-analysis/setup/draft", response_model=SetupDraft)
async def draft_analysis_requirements(body: SetupDraftRequest, user: UserRecord = Depends(get_current_user)):
    """The requirement list a new analysis would check, for the user to read
    and approve first (MS-1114)."""
    return await analysis_setup.draft_for(body, user)


@router.get("/analysis/gap-analysis/analyses", response_model=List[ReusableAnalysis])
async def list_reusable_analyses(user: UserRecord = Depends(get_current_user)):
    """Analyses whose rule set a new check can reuse (MS-1114). Declared before
    /{run_id} so "analyses" is not read as a run id."""
    return await analysis_setup.reusable_for(user)


@router.get("/analysis/gap-analysis/{run_id}", response_model=GapAnalysisResponse)
async def get_gap_analysis_run(run_id: str, user: UserRecord = Depends(get_current_user)):
    """Full result of a stored run — this is the 'view everything in-app'
    path (not just download): the frontend's full-table dialog reads from
    this endpoint, no re-analysis needed."""
    return await compliance_service.get_run(run_id, user)


@router.patch("/analysis/gap-analysis/{run_id}", response_model=RunRenamedResponse)
async def rename_gap_analysis_run(
    run_id: str,
    body: GapAnalysisRenameRequest,
    user: UserRecord = Depends(get_current_user),
):
    """Give a stored run its own name (MS-1239), so similar runs can be told apart."""
    return await compliance_service.rename_run(run_id, body.name, user)


@router.delete("/analysis/gap-analysis/{run_id}", response_model=RunDeletedResponse)
async def delete_gap_analysis_run(run_id: str, user: UserRecord = Depends(get_current_user)):
    """Delete a stored run — runs never overwrite each other (each gets a
    fresh run_id), so this is the only way to remove one from history."""
    return await compliance_service.delete_run(run_id, user)


@router.get("/analysis/gap-analysis/{run_id}/export")
async def export_gap_analysis_run(
    run_id: str,
    format: str = Query("markdown", pattern="^(markdown|pdf|xlsx)$"),
    user: UserRecord = Depends(get_current_user),
):
    """Render a stored run into a downloadable report. Pure render of
    already-persisted data — no LLM call. Per plan, this is part of Skill 1's
    MVP (not deferred): download is an additional way to take the report
    outside the app, not the only way to see the full result."""
    return await compliance_service.export_run(run_id, format, user)


@router.put("/analysis/gap-analysis/{run_id}/items/{item_id}/correction", response_model=GapAnalysisResponse)
async def correct_gap_analysis_item(
    run_id: str,
    item_id: int,
    body: GapAnalysisCorrectionRequest,
    user: UserRecord = Depends(get_current_user),
):
    """Correct a status the AI got wrong (MS-1115). Returns the whole run, so
    its counts update at once."""
    return await compliance_service.correct_item(run_id, item_id, body, user)


@router.delete("/analysis/gap-analysis/{run_id}/items/{item_id}/correction", response_model=GapAnalysisResponse)
async def undo_gap_analysis_correction(run_id: str, item_id: int, user: UserRecord = Depends(get_current_user)):
    """Undo a correction: the item reads as the AI said again."""
    return await compliance_service.undo_correction(run_id, item_id, user)


@router.get("/analysis/gap-analysis/{run_id}/items/{item_id}/evidence", response_model=EvidencePage)
async def get_item_evidence(run_id: str, item_id: int, user: UserRecord = Depends(get_current_user)):
    """What the requirement needs as proof, the evidence so far and files to add (MS-1116)."""
    return await compliance_service.evidence_page(run_id, item_id, user)


@router.post("/analysis/gap-analysis/{run_id}/items/{item_id}/evidence", response_model=EvidencePage)
async def add_item_evidence(
    run_id: str,
    item_id: int,
    body: EvidenceAddRequest,
    user: UserRecord = Depends(get_current_user),
):
    """Attach a file (rated by the AI) or a self-declared note, and recalculate the item."""
    return await compliance_service.add_evidence(run_id, item_id, body, user)


@router.delete("/analysis/gap-analysis/{run_id}/items/{item_id}/evidence/{evidence_id}", response_model=EvidencePage)
async def remove_item_evidence(
    run_id: str, item_id: int, evidence_id: str, user: UserRecord = Depends(get_current_user)
):
    """Take a piece of evidence off the requirement, and recalculate the item."""
    return await compliance_service.remove_evidence(run_id, item_id, evidence_id, user)


@router.get("/analysis/gap-analysis/{run_id}/items/{item_id}/revision", response_model=RevisionPage)
async def get_item_revision(run_id: str, item_id: int, user: UserRecord = Depends(get_current_user)):
    """The AI's suggestions to complete the item's Word document, and what was chosen so far (MS-1117)."""
    return await compliance_service.revision_page(run_id, item_id, user)


@router.put("/analysis/gap-analysis/{run_id}/items/{item_id}/revision/suggestions/{suggestion_id}",
            response_model=RevisionPage)
async def choose_on_suggestion(
    run_id: str,
    item_id: int,
    suggestion_id: str,
    body: RevisionChoiceRequest,
    user: UserRecord = Depends(get_current_user),
):
    """Answer a suggestion's question, edit its text, use it or skip it."""
    return await compliance_service.choose_on_suggestion(run_id, item_id, suggestion_id, body, user)


@router.post("/analysis/gap-analysis/{run_id}/items/{item_id}/revision/restart", response_model=RevisionPage)
async def restart_item_revision(run_id: str, item_id: int, user: UserRecord = Depends(get_current_user)):
    """Go through the suggestions again from the first."""
    return await compliance_service.restart_revision(run_id, item_id, user)


@router.get("/analysis/gap-analysis/{run_id}/items/{item_id}/revision/download")
async def download_item_revision(run_id: str, item_id: int, user: UserRecord = Depends(get_current_user)):
    """The document with the used suggestions as tracked changes (.docx); the original is not changed."""
    return await compliance_service.download_revision(run_id, item_id, user)


@router.post("/analysis/gap-analysis/{run_id}/new-version/recognise", response_model=NewVersionPage)
async def recognise_new_version(run_id: str, body: NewVersionRequest, user: UserRecord = Depends(get_current_user)):
    """A file just uploaded to Sources, read by the AI: which document of the analysis it replaces,
    its revision and approval block, and what confirming it would recheck (MS-1118)."""
    return await compliance_service.recognise_new_version(run_id, body, user)


@router.post("/analysis/gap-analysis/{run_id}/new-version", response_model=GapAnalysisResponse)
async def confirm_new_version(run_id: str, body: NewVersionConfirmRequest, user: UserRecord = Depends(get_current_user)):
    """Record the new version and recheck only the requirements that use the document it replaces,
    as a new run (MS-1118)."""
    return await compliance_service.confirm_new_version(run_id, body, user)
