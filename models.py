# models.py
from pydantic import BaseModel, EmailStr, Field, field_validator
from typing import List, Literal, Optional, Dict, Any, Union
from enum import Enum
from datetime import datetime

class ChatPlatform(str, Enum):
    WHATSAPP = "whatsapp"
    TEAMS = "teams"
    SLACK = "slack"
    TELEGRAM = "telegram"
    GENERIC = "generic"

class UploadResponse(BaseModel):
    collection_id: str
    file_count: int
    status: str
    file_names: Optional[List[str]] = None
    title: Optional[str] = None
    # Set when part of a file could not be indexed (e.g. scanned pages OCR
    # skipped), so the upload does not look fully read when it was not.
    notice: Optional[str] = None


class UploadFromUrlRequest(BaseModel):
    url: str
    title: Optional[str] = None


class UploadFromUrlsRequest(BaseModel):
    urls: List[str]
    title: Optional[str] = None


class DriveFolderRequest(BaseModel):
    url: str
    recursive: Optional[bool] = True
    max_depth: Optional[int] = 5


class DriveFolderItem(BaseModel):
    id: str
    name: str
    url: str
    item_type: str


class DriveFolderItemsResponse(BaseModel):
    folder_id: str
    files: List[DriveFolderItem]
    folders: List[DriveFolderItem]
    count: int


class CreatePublicLinkRequest(BaseModel):
    title: Optional[str] = None
    url: str
    item_urls: Optional[List[str]] = None


class SetPublicLinkActiveRequest(BaseModel):
    link_id: str
    active: bool


class PublicLinkItem(BaseModel):
    id: str
    name: str
    url: str
    item_type: str


class PublicLinkSkippedItem(BaseModel):
    """A file of a link left out of its index, and why (MS-907)."""
    name: str
    url: str
    reason: str


class PublicLinkSource(BaseModel):
    link_id: str
    workspace_id: Optional[str] = None
    title: str
    url: str
    status: str
    item_count: int
    created_at: Union[str, datetime]
    items: List[PublicLinkItem] = []
    # MS-907: the link's saved index. index_status is pending | queued |
    # indexing | ready | failed; index_ready says whether an index exists to
    # search (a failed or running rebuild keeps using the previous one), and
    # index_stale that a build stopped reporting, so a Sync may restart it.
    index_status: str = "pending"
    index_ready: bool = False
    index_stale: bool = False
    index_stage: Optional[str] = None
    index_progress: Optional[int] = None
    index_error: Optional[str] = None
    skipped_items: List[PublicLinkSkippedItem] = []
    last_synced_at: Optional[Union[str, datetime]] = None


class PublicLinkSyncResponse(BaseModel):
    """up_to_date: nothing in the folder changed. indexing: a rebuild was queued (or one already was)."""
    result: str
    link: PublicLinkSource


class PublicLinksResponse(BaseModel):
    links: List[PublicLinkSource]
    count: int


class CreateDatabaseConnectionRequest(BaseModel):
    label: Optional[str] = None
    url: str


class SetDatabaseConnectionActiveRequest(BaseModel):
    connection_id: str
    active: bool


class DbColumnInfo(BaseModel):
    name: str
    type: str
    nullable: bool = True
    primary_key: bool = False


class DbTableInfo(BaseModel):
    name: str
    row_count: Optional[int] = None
    columns: List[DbColumnInfo] = []


class DatabaseConnectionSource(BaseModel):
    connection_id: str
    workspace_id: Optional[str] = None
    label: str
    url: str
    status: str
    table_count: int
    created_at: Union[str, datetime]
    tables: List[DbTableInfo] = []


class DatabaseConnectionsResponse(BaseModel):
    connections: List[DatabaseConnectionSource]
    count: int


class CreateCheckoutSessionRequest(BaseModel):
    plan_id: str


class CheckoutSessionResponse(BaseModel):
    checkout_url: str
    payment_id: str


class PaymentRecord(BaseModel):
    payment_id: str
    plan_id: str
    amount: int
    currency: str
    status: str
    created_at: Union[str, datetime]


class PaymentResponse(BaseModel):
    payment: PaymentRecord


# ===================== TOKEN USAGE & ALLOCATION (MS-248) =====================
# Workspace-level subscription usage plus, on top of it, per-member token
# allocations that an admin distributes out of the workspace's token_limit
# (see services/billing/allocation.py for how these are computed/persisted).

class SubscriptionUsage(BaseModel):
    plan_name: str
    subscription_status: str  # active | expired | none
    token_limit: int
    token_used: int
    token_remaining: int
    period_start: Union[str, datetime]
    period_end: Union[str, datetime]
    next_reset_date: Optional[Union[str, datetime]] = None
    # True once the admin has cancelled — access still runs until period_end
    # (already paid for), it just won't be treated as renewable after that.
    cancel_at_period_end: bool = False
    # False for the synthetic Free-tier plan (nobody's paid — see
    # _get_latest_plan_window's fallback branch) — there's no purchase on
    # file to cancel, so the frontend should hide cancel/resume for it.
    is_paid: bool = True


class TokenQuotaTierUsage(BaseModel):
    interval: str  # daily | weekly | monthly
    token_limit: int
    token_used: int
    token_remaining: int
    period_start: Union[str, datetime]
    next_reset_date: Union[str, datetime]
    blocked: bool


class MemberTokenUsage(BaseModel):
    user_id: str
    email: str
    allocated_tokens: int
    used_tokens: int
    remaining_tokens: int
    usage_percent: float
    # MS-402: True when this member has no explicit token_allocations row and
    # allocated_tokens is the workspace's Default Token Allocation — the
    # value that's actually enforced for them, not an explicit admin pick.
    is_default_allocation: bool = False
    # None for legacy allocations that still follow the workspace plan period.
    quota_anchor_at: Optional[Union[str, datetime]] = None
    quota_tiers: List[TokenQuotaTierUsage] = Field(default_factory=list)


class MyMemberUsageResponse(BaseModel):
    usage: Optional[MemberTokenUsage] = None
    # Whether this user's workspace plan includes Compliance Gap Check
    # (services.billing.plans.GAP_CHECK_PLAN_IDS) — chat-ui hides the feature when False
    # instead of letting the user hit the 403 from enforce_gap_check_plan.
    gap_check_available: bool = False


class MembersUsageResponse(BaseModel):
    subscription: Optional[SubscriptionUsage] = None
    members: List[MemberTokenUsage]
    unallocated_tokens: int
    # MS-402: the pool allocations are carved from and enforced against --
    # differs from subscription.token_limit once a paid plan has expired
    # and the workspace has dropped back to the Free quota.
    pool_token_limit: int = 0
    pool_plan_name: Optional[str] = None


class UpdateMemberAllocationRequest(BaseModel):
    user_id: str
    allocated_tokens: int = Field(..., ge=0, strict=True)
    daily_token_quota: Optional[int] = Field(default=None, ge=0, strict=True)
    weekly_token_quota: Optional[int] = Field(default=None, ge=0, strict=True)


class UpdateMemberAllocationResponse(BaseModel):
    member: MemberTokenUsage
    unallocated_tokens: int


# MS-402: workspace-level "Default Token Allocation" — what a newly created
# team member (or an existing one with no explicit allocation) is capped at.
class WorkspaceTokenSettings(BaseModel):
    default_member_allocation: int


class UpdateWorkspaceTokenSettingsRequest(BaseModel):
    default_member_allocation: int = Field(..., ge=0)


# MS-504: what Settings > Storage and the Files-tab meter show. Limits come
# from the workspace plan, so members see the same numbers as their admin.
class StorageUsageResponse(BaseModel):
    plan_name: str
    used_bytes: int
    limit_bytes: int
    remaining_bytes: int
    usage_percent: float
    max_file_bytes: int
    max_batch_files: int
    # True once no new upload can fit, so the UI need not infer it from
    # remaining_bytes == 0.
    blocked: bool


# Flat, plan-independent safety-net rate limit (same for every user) — see
# services/billing/ledger.py::get_rate_limit_status. Separate from SubscriptionUsage
# / MemberTokenUsage above, which track the per-plan/per-member allocation.
class RateLimitStatus(BaseModel):
    used_tokens: int
    cap_tokens: int
    window_hours: float
    blocked: bool
    reset_at: Optional[Union[str, datetime]] = None


# MS-247 "Efficient Mode" — aggregate stats for the Settings mini-dashboard.
class EfficientModeStats(BaseModel):
    queries_tested: int
    avg_reduction_pct: float
    total_raw_tokens_est: int
    total_final_tokens_est: int
    total_tokens_saved_est: int


# "Request more tokens" (MS-248 follow-up) — in-app only (polled, not real
# push). A member who hit their admin-assigned cap can ask for more; the
# admin sees pending ones in the Billing tab, raises the cap themselves via
# the existing allocation editor, then dismisses the request.
class CreateTokenRequestRequest(BaseModel):
    message: Optional[str] = None


class TokenRequestRecord(BaseModel):
    request_id: str
    user_id: str
    email: str
    message: Optional[str] = None
    status: str  # pending | resolved
    created_at: Union[str, datetime]


class TokenRequestResponse(BaseModel):
    request: TokenRequestRecord


class TokenRequestsResponse(BaseModel):
    requests: List[TokenRequestRecord]
    pending_count: int


class CollectionInfo(BaseModel):
    collection_id: str
    document_count: int
    created_at: Union[str, datetime]
    file_names: List[str]
    title: Optional[str] = None
    status: str = "active"
    owner_id: Optional[str] = None
    folder_id: Optional[str] = None
    is_reference_framework: bool = False
    # MS-1118: the file name of the new version that replaced this document in an analysis.
    replaced_by: Optional[str] = None


class SetPdfCollectionActiveRequest(BaseModel):
    collection_id: str
    active: bool


class SetReferenceFrameworkRequest(BaseModel):
    """MS-848: flag a document in Sources as a reference framework for Gap Check."""
    collection_id: str
    is_reference_framework: bool


# ===================== SOURCE FOLDERS (MS-274) =====================
# Folders group `collections` rows (kind='pdf' or 'chat') for the Files tab
# only. Owner-scoped like collections themselves — there is no "workspace"
# table to attach to (see services/storage/supabase.py::_team_admin_id for why).

class Folder(BaseModel):
    folder_id: str
    name: str
    owner_id: str
    parent_folder_id: Optional[str] = None
    created_at: Union[str, datetime]
    updated_at: Union[str, datetime]


class FolderCreate(BaseModel):
    name: str
    parent_folder_id: Optional[str] = None


class FolderRename(BaseModel):
    name: str
    parent_folder_id: Optional[str] = None


class MoveToFolderRequest(BaseModel):
    collection_id: str
    folder_id: Optional[str] = None  # null = unassign back to root


class DatabaseResult(BaseModel):
    table: str
    data: List[Dict[str, Any]]
    record_count: int
    avg_relevance_score: Optional[float] = None  # Average score dari search results


    # answer: str
    # pdf_sources: List[str]
    # db_results: Dict[str, DatabaseResult]  # FIXED: Dict bukan List
    # processing_time: float
    # search_terms: List[str]

# ===================== CHAT MODELS =====================

class ChatMessage(BaseModel):
    """Single chat message parsed from export file"""
    message_id: Optional[str] = None
    sender: str
    timestamp: datetime
    content: str
    platform: ChatPlatform = ChatPlatform.WHATSAPP
    thread_id: Optional[str] = None
    conversation_id: Optional[str] = None
    raw_line: Optional[str] = None  # Original line for debugging


class ChatCollection(BaseModel):
    """Metadata for an uploaded chat collection"""
    collection_id: str
    platform: ChatPlatform
    file_name: str
    message_count: int
    date_range: Optional[Dict[str, str]] = None  # {"start": ..., "end": ...}
    participants: List[str]
    created_at: datetime
    status: str = "active"


class SetChatCollectionActiveRequest(BaseModel):
    collection_id: str
    active: bool


# ===================== TELEGRAM MODELS =====================
# Live connection (Telethon/MTProto login), not a file upload — see
# services/telegram.py. A connection holds one encrypted user session; a
# connection can have multiple "selected chats", each of which becomes its
# own searchable ChatCollection (platform=telegram) once synced.

# How far back a synced chat is kept: the last month, 3 months, year, or everything.
TelegramHistoryRange = Literal["1m", "3m", "1y", "all"]


class TelegramDialog(BaseModel):
    dialog_id: str
    title: str
    type: str  # "user" | "group" | "channel"
    participants_count: Optional[int] = None


class TelegramDialogsResponse(BaseModel):
    dialogs: List[TelegramDialog]
    count: int


class TelegramSelectedChat(BaseModel):
    dialog_id: str
    title: str
    type: str
    chat_collection_id: Optional[str] = None
    message_count: Optional[int] = None
    history_range: TelegramHistoryRange = "all"
    status: str = "active"
    last_synced_at: Optional[Union[str, datetime]] = None


class TelegramConnectionSource(BaseModel):
    connection_id: str
    label: str
    phone_masked: str
    status: str
    created_at: Union[str, datetime]
    selected_chats: List[TelegramSelectedChat] = []


class TelegramConnectionsResponse(BaseModel):
    connections: List[TelegramConnectionSource]
    count: int
    # False until TELEGRAM_API_ID / TELEGRAM_API_HASH are set, so the client can
    # say "not configured" before a sign-in starts instead of failing midway.
    app_configured: bool = False


class TelegramChatRangeRequest(BaseModel):
    history_range: TelegramHistoryRange


class TelegramChatRemovedResponse(BaseModel):
    status: str
    message: str
    connection_id: str
    dialog_id: str


class TelegramConnectStartRequest(BaseModel):
    # api_id/api_hash identify the Telegram *application* making the request.
    # Leave both out to use DocuLens's own registration (TELEGRAM_API_ID /
    # TELEGRAM_API_HASH); sending them still works for clients older than MS-911.
    api_id: Optional[int] = None
    api_hash: Optional[str] = None
    phone: str
    label: Optional[str] = None


class TelegramConnectStartResponse(BaseModel):
    flow_id: str
    phone: str


class TelegramConnectVerifyRequest(BaseModel):
    flow_id: str
    code: str
    password: Optional[str] = None  # only needed if the account has 2FA enabled


class TelegramConnectVerifyResponse(BaseModel):
    status: str  # "connected" | "password_required"
    connection: Optional[TelegramConnectionSource] = None


class TelegramQrStartRequest(BaseModel):
    label: Optional[str] = None


class TelegramQrCancelRequest(BaseModel):
    flow_id: str


class TelegramQrLoginState(BaseModel):
    """Where a QR sign-in stands. The client polls it and draws `qr_url` (a
    tg://login link Telegram issued) as the QR code; it changes whenever the
    token is renewed. "password_required" continues on connect/verify with the
    same flow_id, like the code flow."""
    flow_id: str
    status: str  # "waiting" | "password_required" | "connected" | "expired" | "error"
    qr_url: Optional[str] = None
    expires_at: Optional[datetime] = None
    connection: Optional[TelegramConnectionSource] = None
    error: Optional[str] = None


class TelegramSyncRequest(BaseModel):
    dialog_ids: List[str]
    # dialog_id -> range, for the chats the user just picked. A chat left out
    # keeps the range it was synced with, or "all" if it was never synced.
    ranges: Dict[str, TelegramHistoryRange] = {}
    # Kept for older clients; ignored. The history range decides how much is read.
    message_limit: Optional[int] = None


class TelegramSyncResult(BaseModel):
    dialog_id: str
    title: str
    chat_collection_id: str
    message_count: int
    status: str  # "success" | "error"
    error: Optional[str] = None


class TelegramSyncResponse(BaseModel):
    results: List[TelegramSyncResult]


class SetTelegramConnectionActiveRequest(BaseModel):
    connection_id: str
    active: bool


class ChatUploadResponse(BaseModel):
    """Response after uploading chat file"""
    collection_id: str
    file_name: str
    platform: str
    message_count: int
    participants: List[str]
    date_range: Optional[Dict[str, str]] = None
    status: str


# ===================== SKILL / GAP-ANALYSIS MODELS =====================
# Generic "Reference Framework Gap Analysis" capability. skill_id selects
# behavior; ISO 27001 is just the first framework_name used with
# "compliance_gap_check" — nothing here is ISO-specific.

class GapAnalysisRequest(BaseModel):
    skill_id: str  # "compliance_gap_check" | "scenario_regulatory_impact"
    reference_collection_ids: List[str]  # array from day one (Opsi A: multi-framework per run)
    framework_name: str  # free-label, e.g. "ISO 27001" or "Ketentuan PPh Pinjaman vs Modal"
    target_collection_ids: List[str] = []  # required for compliance_gap_check — the documents checked
    scenario_input: Optional[str] = None  # used by scenario_regulatory_impact instead of a target collection
    # MS-1112: a run belongs to an analysis. Without analysis_id a new one is
    # made (goal defaults to framework_name); with it, the run reuses that
    # analysis's latest rule set, so its items compare with the previous run.
    analysis_id: Optional[str] = None
    goal: Optional[str] = None
    directions: Optional[str] = None  # extra instructions for the AI, kept in the rule set
    target_folder_ids: List[str] = []  # the folders the documents were picked from, for "where the AI searched"
    # MS-1114: the requirement list the user approved for a new analysis
    # (rule set version 1); None reads it from the reference as before.
    requirements: Optional[List["DraftRequirement"]] = Field(default=None, max_length=2000)


# ===================== ANALYSIS SETUP (MS-1114) =====================
# Starting an analysis from one sentence: the AI suggests the rule file and
# the folders, drafts the requirement list for the user to read, and the run
# starts from the approved list.

class SetupSuggestRequest(BaseModel):
    goal: str = Field(..., min_length=3, max_length=500)  # "What do you want to check?"


class RuleFileOption(BaseModel):
    collection_id: str
    file_name: str
    title: str
    flagged: bool = False  # marked as a reference framework in Sources
    folder_path: List[str] = []


class FolderOption(BaseModel):
    folder_id: Optional[str] = None  # None: documents that are in no folder
    name: str
    path: List[str] = []
    document_count: int = 0
    collection_ids: List[str] = []  # every document in it and its subfolders
    suggested: bool = False


class SetupSuggestion(BaseModel):
    rule_file: Optional[RuleFileOption] = None
    rule_file_why: Optional[str] = None
    rule_files: List[RuleFileOption] = []  # what "Use another file" offers, rule files first
    folders: List[FolderOption] = []
    folders_why: Optional[str] = None
    suggested_by: str = "guess"  # "ai" | "guess" (the AI could not be reached)


class TableMapping(BaseModel):
    """Which sheet, header row and columns (letters) of a spreadsheet hold the requirements."""
    sheet: str = Field(..., min_length=1, max_length=200)
    header_row: int = Field(..., ge=1)
    code: Optional[str] = Field(default=None, max_length=3)
    name: str = Field(..., min_length=1, max_length=3)
    applicable: Optional[str] = Field(default=None, max_length=3)


class SetupDraftRequest(BaseModel):
    goal: str = Field(default="", max_length=500)
    collection_id: str = Field(..., min_length=1, max_length=200)
    file_name: Optional[str] = Field(default=None, max_length=500)
    mapping: Optional[TableMapping] = None  # the user's mapping; None: the AI proposes one


class DraftRequirement(BaseModel):
    key: str = Field(..., min_length=1, max_length=200)
    code: Optional[str] = Field(default=None, max_length=100)
    label: str = Field(..., min_length=1, max_length=1000)
    expected_document: Optional[str] = Field(default=None, max_length=500)
    applicable: Optional[bool] = None  # what the rule file says; None when it doesn't
    source: Optional[Dict[str, Any]] = None  # {"label": "SoA · row 12", "sheet", "row"} or {"label", "page"}


class SheetPreview(BaseModel):
    name: str
    row_count: int = 0
    columns: List[str] = []
    rows: List[Dict[str, Any]] = []  # [{"row": 3, "cells": [...]}]


class SetupDraft(BaseModel):
    collection_id: str
    file_name: str
    framework_name: str
    kind: str  # "table" (a spreadsheet, read row by row) | "document" (read by the AI)
    sheets: List[SheetPreview] = []
    mapping: Optional[TableMapping] = None
    mapped_by: Optional[str] = None  # "ai" | "guess" | "user"; None when no mapping was found
    requirements: List[DraftRequirement] = []


class ReusableAnalysis(BaseModel):
    """An analysis whose rule set a new check can reuse."""
    analysis_id: str
    goal: str = ""
    framework_name: str = ""
    reference_collection_ids: List[str] = []
    requirement_count: int = 0
    rule_set_version: Optional[int] = None
    target_folder_ids: List[str] = []
    last_run_id: Optional[str] = None
    last_run_at: Optional[Union[str, datetime]] = None
    last_target_collection_ids: List[str] = []


GapAnalysisRequest.model_rebuild()  # its `requirements` refers to DraftRequirement, defined above


class GapAnalysisPointer(BaseModel):
    """MS-1112: one exact place in a checked document."""
    file_name: str
    collection_id: Optional[str] = None
    kind: str  # "pdf" | "docx" | "xlsx" | "slide" | "file"
    page: Optional[int] = None  # pdf page or slide number
    section: Optional[str] = None  # docx section heading (None: before the first heading)
    section_index: Optional[int] = None  # which heading it is (1 = first; 0 = before any), for repeated titles
    paragraph: Optional[int] = None  # docx paragraph number within its section
    sheet: Optional[str] = None  # xlsx sheet name
    row: Optional[int] = None  # xlsx row number as Excel shows it
    label: str = ""  # how it reads, e.g. "Backup.docx · Section 4. Restore, paragraph 2"


class GapAnalysisFinding(BaseModel):
    """MS-1112: one thing the AI found, or did not find, for a requirement."""
    verdict: str  # "met" | "partial" | "missing"
    text: str
    quote: Optional[str] = None
    location: Optional[GapAnalysisPointer] = None
    suggested_place: Optional[str] = None  # where a missing part should go
    searched: Optional[str] = None  # where the AI looked, for a missing finding
    added_by: Optional[str] = None  # MS-1115: the person who pointed at it (a document the AI missed)


# MS-1115: what was wrong when a person corrects the AI's status.
CORRECTION_KINDS = ("missed_document", "wrong_status", "not_applicable")


class GapAnalysisCorrectionDocument(BaseModel):
    """The document (and section) the AI missed, as a person points at it."""
    collection_id: str = Field(..., min_length=1, max_length=200)
    file_name: str = Field(..., min_length=1, max_length=500)
    section: Optional[str] = Field(default=None, max_length=200)


class GapAnalysisCorrectionRequest(BaseModel):
    kind: str  # one of CORRECTION_KINDS
    status: str  # the right status: done | incomplete | missing | not_applicable
    reason: str = Field(..., min_length=1, max_length=500)  # shown to the team and in the export
    document: Optional[GapAnalysisCorrectionDocument] = None  # required for missed_document
    remember: bool = False  # add a direction to the analysis's rule set for next checks

    @field_validator("kind")
    @classmethod
    def _known_kind(cls, v: str) -> str:
        if v not in CORRECTION_KINDS:
            raise ValueError(f"kind must be one of {CORRECTION_KINDS}")
        return v

    @field_validator("reason")
    @classmethod
    def _reason_has_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Enter a short reason")
        return v.strip()


class GapAnalysisCorrection(BaseModel):
    """A person's correction of one item, as stored and returned."""
    kind: str
    status: str
    reason: str
    document: Optional[GapAnalysisPointer] = None  # missed_document: where the proof is
    corrected_by: Optional[str] = None  # user id
    corrected_by_name: Optional[str] = None
    corrected_at: Optional[str] = None
    direction: Optional[str] = None  # the direction "Remember for next checks" added
    carried_from_run_id: Optional[str] = None  # set when an earlier run's correction was kept


# ---------------------------------------------------------------------------
# MS-1116: evidence that a procedure was carried out (services/compliance_evidence.py)
# ---------------------------------------------------------------------------

class GapAnalysisEvidenceOutcome(BaseModel):
    """The status an item's evidence leaves it at, and how far it got."""
    status: str
    needs_total: int = 0
    needs_covered: int = 0
    evidence_count: int = 0
    usable_count: int = 0
    self_declared_count: int = 0


class EvidenceNeed(BaseModel):
    key: str
    title: str
    note: Optional[str] = None
    covered: bool = False
    covered_by: List[str] = []  # evidence ids


class EvidenceCheck(BaseModel):
    key: str  # "filled_in" | "dated" | "reviewer" | "matches"
    result: str  # "yes" | "no" | "unclear"
    note: Optional[str] = None


class AnalysisEvidence(BaseModel):
    evidence_id: str
    kind: str  # "file" | "note"
    source: str  # "sources" | "upload" | "suggested" | "note"
    collection_id: Optional[str] = None
    file_name: Optional[str] = None
    note: Optional[str] = None
    record_location: Optional[str] = None  # a note: where the original record is kept
    verdict: str  # "usable" | "needs_checking" | "not_evidence" | "self_declared"
    checks: List[EvidenceCheck] = []
    covers: List[str] = []  # need keys
    summary: Optional[str] = None
    added_by_name: Optional[str] = None
    created_at: Union[str, datetime] = ""
    # "current" | "changed" (the file changed after it was rated) | "gone" (deleted)
    file_state: str = "current"


class EvidenceSuggestion(BaseModel):
    collection_id: str
    file_name: str
    folder_path: List[str] = []
    record_like: bool = False


class EvidencePage(BaseModel):
    """GET .../items/{item_id}/evidence: what the requirement needs, the
    evidence so far, the status it leaves the item at, and files to add."""
    run_id: str
    item_id: int
    requirement_key: str
    code: Optional[str] = None
    label: str
    status: str  # the status in use (a correction over the evidence over the AI)
    ai_status: str
    corrected: bool = False  # a person's correction decides the status, whatever the evidence
    headline: Optional[str] = None
    explain: Optional[str] = None
    needs: List[EvidenceNeed] = []
    evidence: List[AnalysisEvidence] = []
    outcome: Optional[GapAnalysisEvidenceOutcome] = None
    suggestions: List[EvidenceSuggestion] = []


class EvidenceAddRequest(BaseModel):
    """A file (collection_id + file_name, with where it came from) or a note."""
    kind: Literal["file", "note"]
    source: Optional[Literal["sources", "upload", "suggested"]] = None
    collection_id: Optional[str] = Field(default=None, max_length=200)
    file_name: Optional[str] = Field(default=None, max_length=500)
    note: Optional[str] = Field(default=None, max_length=2000)
    record_location: Optional[str] = Field(default=None, max_length=500)


class RevisionSource(BaseModel):
    """Where a suggestion's facts come from, e.g. "IT meeting notes.pdf, p. 3"."""
    label: str
    file_name: str
    collection_id: Optional[str] = None
    page: Optional[Union[int, str]] = None


class RevisionQuestion(BaseModel):
    """The one fact the AI does not have, with answers found in other documents."""
    text: str
    options: List[str] = []


class RevisionNextHeading(BaseModel):
    text: str
    becomes: Optional[str] = None  # its new typed number once the section goes in, e.g. "6. Records"


class RevisionPreview(BaseModel):
    """The document around a suggestion: the section it is in, the paragraph
    it follows or changes, and for a new section the heading after it."""
    context_heading: Optional[str] = None
    context_text: Optional[str] = None
    anchor_is_heading: bool = False
    next_heading: Optional[RevisionNextHeading] = None


class RevisionSuggestion(BaseModel):
    """MS-1117: one change the AI proposes to the document, with what the user chose."""
    id: str
    kind: str  # "new_section" | "add_sentence" | "replace_sentence"
    required: bool = True  # False: a helpful extra the requirement does not need
    title: str
    why: Optional[str] = None
    heading: Optional[str] = None  # new_section
    old: Optional[str] = None  # replace_sentence: the sentence it replaces
    text: str  # the AI's text; "{{answer}}" marks the blank its question fills
    final_text: str  # what goes into the document now
    source: Optional[RevisionSource] = None
    question: Optional[RevisionQuestion] = None
    answer: Optional[str] = None
    edited_text: Optional[str] = None
    edited_by_name: Optional[str] = None  # the text was edited by this user
    decision: Optional[str] = None  # None (not yet) | "use" | "skip"
    can_use: bool = True  # False while its question is unanswered
    preview: RevisionPreview = RevisionPreview()


class RevisionMark(BaseModel):
    """"<name> is revising · downloaded <date>", until the document changes."""
    by_name: Optional[str] = None
    downloaded_at: Union[str, datetime]


class RevisionPage(BaseModel):
    """GET .../items/{item_id}/revision: the AI's suggestions to complete the
    item's Word document, one step each, and what was chosen so far."""
    run_id: str
    item_id: int
    requirement_key: str
    code: Optional[str] = None
    label: str
    status: str
    headline: Optional[str] = None  # what is missing, from the check
    collection_id: str
    file_name: str
    suggestions: List[RevisionSuggestion] = []
    finished: bool = False  # every suggestion used or skipped
    revising: Optional[RevisionMark] = None


class RevisionChoiceRequest(BaseModel):
    """One choice on a suggestion: answer its question, edit its text, use or skip it."""
    action: Literal["answer", "edit", "use", "skip"]
    value: Optional[str] = Field(default=None, max_length=4000)


class DocumentRef(BaseModel):
    collection_id: str = Field(min_length=1, max_length=100)
    file_name: str = Field(min_length=1, max_length=500)


class NewVersionRequest(BaseModel):
    """MS-1118: a file just uploaded to Sources, offered to the analysis of
    a run, optionally from one of its items."""
    collection_id: str = Field(min_length=1, max_length=100)
    file_name: str = Field(min_length=1, max_length=500)
    item_id: Optional[int] = None


class NewVersionConfirmRequest(NewVersionRequest):
    replaces: Optional[DocumentRef] = None  # None: a different document, nothing replaced


class NewVersionDocument(BaseModel):
    collection_id: str
    file_name: str
    label: str
    revision: Optional[str] = None


class NewVersionSignOff(BaseModel):
    state: str  # "signed" | "not_signed" | "no_block"
    approved_by: Optional[str] = None
    approved_on: Optional[str] = None


class NewVersionRequirement(BaseModel):
    item_id: Optional[int] = None
    requirement_key: str
    code: Optional[str] = None
    label: str
    status: str


class NewVersionPage(BaseModel):
    """POST .../new-version/recognise: what the AI read in the uploaded
    document, the document of the analysis it replaces (if it found one),
    and what would be rechecked."""
    run_id: str  # the analysis's latest run, which the recheck starts from
    collection_id: str
    file_name: str
    title: str
    number: Optional[str] = None
    revision: Optional[str] = None
    sign_off: NewVersionSignOff
    read: bool = True  # False: the AI couldn't read it; the user picks the document
    match: Optional[NewVersionDocument] = None
    newer: Optional[bool] = None  # the revision is higher than the match's; None: can't tell
    documents: List[NewVersionDocument] = []  # the analysis's documents, to pick from
    rechecks: List[NewVersionRequirement] = []  # what confirming `match` would recheck
    from_item: Optional[NewVersionRequirement] = None
    missing_item: bool = False  # uploaded for a Missing item: no replace question


class GapAnalysisNextStep(BaseModel):
    action: str  # "upload_document" | "revise_document" | "add_evidence" | "decide_status" | "upload_signed"
    explain: Optional[str] = None


class GapAnalysisItem(BaseModel):
    label: str  # control/klausul name (Skill 1) or option name (Skill 2)
    # "done" | "incomplete" | "missing" | "needs_decision" | "not_applicable" | "not_checked"
    # (MS-1112; runs stored before it are mapped from met / partial / not_met / unknown)
    status: str
    evidence: Optional[str] = None
    source_citation: Optional[str] = None
    recommendation: Optional[str] = None
    target_collection_id: Optional[str] = None  # the collection of the item's first pointer
    requirement_key: Optional[str] = None  # stable across runs of one analysis; None on pre-MS-1112 runs
    code: Optional[str] = None  # e.g. "A.8.13"
    reason: Optional[str] = None  # one sentence
    summary: Optional[str] = None  # what is missing / why it is done
    next_step: Optional[GapAnalysisNextStep] = None
    findings: List[GapAnalysisFinding] = []
    searched: Optional[Dict[str, Any]] = None  # {"folders": [names], "document_count": n}, missing items only
    trend: Optional[str] = None  # "improved" | "worse" | "unchanged" vs the previous run; None on a first run
    answered: bool = True  # False: the AI gave no answer for it in this run (no findings, no trend)
    # MS-1115: `status` is the corrected one when a person corrected the item;
    # `ai_status` is always the AI's own. `item_id` addresses it for a correction.
    item_id: Optional[int] = None
    ai_status: Optional[str] = None
    correction: Optional[GapAnalysisCorrection] = None
    evidence_outcome: Optional[GapAnalysisEvidenceOutcome] = None  # MS-1116
    # MS-1117: "Complete with AI" is offered (Incomplete, its document a .docx),
    # and who downloaded the document to revise it, while it is unchanged.
    can_complete: bool = False
    revising: Optional[RevisionMark] = None
    # MS-1118: "not_signed" when a new version made it Done but its approval block is empty.
    sign_off: Optional[str] = None


class GapAnalysisRun(BaseModel):
    run_id: str
    skill_id: str
    framework_name: str
    # MS-1239: the name the user gave this run; None shows the goal, else framework_name.
    name: Optional[str] = None
    reference_collection_ids: List[str]
    target_collection_ids: List[str] = []
    scenario_input: Optional[str] = None
    status: str = "completed"
    created_at: Union[str, datetime] = ""
    # collection_id -> name for this run's own collections (MS-916): an admin opening
    # a member's run can't name them from their own collection list.
    collection_labels: Dict[str, str] = {}
    # MS-1112: the analysis this run belongs to (None on runs stored before it).
    analysis_id: Optional[str] = None
    goal: Optional[str] = None
    rule_set_version: Optional[int] = None
    target_folder_ids: List[str] = []
    searched: Optional[Dict[str, Any]] = None  # {"folders": [names], "document_count": n}
    previous_run_id: Optional[str] = None  # the run the trends compare against
    previous_run_at: Optional[Union[str, datetime]] = None
    # MS-1118: the analysis's newest run, and on a run made by uploading a new
    # version: {"document", "replaced", "sign_off", "rechecked": [...]}.
    latest_run_id: Optional[str] = None
    recheck: Optional[Dict[str, Any]] = None


class GapAnalysisRunListItem(GapAnalysisRun):
    """A run in the history list (MS-916): its result counts per status, so the
    list needs no detail call per run, and for an admin who ran it."""
    summary: Dict[str, int] = {}
    not_checked: int = 0
    run_by: Optional[str] = None  # owner's email; admins only, since only they see others' runs


class GapAnalysisResponse(BaseModel):
    run: GapAnalysisRun
    items: List[GapAnalysisItem]
    # Counts per status, not_checked excluded (MS-1112):
    # {"done": 60, "incomplete": 18, "missing": 15, "needs_decision": 2, "not_applicable": 1}
    summary: Dict[str, int]
    not_checked: int = 0  # requirements whose kind of document was not selected
    total_requirements: int = 0  # every requirement in the rule set, checked or not
    disclaimer: Optional[str] = None
    # MS-1115: {"checked": items the AI gave a status, "corrected": of those, how many
    # a person changed}: what AI accuracy is measured from.
    ai_accuracy: Dict[str, int] = {}


# ===================== NOTIFICATIONS (MS-1120) =====================
# The bell in the header: what finished, for whoever it concerns.

class Notification(BaseModel):
    notification_id: str
    kind: str  # "analysis_done" | "recheck_done"
    title: str
    body: str
    link: Optional[str] = None  # the page it opens, e.g. /analysis/{run_id}
    payload: Dict[str, Any] = {}
    read: bool = False
    created_at: Union[str, datetime]


class NotificationList(BaseModel):
    items: List[Notification] = []
    unread_count: int = 0


class NotificationReadRequest(BaseModel):
    """Mark notifications read: these ids, or every one that opens this run."""
    notification_ids: List[str] = Field(default_factory=list, max_length=200)
    run_id: Optional[str] = Field(default=None, max_length=100)


# ===================== SKILLS (MS-251) =====================
# A skill is an uploaded instruction file: `instruction` holds the body of the
# .md, the rest is its frontmatter. Who may use it is decided by `scope` alone
# — "personal" is the uploader's own, "team" is an admin's and reaches every
# member that admin created (see storage.list_skills_for_user).

SKILL_SCOPES = ("personal", "team")


def _validate_scope(v: str) -> str:
    if v not in SKILL_SCOPES:
        raise ValueError(f"scope must be one of {SKILL_SCOPES}")
    return v


def _normalize_command(v: str) -> str:
    """Store commands in the one shape the "/" menu matches on, so a skill
    uploaded as "audit" is still reachable as "/audit"."""
    v = v.strip()
    if not v.lstrip("/"):
        raise ValueError("slash_command must not be empty")
    return "/" + v.lstrip("/")


def _require_text(v: str, field: str) -> str:
    if not v or not v.strip():
        raise ValueError(f"{field} must not be empty")
    return v.strip()


class SkillCreate(BaseModel):
    name: str
    slash_command: str
    instruction: str          # body of the uploaded .md
    description: str = ""
    scope: str = "personal"   # "team" is rejected for non-admins in services/skills.py

    @field_validator("scope")
    @classmethod
    def _scope(cls, v: str) -> str:
        return _validate_scope(v)

    @field_validator("slash_command")
    @classmethod
    def _command(cls, v: str) -> str:
        return _normalize_command(v)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        return _require_text(v, "name")

    @field_validator("instruction")
    @classmethod
    def _instruction(cls, v: str) -> str:
        return _require_text(v, "instruction")


class SkillUpdate(BaseModel):
    """Partial update — every field optional, omitted ones are left alone."""
    name: Optional[str] = None
    slash_command: Optional[str] = None
    instruction: Optional[str] = None
    description: Optional[str] = None
    scope: Optional[str] = None

    @field_validator("scope")
    @classmethod
    def _scope(cls, v: Optional[str]) -> Optional[str]:
        return _validate_scope(v) if v is not None else v

    @field_validator("slash_command")
    @classmethod
    def _command(cls, v: Optional[str]) -> Optional[str]:
        return _normalize_command(v) if v is not None else v

    @field_validator("name")
    @classmethod
    def _name(cls, v: Optional[str]) -> Optional[str]:
        return _require_text(v, "name") if v is not None else v

    @field_validator("instruction")
    @classmethod
    def _instruction(cls, v: Optional[str]) -> Optional[str]:
        return _require_text(v, "instruction") if v is not None else v


class SkillResponse(BaseModel):
    skill_id: str
    name: str
    slash_command: str
    description: str = ""
    instruction: str
    scope: str
    owner_id: str
    created_at: Union[str, datetime] = ""
    updated_at: Union[str, datetime] = ""



# ---------------------------------------------------------------------------
# Chat sessions (router/sessions.py)
# ---------------------------------------------------------------------------

class StoredMessage(BaseModel):
    id: str
    role: str          # "user" | "assistant"
    content: str
    model_used: Optional[str] = None
    created_at: str    # ISO

class UpsertSessionRequest(BaseModel):
    session_id: Optional[str] = None   # if None -> create new
    # Optional past creation — omitted, the existing title (auto-derived or
    # since renamed via PUT /sessions/{id}) is left untouched (MS-253).
    title: Optional[str] = None
    messages: List[StoredMessage]
    pdf_collections: Optional[List[str]] = []
    chat_collections: Optional[List[str]] = []

class SessionResponse(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    messages: List[StoredMessage]
    pdf_collections: List[str]
    chat_collections: List[str]
    # MS-237: only meaningful on the paginated GET below. POST (create/
    # update) always returns the full list it was given, so has_more is
    # correctly False there too — nothing more to page in.
    has_more: bool = False
    next_cursor: Optional[str] = None
    # Total user-authored messages in the session (loaded or not) — lets the
    # client draw one navigation marker per question, including ones it
    # hasn't fetched yet.
    total_user_turns: int = 0

class SessionSummary(BaseModel):
    session_id: str
    title: str
    message_count: int
    created_at: str
    updated_at: str
    pdf_collections: List[str]
    chat_collections: List[str]
    # MS-417: set only when `q` matched inside a message and not in the title —
    # a title match is shown by highlighting the title itself. Plain text, so
    # the client can highlight by splitting on the query.
    matched_snippet: Optional[str] = None
    matched_message_id: Optional[str] = None

class SessionQuestion(BaseModel):
    """One entry in the navigation index — a question the user asked, with
    just enough text to recognise it in a list."""
    turn: int          # 1-based, counted from the start of the session
    message_id: str
    preview: str


class SessionQuestionsResponse(BaseModel):
    session_id: str
    total: int         # every question in the session, even beyond the cap below
    questions: List[SessionQuestion]


class RenameSessionRequest(BaseModel):
    title: str


# ---------------------------------------------------------------------------
# Auth (router/auth.py)
# ---------------------------------------------------------------------------

PASSWORD_MAX_BYTES = 72  # bcrypt hard limit

def _validate_password_length(v: str) -> str:
    if len(v.encode("utf-8")) > PASSWORD_MAX_BYTES:
        raise ValueError(f"Password must be at most {PASSWORD_MAX_BYTES} bytes long")
    return v


EMAIL_MAX_LENGTH = 50
NEW_MEMBER_PASSWORD_MIN_LENGTH = 8
NEW_MEMBER_PASSWORD_MAX_LENGTH = 50


def _validate_new_member_email(v: str) -> str:
    if len(v) > EMAIL_MAX_LENGTH:
        raise ValueError(f"Email must be at most {EMAIL_MAX_LENGTH} characters")
    return v


def _validate_new_member_password(v: str) -> str:
    if len(v) < NEW_MEMBER_PASSWORD_MIN_LENGTH:
        raise ValueError(f"Password must be at least {NEW_MEMBER_PASSWORD_MIN_LENGTH} characters")
    if len(v) > NEW_MEMBER_PASSWORD_MAX_LENGTH:
        raise ValueError(f"Password must be at most {NEW_MEMBER_PASSWORD_MAX_LENGTH} characters")
    return _validate_password_length(v)


NAME_MAX_LENGTH = 100


def _validate_name(v: Optional[str]) -> Optional[str]:
    if v is None:
        return v
    v = v.strip()
    if not v:
        raise ValueError("Name cannot be empty")
    if len(v) > NAME_MAX_LENGTH:
        raise ValueError(f"Name must be at most {NAME_MAX_LENGTH} characters")
    return v


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str
    name: Optional[str] = None

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        return _validate_password_length(v)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        return _validate_name(v)

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    email: str
    role: str
    name: Optional[str] = None

class UserRecord(BaseModel):
    user_id: str
    email: str
    role: str
    is_active: bool
    name: Optional[str] = None
    avatar_url: Optional[str] = None

class UpdateProfileRequest(BaseModel):
    name: Optional[str] = None
    avatar_url: Optional[str] = None
    remove_avatar: bool = False  # explicit signal to clear avatar_url — None on avatar_url just means "leave as-is"

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        return _validate_name(v)

    @field_validator("avatar_url")
    @classmethod
    def validate_avatar_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if not v.startswith("data:image/"):
            raise ValueError("Avatar must be an image data URL")
        if len(v) > 500_000:
            raise ValueError("Avatar image is too large")
        return v

class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        return _validate_password_length(v)

class AdminResetRequest(BaseModel):
    user_id: str
    new_password: str

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        return _validate_password_length(v)


class AdminCreateUserRequest(BaseModel):
    email: EmailStr
    password: str
    # MS-402: optional custom token cap; omitted -> the workspace's Default
    # Token Allocation (services/billing/allocation.py::assign_initial_allocation).
    allocated_tokens: Optional[int] = Field(default=None, ge=0)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _validate_new_member_email(v)

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        return _validate_new_member_password(v)


class AdminUserStatusRequest(BaseModel):
    user_id: str
    active: bool


class AdminUpdateUserRequest(BaseModel):
    name: Optional[str] = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        return _validate_name(v) if v is not None else v


class TeamMember(BaseModel):
    user_id: str
    email: str
    role: str
    is_active: bool
    name: Optional[str] = None
    created_at: datetime
    # MS-402: only set on the create response, so the admin UI can land on
    # this member's Token Settings with the value that was actually granted
    # (allocation_clamped = reduced to fit what was left of the pool).
    allocated_tokens: Optional[int] = None
    allocation_clamped: bool = False


class TeamMembersResponse(BaseModel):
    members: list[TeamMember]
    max_sub_users: int


# ---------------------------------------------------------------------------
# Agnostic query (router/agnostic.py, services/agnostic.py)
# ---------------------------------------------------------------------------

class MemoryTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class AgnosticQueryRequest(BaseModel):
    question: str = Field(..., min_length=1)

    # Kept for schema compatibility with HF Space / old clients — ignored locally.
    source: Optional[str] = Field(None)

    # MS-237: which session this question belongs to (currently unused
    # server-side — the client sends `memory` directly instead of us looking
    # it up — kept so the contract already has it once that moves server-side).
    session_id: Optional[str] = None
    # Previous 5 messages so a follow-up like "ringkas semua di atas" has
    # something to resolve against. Re-clamped below regardless of what the
    # client sends.
    memory: Optional[List[MemoryTurn]] = None

    # MS-252: one-shot skill invocation — the uploaded Skill (see
    # router/skills.py) whose `instruction` should shape THIS answer only.
    # Resolved + authorization-checked server-side via
    # storage.get_skill_for_user; an unresolved id is ignored, never an
    # error (the client already cleared its own armed state either way).
    skill_id: Optional[str] = None

    include_pdf_results:  Optional[bool] = True
    # Legacy: queries THIS app's own fixed database (app management data, not
    # a user-connected source). Kept for backward compatibility only.
    include_db_results:   Optional[bool] = False
    include_chat_results: Optional[bool] = False
    include_public_links: Optional[bool] = False
    # Queries the user's own external database connection(s) set up in
    # Sources > Database — the actual "database as a knowledge source" path.
    include_external_db:  Optional[bool] = False
    llm_provider:         Optional[str]  = None
    llm_model:            Optional[str]  = None
    source_mode:          Optional[str]  = None

    # MS-247: opt-in context-compression experiment ("Efficient Mode" /
    # caveman-inspired). Defaults to False so every existing caller is
    # byte-for-byte unaffected — see services/rag/efficient_mode/compressor.py.
    efficient_mode:       Optional[bool] = False

    # Optional collection selectors (defaults to "all")
    pdf_collection_ids:      Optional[List[str]] = None
    chat_collection_ids:     Optional[List[str]] = None
    public_link_ids:         Optional[List[str]] = None
    external_db_connection_ids: Optional[List[str]] = None


class PdfSourceDetail(BaseModel):
    file_name:        str
    collection_id:    str
    page:             Optional[int]   = None
    relevance_score:  Optional[float] = None
    content_preview:  Optional[str]   = None
    file_url:         Optional[str]   = None
    page_url:         Optional[str]   = None
    search_text:      Optional[str]   = None


class GuideFolder(BaseModel):
    path:            List[str]
    file_count:      int
    subfolder_count: int = 0
    owner:           Optional[str] = None   # another user's folder (admins only); None: the asker's own


class GuideImportLink(BaseModel):
    """A public Google Drive link pasted in the chat, offered for import
    through the existing upload-from-urls (the UI calls it with `urls`)."""
    url:        str
    title:      Optional[str] = None   # the project the user was looking for, if any
    file_count: int
    urls:       List[str]


class GuideQuestion(BaseModel):
    options:         List[str]
    allow_free_text: bool = True


class GuideContext(BaseModel):
    label:   str
    value:   str
    options: List[str] = []   # what "Ubah" offers instead (MS-1182); none for the folder


class GuideStep(BaseModel):
    key:     str
    title:   str
    file:    str
    where:   str
    why:     str
    minutes: Optional[int] = None
    origin:  Optional[str] = None
    source:  Optional[PdfSourceDetail] = None
    sources: Optional[List[PdfSourceDetail]] = None


class GuideNotice(BaseModel):
    kind: Literal["missing", "conflict", "old_version"]
    text: str


class Guide(BaseModel):
    """Lens Guide (MS-1179) cards under an answer. Every part is optional and
    filled by its own story: folder/folders/missing_source/import_link by
    MS-1181, question/context by MS-1182, steps/notices by MS-1183. Not saved
    with the message, so the answer text always says the same in words."""
    folder:         Optional[GuideFolder] = None         # one folder matched: confirm it
    folders:        Optional[List[GuideFolder]] = None   # several matched (which one?), or to pick from
    missing_source: Optional[bool] = None                # nothing matched: where are the documents?
    import_link:    Optional[GuideImportLink] = None     # a Drive link pasted in the chat: import it?
    question:       Optional[GuideQuestion] = None
    context:        Optional[List[GuideContext]] = None
    lead:           Optional[str] = None
    steps:          Optional[List[GuideStep]] = None
    notices:        Optional[List[GuideNotice]] = None


class AgnosticQueryResponse(BaseModel):
    answer:               str
    model_used:           str
    pdf_sources:          List[str]
    pdf_sources_detailed: List[PdfSourceDetail]
    db_results:           Dict[str, Any]
    chat_results:         List[Any]
    processing_time:      float
    search_terms:         List[str]
    target_tables:        List[str]
    source_type:          str = "Indexed Collections"
    retrieved_count:      int = 0
    # MS-247: populated only when efficient_mode was requested and the
    # answer actually went through the LLM branch (absent for the
    # system/meta-help/no-source short-circuits above, and for the
    # low-confidence direct-extraction branch, none of which build a
    # prompt/context to measure).
    efficiency:           Optional[Dict[str, Any]] = None
    guide:                Optional[Guide] = None



# ===================== ROUTE RESPONSES (MS-657) =====================
# Bodies these routes already returned as plain dicts, declared so OpenAPI
# documents them and a field that goes missing fails instead of vanishing.

class MessageResponse(BaseModel):
    message: str


class UserActiveResponse(BaseModel):
    status: str
    user_id: str
    active: bool


class UserDeletedResponse(BaseModel):
    status: str
    user_id: str


class CollectionActiveResponse(BaseModel):
    status: str
    collection_id: str
    active: bool


class CollectionFolderResponse(BaseModel):
    status: str
    collection_id: str
    folder_id: Optional[str] = None


class CollectionReferenceFrameworkResponse(BaseModel):
    status: str
    collection_id: str
    is_reference_framework: bool


class StatusMessageResponse(BaseModel):
    status: str
    message: str


class CollectionDeletedResponse(BaseModel):
    status: str
    collection_id: str


class TextLine(BaseModel):
    line_number: int
    content: str


class TextContentResponse(BaseModel):
    collection_id: str
    file_name: str
    total_lines: int
    offset: int
    limit: int
    has_more: bool
    lines: List[TextLine]
    # MS-1112: the line_number the request's anchor (slide, DOCX paragraph or
    # XLSX row) landed on, for the viewer to highlight; None without one.
    target_line: Optional[int] = None


class CollectionFile(BaseModel):
    """created_at comes from the database row; size_bytes/modified_at from disk."""
    file_name: str
    url: str
    created_at: Optional[Union[str, datetime]] = None
    size_bytes: Optional[int] = None
    modified_at: Optional[str] = None


class CollectionFilesResponse(BaseModel):
    collection_id: str
    file_count: int
    files: List[CollectionFile]


class ChatCollectionsResponse(BaseModel):
    collections: List[Dict[str, Any]]
    count: int = 0


class ChatPreviewResponse(BaseModel):
    collection_id: str
    file_name: str
    content_preview: str
    truncated: bool
    max_chars: int


class ChatMessagesResponse(BaseModel):
    """WhatsApp sources fill `messages`; other text sources fill `lines`."""
    collection_id: str
    file_name: str
    offset: int
    limit: int
    subtype: str
    platform: str
    total: int
    has_more: bool
    messages: List[Dict[str, Any]]
    lines: List[TextLine]


class GapAnalysisRenameRequest(BaseModel):
    """MS-1239: a run's new name; framework_name stays the rule file it was checked against."""
    name: str = Field(..., max_length=200)

    @field_validator("name")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("Name cannot be empty")
        return v


class RunRenamedResponse(BaseModel):
    run_id: str
    name: str


class RunDeletedResponse(BaseModel):
    run_id: str
    deleted: bool


class FolderDeletedResponse(BaseModel):
    folder_id: str
    deleted: bool


class SkillDeletedResponse(BaseModel):
    skill_id: str
    deleted: bool


class SessionDeletedResponse(BaseModel):
    status: str
    session_id: str


class ConnectionActiveResponse(BaseModel):
    status: str
    connection_id: str
    active: bool


class ConnectionDeletedResponse(BaseModel):
    status: str
    message: str
    connection_id: str


class PublicLinkActiveResponse(BaseModel):
    status: str
    link_id: str
    active: bool


class PublicLinkDeletedResponse(BaseModel):
    status: str
    message: str
    link_id: str


class AvailableModelsResponse(BaseModel):
    default_provider: str
    default_model: str
    available_models: Dict[str, List[str]]
    usage_hint: str
