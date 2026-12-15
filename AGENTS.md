# Scope
FastAPI backend for DocuLens (hybrid BM25+FAISS RAG). Routers live in `router/`, one file per domain, all mounted under `/api/v1` in `main.py`.

A router file only holds routes: read the request, call a function in `services/<domain>` (e.g. `services/billing/`), return the response. Rules, SQL and outside calls (Stripe, ...) go in `services/`, never in `router/` and never as new top-level modules in the repo root. Table creation lives in `schema/<domain>.py` and runs once at startup. Get database connections only from `db.get_conn()`.

Layout — the repo root holds only `main.py`, `config.py`, `models.py` and `db.py`:

```
router/              routes only, one file per domain
schema/              table creation, run once at startup
services/<domain>.py one module per API domain (auth, sessions, upload, chat, collections, telegram, ...)
services/billing/    plans, quotas, ledger, allocation, Stripe payments
services/rag/        the RAG engine: processor.py composes one mixin per concern (routing, indexes,
                     document/chat/public-link/structured-data search, hybrid, answer, llm, gap_check);
                     conversation/, efficient_mode/, index_cache.py (memory cap for loaded indexes)
services/storage/    supabase.py (Storage + collection/folder/skill/run rows), limits.py, app_db.py
services/ingest/     documents.py (text extractors, indexing), chat_parser.py, chat_ingest.py, progress.py
services/security/   ssrf_guard.py, telegram_crypto.py
services/word/       tracked_changes.py: AI-suggested text written into a user's .docx as real
                     tracked changes (MS-1113 spike; findings in docs/ms-1113-tracked-changes.md)
services/lens_guide/ Lens Guide (MS-1179): scope.py (documents and folders a user may open, with folder paths),
                     match.py (which folders a name refers to), reply.py (find_folder replies and cards),
                     drive_import.py (a Drive link pasted in chat, offered for the existing import),
                     answer.py (MS-1183: source-bound guidance and related passages),
                     continuation.py (MS-1183: reading progress from conversation text),
                     clarify.py (MS-1182: the server-led context questions, role then part, read from the folder's documents)
tests/               run from the repo root: python -m unittest discover -s tests -t .
scripts/  migrations/
```

# Route Convention
Every domain gets exactly ONE base path — list/create/delete/activate/upload/etc. are sub-paths under that one prefix, not scattered across different prefixes:

```
/api/v1/pdf-collections            GET (list) — router/collections.py
/api/v1/pdf-collections/{id}       DELETE     — router/collections.py
/api/v1/pdf-collections/activate   POST       — router/collections.py
/api/v1/pdf-collections/upload             POST — router/upload.py
/api/v1/pdf-collections/upload-from-url    POST — router/upload.py
/api/v1/pdf-collections/upload-from-urls   POST — router/upload.py
/api/v1/pdf-collections/drive/folder-items POST — router/upload.py

/api/v1/chat-collections            GET/DELETE/upload/activate/preview — router/chat.py

/api/v1/payments/storage/usage     GET (workspace storage used vs plan limit, plus per-file and per-upload
                                     limits) — router/payment.py. Limits live in PLAN_QUOTAS; enforcement is in
                                     services/storage/limits.py, called from services/upload.py and services/chat.py.

/api/v1/database-connections        GET/POST (list/create)
/api/v1/database-connections/{id}/tables  GET
/api/v1/database-connections/activate     POST
/api/v1/database-connections/{id}         DELETE
                                     — router/database_connections.py

/api/v1/telegram-connections        GET (list) + connect/start, connect/verify,
                                     connect/qr/start, connect/qr/status, connect/qr/cancel,
                                     {id}/dialogs, {id}/sync, activate, {id} DELETE,
                                     {id}/chats/{dialog_id} DELETE (remove one synced chat)
                                     + PATCH (history range)
                                     — router/telegram.py

/api/v1/public-links                GET/POST (list/create) + activate, {id}/sync, {id} DELETE
                                     — router/public_links.py. Each link is indexed once, in the
                                     background (MS-907); its index lives in Supabase Storage under
                                     pdf-indices/public-links/{id}/{version}/.

/api/v1/analysis/gap-analysis       POST (run) + /runs GET
                                     — router/compliance.py. Since MS-1112 every run belongs to an
                                     analysis (tables analyses + analysis_rule_sets: goal, target
                                     folders, versioned requirement list with stable keys); items have
                                     five statuses plus not_checked, findings with structured pointers
                                     and a trend vs the previous run (rules in services/rag/gap_locations.py).
                                     {run_id}/items/{item_id}/correction PUT/DELETE: a person corrects
                                     the AI's status or undoes it (MS-1115); kept on later runs unless a
                                     document it relied on changed (rules in services/compliance_corrections.py).
                                     setup/suggest POST, setup/draft POST, analyses GET (MS-1114): starting
                                     an analysis from one sentence: the AI suggests the rule file and folders,
                                     drafts the requirement list (spreadsheets read row by row,
                                     services/ingest/requirement_table.py), and a run may carry the approved
                                     list as rule set version 1 (services/analysis_setup.py).
                                     {run_id}/items/{item_id}/evidence GET/POST, .../evidence/{evidence_id}
                                     DELETE (MS-1116): proof a procedure was carried out, kept per requirement
                                     of the analysis: the AI rates each file, a note is self-declared, and the
                                     item's status follows (rules in services/compliance_evidence.py).
                                     {run_id}/items/{item_id}/revision GET, .../revision/suggestions/{suggestion_id}
                                     PUT, .../revision/restart POST, .../revision/download GET (MS-1117): "Complete
                                     with AI" for an Incomplete item whose document is a .docx: the AI writes up to
                                     four suggestions, the user answers, edits, uses or skips each, and the download
                                     is the original with the used ones as tracked changes; kept per requirement of
                                     the analysis until the file changes (rules in services/compliance_revision.py,
                                     writer in services/word/tracked_changes.py).
                                     {run_id}/export GET ?format=markdown|pdf|xlsx: xlsx (MS-1119) is "Download for
                                     auditor", one row per requirement with the status in use, the AI's status and
                                     correction reason, document + location, evidence and notes, plus an About sheet
                                     (rules in services/compliance_export.py).
                                     {run_id}/new-version/recognise POST, {run_id}/new-version POST (MS-1118): a
                                     revised document uploaded to Sources is read by the AI (title, number, revision,
                                     approval block) and, once the user confirms which document it replaces, only the
                                     requirements that use it are rechecked, as a new run; the old file stays in
                                     Sources switched off, history in document_versions (rules in
                                     services/compliance_new_version.py).

/api/v1/notifications               GET (the user's latest 20 + unread count), read POST (by ids, or every one
                                     opening a run_id), read-all POST, stream GET (server-sent events: "ready",
                                     then each new notification) — router/notifications.py (MS-1120). The header
                                     bell; analysis_done / recheck_done are written when a check or a new-version
                                     recheck finishes (services/compliance.py → services/notifications.py).

/api/v1/auth                        register/login/me/change-password/admin/...
                                     — router/auth.py
```

**Do not** register a new endpoint for one of these domains under a different prefix (e.g. don't add `POST /pdf-collection/foo` — it goes under `/api/v1/pdf-collections/foo`). This was cleaned up FROM exactly that (plural/singular mismatches, unrelated prefixes like `pdf-collection` vs `collection` vs bare `/upload`) — keep it consolidated.

The one intentional exception: `GET /files/{collection_id}/{file_name}` and `GET /collection/{collection_id}/files` in `router/collections.py` stay on their own path — they're referenced as literal URL strings returned to the client (file download links), not called by name from the frontend's endpoint enum, so renaming them has no cleanup benefit and only risks breaking existing links.

# Two Backends Must Stay Identical
This repo (`pdf-reader`, local dev backend) is the source; `hf-doculens-api` (deployed HF Space) is a mirror of it. **Change code here, never in `hf-doculens-api` directly.** Once a push to `main` passes the tests, `.github/workflows/mirror-to-hf.yml` copies it into the Space and redeploys it. To sync by hand (e.g. from a branch), run `python scripts/sync_hf.py --write` to copy it over and `python scripts/sync_hf.py --check` to confirm they match (it exits 1 on any difference). Every file git tracks here is mirrored except the ones listed in `SOURCE_ONLY` in that script (notebooks, docs, sample data, `perf/`), so `git add` a new module before syncing. Verify both with `python -c "import main"` and the tests in `tests/` (`python -m unittest discover -s tests -t .` from the repo root).

# Frontend Contract
`chat-ui` (Next.js) is the only consumer of this API. Its `services/endpoint.ts` is the single source of truth for every path this backend must serve — one entry per domain, matching the prefixes above. If you rename a route here, update `endpoint.ts` in `chat-ui` in the same change (and vice versa) — the two must never drift apart, since there's no separate API contract/OpenAPI doc to catch a mismatch.
