# services/collections.py
"""PDF collection management: listing (Supabase DB, then an S3 scan, then
local disk), activating, moving to a folder, flagging as a reference
framework, deleting, serving stored files, the paged text viewer and the
file list. router/collections.py calls these."""

import logging
import os
import shutil
import tempfile
import urllib.parse
from datetime import datetime
from typing import Optional

import httpx
from fastapi import HTTPException
from fastapi.responses import FileResponse, RedirectResponse

from services.storage import supabase as supabase_storage
from config import config
from models import (
    CollectionInfo,
    MoveToFolderRequest,
    SetPdfCollectionActiveRequest,
    SetReferenceFrameworkRequest,
    UserRecord,
)
from services.rag.processor import processor
from services.ingest.documents import (
    DOCUMENT_EXTRACTORS,
    CONTENT_TYPE_BY_EXT,
    INLINE_VIEWABLE_EXTS,
    content_disposition,
    extract_docx_blocks,
    extract_text_from_txt,
    extract_xlsx_blocks,
    pptx_preview_lines,
)

logger = logging.getLogger(__name__)


def _can_access(row: Optional[dict], user: UserRecord) -> bool:
    """Admins can access everything; everyone else only their own collection."""
    if user.role == "admin":
        return True
    if not row:
        return False
    return row.get("owner_id") == user.user_id


async def list_collections(user: UserRecord):
    try:
        # ── Try Supabase DB first ──────────────────────────────────────────
        # has_database() (DATABASE_URL), not is_enabled() (S3 creds) — this
        # branch only ever does Postgres reads; gating it on S3 config meant
        # a deployment with DATABASE_URL set but no S3 creds would silently
        # skip the DB and fall through to the local-disk/S3-scan branches
        # below, hiding real rows non-admins own (they get `[]` outright).
        if supabase_storage.has_database():
            rows = supabase_storage.list_collections()
            if rows:  # non-empty DB result → use it
                visible_rows = [row for row in rows if _can_access(row, user)]
                # A document a new version replaced in an analysis (MS-1118) says so: only
                # when every file of it was replaced, as one row stands for the whole upload.
                versions = supabase_storage.replaced_documents([r["collection_id"] for r in visible_rows])
                replaced = {}
                for row in visible_rows:
                    names = row.get("file_names") or []
                    newer = [versions[(row["collection_id"], n)]["file_name"] for n in names if (row["collection_id"], n) in versions]
                    if names and len(newer) == len(names):
                        replaced[row["collection_id"]] = ", ".join(dict.fromkeys(newer))
                result = [
                    CollectionInfo(
                        collection_id=row["collection_id"],
                        document_count=len(row.get("file_names") or []),
                        created_at=row.get("created_at", ""),
                        file_names=row.get("file_names") or [],
                        title=row.get("title") or None,
                        status=row.get("status") or "active",
                        owner_id=row.get("owner_id"),
                        folder_id=row.get("folder_id"),
                        is_reference_framework=row.get("is_reference_framework", False),
                        replaced_by=replaced.get(row["collection_id"]),
                    )
                    for row in visible_rows
                ]
                logger.info("Listed %d/%d collections from Supabase DB for user %s",
                            len(result), len(rows), user.user_id)
                return result

            if user.role != "admin":
                return []

            # DB empty → scan S3 to find orphaned collections (admin-only,
            # since these predate ownership tracking and can't be attributed).
            s3_cols = supabase_storage.list_collections_from_s3()
            if s3_cols:
                logger.info("DB empty; found %d collections via S3 scan — auto-registering", len(s3_cols))
                result = []
                for col in s3_cols:
                    cid = col["collection_id"]
                    fnames = col["file_names"]
                    # Auto-register so next call hits DB
                    supabase_storage.register_collection(cid, fnames, len(fnames), owner_id=user.user_id)
                    result.append(CollectionInfo(
                        collection_id=cid,
                        document_count=len(fnames),
                        created_at=col.get("created_at", ""),
                        file_names=fnames,
                        title=col.get("title") or None,
                        owner_id=user.user_id,
                    ))
                return result

        if user.role != "admin":
            return []

        # ── Local disk fallback (admin-only — no owner metadata) ───────────
        collections = []
        if not os.path.exists(config.index_folder):
            return collections

        for entry in os.listdir(config.index_folder):
            entry_path = os.path.join(config.index_folder, entry)
            if os.path.isdir(entry_path):
                index_file = os.path.join(entry_path, "index.faiss")
                if os.path.exists(index_file):
                    created_at = datetime.fromtimestamp(
                        os.path.getmtime(index_file)
                    ).isoformat()
                    upload_path = os.path.join(config.upload_folder, entry)
                    file_names = []
                    if os.path.exists(upload_path):
                        file_names = [
                            f for f in os.listdir(upload_path)
                            if os.path.splitext(f)[1].lower() in DOCUMENT_EXTRACTORS
                        ]
                    collections.append(CollectionInfo(
                        collection_id=entry,
                        document_count=len(file_names) or 1,
                        created_at=created_at,
                        file_names=file_names,
                        title=None,
                    ))

        logger.info("Listed %d collections from local disk", len(collections))
        return collections

    except Exception as e:
        logger.exception("Failed to list collections: %s", e)
        raise HTTPException(status_code=500, detail="Failed to list collections") from e


async def set_collection_active(body: SetPdfCollectionActiveRequest, user: UserRecord):
    if not supabase_storage.is_enabled() and not supabase_storage.has_database():
        raise HTTPException(status_code=503, detail="Database unavailable")
    row = supabase_storage.get_collection(body.collection_id)
    if not row:
        raise HTTPException(status_code=404, detail="Collection not found")
    if not _can_access(row, user):
        raise HTTPException(status_code=403, detail="Not allowed to modify this collection")
    updated = supabase_storage.set_collection_status(body.collection_id, body.active)
    if not updated:
        raise HTTPException(status_code=404, detail="Collection not found")
    return {"status": "success", "collection_id": body.collection_id, "active": body.active}


async def move_to_folder(body: MoveToFolderRequest, user: UserRecord):
    row = supabase_storage.get_collection(body.collection_id)
    if not row:
        raise HTTPException(status_code=404, detail="Collection not found")
    if not _can_access(row, user):
        raise HTTPException(status_code=403, detail="Not allowed to modify this collection")

    if body.folder_id:
        folder = supabase_storage.get_folder(body.folder_id)
        if not folder or (user.role != "admin" and folder.get("owner_id") != user.user_id):
            raise HTTPException(status_code=404, detail="Folder not found")

    ok = supabase_storage.set_collection_folder(body.collection_id, body.folder_id)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to move file")
    return {"status": "success", "collection_id": body.collection_id, "folder_id": body.folder_id}


async def set_reference_framework(body: SetReferenceFrameworkRequest, user: UserRecord):
    if not supabase_storage.has_database():
        raise HTTPException(status_code=503, detail="Database unavailable")
    row = supabase_storage.get_collection(body.collection_id)
    if not row:
        raise HTTPException(status_code=404, detail="Collection not found")
    if not _can_access(row, user):
        raise HTTPException(status_code=403, detail="Not allowed to modify this collection")
    if not supabase_storage.set_collection_reference_framework(body.collection_id, body.is_reference_framework):
        raise HTTPException(status_code=500, detail="Failed to update reference framework")
    return {
        "status": "success",
        "collection_id": body.collection_id,
        "is_reference_framework": body.is_reference_framework,
    }


async def delete_collection(collection_id: str, user: UserRecord):
    try:
        if supabase_storage.is_enabled() or supabase_storage.has_database():
            row = supabase_storage.get_collection(collection_id)
            if row and not _can_access(row, user):
                raise HTTPException(status_code=403, detail="Not allowed to delete this collection")
            if not row and user.role != "admin":
                # No ownership metadata (e.g. local-disk-only collection) —
                # only admins may delete collections that can't be attributed.
                raise HTTPException(status_code=403, detail="Not allowed to delete this collection")

        deleted = False

        # ── Supabase delete ────────────────────────────────────────────────
        # has_database(), not is_enabled() — delete_collection_from_db is a
        # Postgres DELETE that handles the S3-cleanup step internally on its
        # own (skipping it gracefully when S3 isn't configured), so gating
        # this call on S3 creds meant the DB row could survive a "delete".
        if supabase_storage.has_database():
            ok = supabase_storage.delete_collection_from_db(collection_id)
            if ok:
                deleted = True
                logger.info("Deleted collection from Supabase: %s", collection_id)

        # ── Local disk delete ──────────────────────────────────────────────
        index_path = os.path.join(config.index_folder, collection_id)
        if os.path.exists(index_path):
            shutil.rmtree(index_path)
            deleted = True

        upload_dir = os.path.join(config.upload_folder, collection_id)
        if os.path.exists(upload_dir):
            shutil.rmtree(upload_dir)
            deleted = True

        if not deleted:
            raise HTTPException(status_code=404, detail="Collection not found")

        processor.invalidate_cache(collection_id)
        return {"status": "success", "message": "Collection deleted"}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to delete collection: %s", e)
        raise HTTPException(status_code=500, detail="Failed to delete collection") from e


async def serve_file(collection_id: str, file_name: str, user: UserRecord):
    try:
        decoded_file_name = urllib.parse.unquote(file_name)

        # Security: prevent path traversal
        if ".." in decoded_file_name or decoded_file_name.startswith("/"):
            raise HTTPException(status_code=400, detail="Invalid file name")

        row = supabase_storage.get_collection(collection_id)
        if not _can_access(row, user):
            raise HTTPException(status_code=403, detail="Not allowed to access this collection")

        # How this file should reach the browser. Derived up here, before the
        # storage branches, so the signed-URL path and the local-disk path
        # can't drift apart on content type or on inline-vs-download, which
        # they used to, and only the disk path even checked the extension.
        ext = os.path.splitext(decoded_file_name)[1].lower()
        if ext not in DOCUMENT_EXTRACTORS:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        media_type = CONTENT_TYPE_BY_EXT.get(ext, "application/octet-stream")
        disposition_type = "inline" if ext in INLINE_VIEWABLE_EXTS else "attachment"

        # ── Try Supabase signed URL first ──────────────────────────────────
        if supabase_storage.is_enabled():
            signed_url = supabase_storage.get_pdf_signed_url(
                collection_id,
                decoded_file_name,
                content_type=media_type,
                content_disposition=content_disposition(
                    disposition_type, decoded_file_name
                ),
            )
            if signed_url:
                logger.info("Redirecting %s via Supabase signed URL (%s, %s): %s/%s",
                            ext, media_type, disposition_type,
                            collection_id, decoded_file_name)
                return RedirectResponse(url=signed_url)

        # ── Local disk fallback ────────────────────────────────────────────
        upload_folder_abs = os.path.abspath(config.upload_folder)
        file_path = os.path.join(upload_folder_abs, collection_id, decoded_file_name)

        if not os.path.exists(file_path):
            collection_path = os.path.join(config.upload_folder, collection_id)
            if not os.path.exists(collection_path):
                raise HTTPException(
                    status_code=404,
                    detail=f"Collection '{collection_id}' not found"
                )
            try:
                available = os.listdir(collection_path)
            except OSError:
                available = []
            raise HTTPException(
                status_code=404,
                detail=(
                    f"File '{decoded_file_name}' not found. "
                    f"Available: {', '.join(available) or 'none'}"
                ),
            )

        logger.info("Serving file from local disk (%s, %s): %s",
                    media_type, disposition_type, file_path)
        # content_disposition_type rather than a hand-written header: Starlette
        # then RFC 5987-encodes the filename itself. Formatting the header by
        # hand instead threw UnicodeEncodeError (a 500) on any name outside
        # latin-1, since header values go out latin-1 encoded.
        return FileResponse(
            path=file_path,
            media_type=media_type,
            filename=decoded_file_name,
            content_disposition_type=disposition_type,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to serve file: %s", e)
        raise HTTPException(status_code=500, detail="Failed to serve file") from e


def _structured_preview_lines(blocks: list, group: str, place: str, heading, ordinal: Optional[str] = None):
    """Lines for a Word or Excel preview, one per paragraph or row, with a
    heading line whenever the section or sheet changes, and the index of each
    block's line keyed (section, paragraph) or (sheet, row) — what a gap
    analysis pointer names (MS-1112). A Word section is also keyed by its
    `ordinal` (section_index), since two sections can share a title; the
    title-only key then names the first of them."""
    lines, anchors, current = [], {}, object()
    for block in blocks:
        group_key = block[ordinal] if ordinal else block[group]
        if group_key != current:
            current = group_key
            if block[group] is not None:
                lines.append(heading(block[group]))
        anchors.setdefault((block[group], block[place]), len(lines))
        if ordinal:
            anchors[(ordinal, block[ordinal], block[place])] = len(lines)
        lines.append(block["text"] if group == "section" else f"Row {block['row']}: {block['text']}")
    return lines, anchors


def _read_preview_lines(path: str, ext: str):
    """(lines, anchor -> line index) for the viewer. A .pptx deck is shown
    slide by slide, anchored by slide number (MS-910); a .docx paragraph by
    paragraph under its section headings and an .xlsx row by row under its
    sheet names, anchored by (section, paragraph) / (sheet, row) (MS-1112)."""
    if ext == ".pptx":
        return pptx_preview_lines(path)
    if ext == ".docx":
        return _structured_preview_lines(
            extract_docx_blocks(path), "section", "paragraph", lambda s: f"§ {s}", ordinal="section_index"
        )
    if ext == ".xlsx":
        return _structured_preview_lines(extract_xlsx_blocks(path), "sheet", "row", lambda s: f"[Sheet: {s}]")
    extracted = extract_text_from_txt(path)
    return (extracted[0]["text"] if extracted else "").splitlines(), {}


PREVIEW_CONTEXT_LINES = 3


def _preview_anchor(ext: str, slide, section, paragraph, sheet, row, section_index=None):
    if ext == ".pptx":
        return slide
    if ext == ".docx" and paragraph is not None and section_index is not None:
        return ("section_index", section_index, paragraph)
    if ext == ".docx" and paragraph is not None:
        # A pointer stored before section_index existed: the first section with that title.
        return (section or None, paragraph)
    if ext == ".xlsx" and row is not None and sheet:
        return (sheet, row)
    return None


async def get_text_content(collection_id: str, file_name: str, offset: int, limit: int, user: UserRecord,
                           slide: Optional[int] = None, section: Optional[str] = None,
                           paragraph: Optional[int] = None, sheet: Optional[str] = None,
                           row: Optional[int] = None, section_index: Optional[int] = None):
    collection = supabase_storage.get_collection(collection_id)
    if not _can_access(collection, user):
        raise HTTPException(status_code=403, detail="Not allowed to access this collection")

    decoded_file_name = urllib.parse.unquote(file_name)
    if ".." in decoded_file_name or decoded_file_name.startswith("/"):
        raise HTTPException(status_code=400, detail="Invalid file name")
    ext = os.path.splitext(decoded_file_name)[1].lower()
    if ext not in (".txt", ".pptx", ".docx", ".xlsx"):
        raise HTTPException(status_code=400, detail="Not a text file")

    upload_folder_abs = os.path.abspath(config.upload_folder)
    file_path = os.path.join(upload_folder_abs, collection_id, decoded_file_name)

    lines: Optional[list] = None
    anchors: dict = {}
    if os.path.exists(file_path):
        lines, anchors = _read_preview_lines(file_path, ext)
    elif supabase_storage.is_enabled():
        # Ephemeral disk (e.g. HF Space restart): no pdf-side equivalent of
        # download_chat_file exists to restore the file locally, so pull the
        # bytes via the existing signed-URL helper instead, then run them
        # through the same extractor the ingest pipeline uses so encoding
        # handling stays identical either way.
        signed_url = supabase_storage.get_pdf_signed_url(collection_id, decoded_file_name)
        if signed_url:
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.get(signed_url)
                    resp.raise_for_status()
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                    tmp.write(resp.content)
                    tmp_path = tmp.name
                try:
                    lines, anchors = _read_preview_lines(tmp_path, ext)
                finally:
                    os.remove(tmp_path)
            except Exception as exc:
                logger.warning(f"Text content fetch from bucket failed for {collection_id}: {exc}")

    if lines is None:
        raise HTTPException(status_code=404, detail="Text file not found")

    # A slide opens on its own "Slide N" line; a paragraph or row opens a few
    # lines early, so its section heading or neighbours show above it.
    target_line = None
    anchor = _preview_anchor(ext, slide, section, paragraph, sheet, row, section_index)
    if anchor is not None and anchor in anchors:
        target_line = anchors[anchor] + 1
        offset = anchors[anchor] if ext == ".pptx" else max(0, anchors[anchor] - PREVIEW_CONTEXT_LINES)
    total = len(lines)
    page = lines[offset: offset + limit]

    return {
        "collection_id": collection_id,
        "file_name": decoded_file_name,
        "total_lines": total,
        "offset": offset,
        "limit": limit,
        "has_more": offset + limit < total,
        "target_line": target_line,
        "lines": [
            {"line_number": offset + i + 1, "content": line}
            for i, line in enumerate(page)
        ],
    }


async def list_files(collection_id: str, user: UserRecord):
    try:
        db_row = supabase_storage.get_collection(collection_id)
        if not _can_access(db_row, user):
            raise HTTPException(status_code=403, detail="Not allowed to access this collection")

        # ── Try Supabase ───────────────────────────────────────────────────
        # has_database(), not is_enabled() — `row` below is db_row, already
        # fetched from Postgres above; nothing here touches S3.
        if supabase_storage.has_database():
            row = db_row
            if row:
                file_names = row.get("file_names") or []
                files = [
                    {
                        "file_name": fname,
                        "url": f"/api/v1/files/{collection_id}/{urllib.parse.quote(fname)}",
                        "created_at": row.get("created_at", ""),
                    }
                    for fname in file_names
                ]
                return {
                    "collection_id": collection_id,
                    "file_count": len(files),
                    "files": files,
                }

        # ── Local disk fallback ────────────────────────────────────────────
        upload_dir = os.path.join(config.upload_folder, collection_id)
        if not os.path.exists(upload_dir):
            raise HTTPException(status_code=404, detail="Collection not found")

        files = []
        for fname in os.listdir(upload_dir):
            if os.path.splitext(fname)[1].lower() in DOCUMENT_EXTRACTORS:
                fp = os.path.join(upload_dir, fname)
                stat = os.stat(fp)
                files.append({
                    "file_name": fname,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "url": f"/api/v1/files/{collection_id}/{urllib.parse.quote(fname)}",
                })

        return {
            "collection_id": collection_id,
            "file_count": len(files),
            "files": files,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to list files: %s", e)
        raise HTTPException(status_code=500, detail="Failed to list files") from e
