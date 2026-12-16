"""
services/storage/supabase.py
----------
Supabase Storage wrapper using the S3-compatible API (boto3).

Credentials (set in .env / HF Space secrets):
  SUPABASE_S3_ACCESS_KEY_ID  -- S3 Access Key ID (Supabase Storage -> S3 Access Keys)
  SUPABASE_S3_SECRET_KEY     -- S3 Secret Access Key
  SUPABASE_S3_ENDPOINT       -- e.g. https://<ref>.storage.supabase.co/storage/v1/s3
  SUPABASE_S3_REGION         -- e.g. ap-southeast-1

DATABASE_URL is used for the metadata table `collections` (kind='pdf'|'chat',
unified in MS-274 — see schema/storage.py). Auto-migration creates
it, plus a one-time idempotent backfill from the legacy pdf_collections /
chat_collections tables, at application startup (schema.py).

Buckets (create once in Supabase Dashboard -> Storage):
  pdf-uploads    raw PDF files
  pdf-indices    FAISS index files for PDFs
  chat-uploads   raw chat TXT files
  chat-indices   FAISS index files + metadata.json for chats
"""

import json
import psycopg2.errors
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple
import db
from config import config
from services.ingest.documents import DOCUMENT_EXTRACTORS, CONTENT_TYPE_BY_EXT

logger = logging.getLogger(__name__)

_UPLOADS_BUCKET      = "pdf-uploads"
_INDICES_BUCKET      = "pdf-indices"
_CHAT_UPLOADS_BUCKET = "chat-uploads"
_CHAT_INDICES_BUCKET = "chat-indices"
# MS-907: public-link indexes share the pdf-indices bucket under this prefix,
# one folder per link and per index version. A bucket scan for collections
# must skip it, or it would read as a collection named "public-links".
PUBLIC_LINK_INDEX_PREFIX = "public-links"


def _collection_prefixes(resp) -> List[str]:
    """Top-level folders of a pdf-indices listing that are collections."""
    ids = [p["Prefix"].rstrip("/") for p in resp.get("CommonPrefixes", [])]
    return [cid for cid in ids if cid != PUBLIC_LINK_INDEX_PREFIX]


def _database_url() -> Optional[str]:
    url = os.getenv("DATABASE_URL") or getattr(config, "database_url", None)
    if not url:
        return None
    if "sslmode=" not in url:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}sslmode=require"
    return url


def _s3_settings() -> tuple[Optional[str], Optional[str], Optional[str], str]:
    access_key = os.getenv("SUPABASE_S3_ACCESS_KEY_ID") or getattr(config, "supabase_s3_access_key_id", None)
    secret_key = os.getenv("SUPABASE_S3_SECRET_KEY") or getattr(config, "supabase_s3_secret_key", None)
    endpoint = os.getenv("SUPABASE_S3_ENDPOINT") or getattr(config, "supabase_s3_endpoint", None)
    region = os.getenv("SUPABASE_S3_REGION") or getattr(config, "supabase_s3_region", "ap-southeast-1")
    return access_key, secret_key, endpoint, region


# ---------------------------------------------------------------------------
# Auto-migration
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# S3 client
# ---------------------------------------------------------------------------

def _s3_client():
    """Return a boto3 S3 client pointed at Supabase Storage, or None."""
    access_key, secret_key, endpoint, region = _s3_settings()
    if not (access_key and secret_key and endpoint):
        return None
    try:
        import boto3
        from botocore.config import Config
        return boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            config=Config(signature_version="s3v4"),
        )
    except ImportError:
        logger.warning("boto3 not installed -- storage features disabled")
        return None
    except Exception as e:
        logger.warning("S3 client init failed: %s", e)
        return None


def is_enabled() -> bool:
    """True if S3 credentials are present."""
    access_key, secret_key, endpoint, _ = _s3_settings()
    return bool(access_key and secret_key and endpoint)


def list_collection_ids_from_s3() -> List[str]:
    """List collection IDs by scanning the pdf-indices bucket (top-level prefixes)."""
    s3 = _s3_client()
    if not s3:
        return []
    try:
        resp = s3.list_objects_v2(Bucket=_INDICES_BUCKET, Delimiter="/")
        ids = _collection_prefixes(resp)
        logger.info("list_collection_ids_from_s3: found %d collections", len(ids))
        return ids
    except Exception as e:
        logger.warning("list_collection_ids_from_s3 failed: %s", e)
        return []


def list_collections_from_s3() -> List[Dict[str, Any]]:
    """Scan pdf-indices for collection IDs, then pdf-uploads for file names.
    Returns list of dicts: {collection_id, file_names, chunk_count, created_at}
    """
    s3 = _s3_client()
    if not s3:
        return []
    try:
        # Get collection IDs from indices bucket
        resp = s3.list_objects_v2(Bucket=_INDICES_BUCKET, Delimiter="/")
        collection_ids = _collection_prefixes(resp)
    except Exception as e:
        logger.warning("list_collections_from_s3 (indices scan) failed: %s", e)
        return []

    results = []
    for cid in collection_ids:
        file_names = []
        created_at = ""
        try:
            upload_resp = s3.list_objects_v2(Bucket=_UPLOADS_BUCKET, Prefix=f"{cid}/")
            for obj in upload_resp.get("Contents", []):
                key = obj["Key"]
                fname = key.split("/", 1)[-1]
                if fname and os.path.splitext(fname)[1].lower() in DOCUMENT_EXTRACTORS:
                    file_names.append(fname)
                    if not created_at:
                        created_at = obj.get("LastModified", "")  # datetime or str
                        if hasattr(created_at, "isoformat"):
                            created_at = created_at.isoformat()
        except Exception as e:
            logger.warning("list_collections_from_s3 (uploads scan %s) failed: %s", cid, e)
        results.append({
            "collection_id": cid,
            "file_names": file_names,
            "chunk_count": len(file_names),
            "created_at": created_at,
        })

    logger.info("list_collections_from_s3: found %d collections", len(results))
    return results


def list_chat_collection_ids_from_s3() -> List[str]:
    """List chat collection IDs by scanning the chat-indices bucket (top-level prefixes)."""
    s3 = _s3_client()
    if not s3:
        return []
    try:
        resp = s3.list_objects_v2(Bucket=_CHAT_INDICES_BUCKET, Delimiter="/")
        prefixes = resp.get("CommonPrefixes", [])
        ids = [p["Prefix"].rstrip("/") for p in prefixes]
        logger.info("list_chat_collection_ids_from_s3: found %d collections", len(ids))
        return ids
    except Exception as e:
        logger.warning("list_chat_collection_ids_from_s3 failed: %s", e)
        return []


def has_database() -> bool:
    return bool(_database_url())


# ---------------------------------------------------------------------------
# psycopg2 connection
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# PDF uploads & indices
# ---------------------------------------------------------------------------

def upload_pdf(collection_id: str, file_path: str, filename: str) -> Optional[str]:
    """Upload a raw document (PDF, DOCX, CSV, XLSX, TXT — name kept for
    backward compatibility) to the pdf-uploads bucket. Returns S3 key or None."""
    s3 = _s3_client()
    if not s3:
        return None
    key = f"{collection_id}/{filename}"
    ext = os.path.splitext(filename)[1].lower()
    content_type = CONTENT_TYPE_BY_EXT.get(ext, "application/octet-stream")
    try:
        s3.upload_file(file_path, _UPLOADS_BUCKET, key,
                       ExtraArgs={"ContentType": content_type})
        logger.info("Uploaded file: %s (%s)", key, content_type)
        return key
    except Exception as e:
        logger.warning("File upload failed (%s): %s", key, e)
        return None


def upload_index(collection_id: str, index_dir: str) -> bool:
    """Upload index.faiss + index.pkl to the pdf-indices bucket."""
    s3 = _s3_client()
    if not s3:
        return False
    success = True
    for fname in ("index.faiss", "index.pkl"):
        local = os.path.join(index_dir, fname)
        if not os.path.exists(local):
            success = False
            continue
        key = f"{collection_id}/{fname}"
        try:
            s3.upload_file(local, _INDICES_BUCKET, key)
            logger.info("Uploaded PDF index: %s", key)
        except Exception as e:
            logger.warning("PDF index upload failed (%s): %s", key, e)
            success = False
    return success


def download_index(collection_id: str, dest_dir: str) -> bool:
    """Download PDF FAISS index files from S3 into dest_dir."""
    s3 = _s3_client()
    if not s3:
        return False
    os.makedirs(dest_dir, exist_ok=True)
    success = True
    for fname in ("index.faiss", "index.pkl"):
        key = f"{collection_id}/{fname}"
        dest = os.path.join(dest_dir, fname)
        if os.path.exists(dest):
            continue
        try:
            s3.download_file(_INDICES_BUCKET, key, dest)
            logger.info("Downloaded PDF index: %s", key)
        except Exception as e:
            logger.warning("PDF index download failed (%s): %s", key, e)
            success = False
    return success


def _public_link_index_key(link_id: str, version: str, fname: str) -> str:
    return f"{PUBLIC_LINK_INDEX_PREFIX}/{link_id}/{version}/{fname}"


def upload_public_link_index(link_id: str, version: str, index_dir: str) -> bool:
    """Upload a public link's index.faiss + index.pkl (MS-907). Each build is a
    new version folder, so a reader never gets one file from the old build
    and the other from the new one."""
    s3 = _s3_client()
    if not s3:
        return False
    for fname in ("index.faiss", "index.pkl"):
        key = _public_link_index_key(link_id, version, fname)
        try:
            s3.upload_file(os.path.join(index_dir, fname), _INDICES_BUCKET, key)
        except Exception as e:
            logger.warning("Public link index upload failed (%s): %s", key, e)
            return False
    logger.info("Uploaded public link index: %s/%s", link_id, version)
    return True


def download_public_link_index(link_id: str, version: str, dest_dir: str) -> bool:
    """Download one version of a public link's index into dest_dir."""
    s3 = _s3_client()
    if not s3:
        return False
    os.makedirs(dest_dir, exist_ok=True)
    for fname in ("index.faiss", "index.pkl"):
        dest = os.path.join(dest_dir, fname)
        if os.path.exists(dest):
            continue
        key = _public_link_index_key(link_id, version, fname)
        try:
            s3.download_file(_INDICES_BUCKET, key, dest)
        except Exception as e:
            logger.warning("Public link index download failed (%s): %s", key, e)
            return False
    return True


def delete_public_link_index(link_id: str, keep_version: Optional[str] = None) -> bool:
    """Delete every stored version of a link's index, or all but `keep_version`
    (the old ones, once a rebuild is live). True when nothing is left to delete."""
    s3 = _s3_client()
    if not s3:
        return False
    prefix = f"{PUBLIC_LINK_INDEX_PREFIX}/{link_id}/"
    keep = f"{prefix}{keep_version}/" if keep_version else None
    try:
        keys: List[str] = []
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=_INDICES_BUCKET, Prefix=prefix):
            keys += [o["Key"] for o in page.get("Contents", []) if not (keep and o["Key"].startswith(keep))]
        for start in range(0, len(keys), 1000):
            s3.delete_objects(
                Bucket=_INDICES_BUCKET,
                Delete={"Objects": [{"Key": k} for k in keys[start:start + 1000]], "Quiet": True},
            )
        return True
    except Exception as e:
        logger.warning("Public link index delete failed (%s): %s", prefix, e)
        return False


def get_pdf_signed_url(
    collection_id: str,
    filename: str,
    expires_in: int = 3600,
    content_type: Optional[str] = None,
    content_disposition: Optional[str] = None,
) -> Optional[str]:
    """Return a pre-signed URL to download a document.

    MS-414: `content_type`/`content_disposition` are signed into the URL as
    the S3 response-header overrides, which take precedence over whatever the
    object carries in its own metadata. That override is the fix, not a
    nicety: every file uploaded before upload_pdf started deriving ContentType
    from the extension is still tagged application/pdf in the bucket, so a CSV
    opened through a plain signed URL reaches the browser as a PDF and lands
    in the PDF viewer as "Failed to load PDF document". Passing them also
    carries the inline/attachment choice onto this branch, which previously
    had no say in it at all.
    """
    s3 = _s3_client()
    if not s3:
        return None
    key = f"{collection_id}/{filename}"
    params = {"Bucket": _UPLOADS_BUCKET, "Key": key}
    if content_type:
        params["ResponseContentType"] = content_type
    if content_disposition:
        params["ResponseContentDisposition"] = content_disposition
    try:
        return s3.generate_presigned_url(
            "get_object",
            Params=params,
            ExpiresIn=expires_in,
        )
    except Exception as e:
        logger.warning("Presigned URL failed: %s", e)
        return None


def download_document(collection_id: str, filename: str, dest_path: str) -> bool:
    """Download an uploaded document from the uploads bucket to dest_path.
    MS-1112: a gap check re-reads Word and Excel files for exact locations,
    and on an ephemeral disk (HF Spaces) only the bucket still has them."""
    s3 = _s3_client()
    if not s3:
        return False
    key = f"{collection_id}/{filename}"
    try:
        s3.download_file(_UPLOADS_BUCKET, key, dest_path)
        return True
    except Exception as e:
        logger.warning("Document download failed (%s): %s", key, e)
        return False


# ---------------------------------------------------------------------------
# Chat uploads & indices
# ---------------------------------------------------------------------------

def upload_chat_file(collection_id: str, file_path: str, filename: str) -> Optional[str]:
    """Upload a raw chat TXT file to the chat-uploads bucket."""
    s3 = _s3_client()
    if not s3:
        return None
    key = f"{collection_id}/{filename}"
    try:
        s3.upload_file(file_path, _CHAT_UPLOADS_BUCKET, key,
                       ExtraArgs={"ContentType": "text/plain"})
        logger.info("Uploaded chat file: %s", key)
        return key
    except Exception as e:
        logger.warning("Chat file upload failed (%s): %s", key, e)
        return None


def download_chat_file(collection_id: str, filename: str, dest_dir: str) -> bool:
    """Download a raw chat TXT file from the chat-uploads bucket into dest_dir.

    Needed on ephemeral filesystems (e.g. HF Spaces): the local copy vanishes
    on restart while the uploaded file lives on in the bucket.
    """
    s3 = _s3_client()
    if not s3:
        return False
    os.makedirs(dest_dir, exist_ok=True)
    key = f"{collection_id}/{filename}"
    dest = os.path.join(dest_dir, filename)
    if os.path.exists(dest):
        return True
    try:
        s3.download_file(_CHAT_UPLOADS_BUCKET, key, dest)
        logger.info("Downloaded chat file: %s", key)
        return True
    except Exception as e:
        logger.warning("Chat file download failed (%s): %s", key, e)
        return False


def upload_chat_index(collection_id: str, index_dir: str) -> bool:
    """Upload index.faiss + index.pkl + metadata.json to the chat-indices bucket."""
    s3 = _s3_client()
    if not s3:
        return False
    success = True
    for fname in ("index.faiss", "index.pkl", "metadata.json"):
        local = os.path.join(index_dir, fname)
        if not os.path.exists(local):
            if fname != "metadata.json":
                success = False
            continue
        key = f"{collection_id}/{fname}"
        ctype = "application/json" if fname.endswith(".json") else "application/octet-stream"
        try:
            s3.upload_file(local, _CHAT_INDICES_BUCKET, key,
                           ExtraArgs={"ContentType": ctype})
            logger.info("Uploaded chat index: %s", key)
        except Exception as e:
            logger.warning("Chat index upload failed (%s): %s", key, e)
            success = False
    return success


def download_chat_index(collection_id: str, dest_dir: str) -> bool:
    """Download chat FAISS index files from S3 into dest_dir."""
    s3 = _s3_client()
    if not s3:
        return False
    os.makedirs(dest_dir, exist_ok=True)
    success = True
    for fname in ("index.faiss", "index.pkl", "metadata.json"):
        key = f"{collection_id}/{fname}"
        dest = os.path.join(dest_dir, fname)
        if os.path.exists(dest):
            continue
        try:
            s3.download_file(_CHAT_INDICES_BUCKET, key, dest)
            logger.info("Downloaded chat index: %s", key)
        except Exception as e:
            if fname != "metadata.json":
                success = False
            logger.warning("Chat index download failed (%s): %s", key, e)
    return success


# ---------------------------------------------------------------------------
# collections metadata table (unified pdf+chat, MS-274)
# ---------------------------------------------------------------------------

# Columns shared by both kinds; kind-specific fields are reconstructed from
# `file_names`/`item_count`/`metadata` by _pdf_row_from_unified /
# _chat_row_from_unified so every caller keeps seeing the pre-unification
# dict shape (chunk_count vs message_count, file_names[] vs file_name, etc.).
_COLLECTIONS_SELECT = (
    "collection_id, title, file_names, item_count, storage_paths, "
    "status, owner_id, folder_id, is_reference_framework, metadata, created_at, updated_at"
)


def _pdf_row_from_unified(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "collection_id": row["collection_id"],
        "title": row.get("title") or "",
        "file_names": row.get("file_names") or [],
        "chunk_count": row.get("item_count") or 0,
        "storage_paths": row.get("storage_paths") or [],
        "status": row.get("status") or "active",
        "owner_id": row.get("owner_id"),
        "folder_id": row.get("folder_id"),
        "is_reference_framework": bool(row.get("is_reference_framework")),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


def _chat_row_from_unified(row: Dict[str, Any]) -> Dict[str, Any]:
    metadata = row.get("metadata") or {}
    file_names = row.get("file_names") or []
    return {
        "collection_id": row["collection_id"],
        "file_name": file_names[0] if file_names else "",
        "platform": metadata.get("platform") or "whatsapp",
        "message_count": row.get("item_count") or 0,
        "participants": metadata.get("participants") or [],
        "date_range": metadata.get("date_range"),
        "keywords": metadata.get("keywords") or [],
        "storage_paths": row.get("storage_paths") or [],
        "status": row.get("status") or "active",
        "folder_id": row.get("folder_id"),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


def register_collection(
    collection_id: str,
    file_names: List[str],
    chunk_count: int,
    title: Optional[str] = None,
    storage_paths: Optional[List[str]] = None,
    owner_id: Optional[str] = None,
    size_bytes: int = 0,
) -> bool:
    logger.info("register_collection: collection_id=%s, has_db=%s", collection_id, has_database())
    conn = db.get_conn("storage")
    if not conn:
        logger.warning("register_collection: no DB connection, skipping insert")
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO collections
                    (collection_id, kind, title, file_names, item_count, storage_paths, owner_id, size_bytes)
                VALUES (%s, 'pdf', %s, %s, %s, %s, %s, %s)
                ON CONFLICT (collection_id) DO UPDATE SET
                    title         = EXCLUDED.title,
                    file_names    = EXCLUDED.file_names,
                    item_count    = EXCLUDED.item_count,
                    storage_paths = EXCLUDED.storage_paths,
                    owner_id      = COALESCE(EXCLUDED.owner_id, collections.owner_id),
                    size_bytes    = GREATEST(EXCLUDED.size_bytes, collections.size_bytes),
                    updated_at    = now()
            """, (collection_id, title or "", file_names, chunk_count, storage_paths or [], owner_id, size_bytes))
        logger.info("Registered PDF collection: %s", collection_id)
        return True
    except Exception as e:
        logger.warning("register_collection failed: %s", e)
        return False
    finally:
        conn.close()


def delete_collection_from_db(collection_id: str) -> bool:
    """True only when a collection row was actually deleted; storage files
    are cleaned up either way."""
    removed = False
    conn = db.get_conn("storage")
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM collections WHERE collection_id = %s AND kind = 'pdf'",
                            (collection_id,))
                removed = cur.rowcount > 0
        except Exception as e:
            logger.warning("delete PDF row failed: %s", e)
        finally:
            conn.close()
    s3 = _s3_client()
    if s3:
        # The DB row is already gone by now, so storage cleanup must never
        # raise — a failure here would surface as a 500 and tell the user the
        # delete failed when it actually succeeded. Indices use fixed key
        # names; uploads are listed because their file names vary.
        for bucket, keys in (
            (_INDICES_BUCKET, [f"{collection_id}/index.faiss", f"{collection_id}/index.pkl"]),
            (_UPLOADS_BUCKET, None),
        ):
            if keys is None:
                try:
                    resp = s3.list_objects_v2(Bucket=bucket, Prefix=f"{collection_id}/")
                    keys = [o["Key"] for o in resp.get("Contents", [])]
                except Exception as e:
                    logger.warning("PDF S3 list failed (%s): %s", bucket, e)
                    keys = []
            for key in keys:
                try:
                    s3.delete_object(Bucket=bucket, Key=key)
                except Exception as e:
                    logger.warning("PDF S3 delete failed (%s): %s", key, e)
    logger.info("Deleted PDF collection: %s (row existed: %s)", collection_id, removed)
    return removed


def list_collections() -> List[Dict[str, Any]]:
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_COLLECTIONS_SELECT}
                FROM collections WHERE kind = 'pdf' ORDER BY created_at DESC
            """)
            rows = cur.fetchall()
        return [_pdf_row_from_unified(dict(r)) for r in rows]
    except Exception as e:
        logger.warning("list_collections failed: %s", e)
        return []
    finally:
        conn.close()


def get_collection(collection_id: str) -> Optional[Dict[str, Any]]:
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_COLLECTIONS_SELECT}
                FROM collections WHERE collection_id = %s AND kind = 'pdf'
            """, (collection_id,))
            row = cur.fetchone()
        return _pdf_row_from_unified(dict(row)) if row else None
    except Exception as e:
        logger.warning("get_collection failed for %s: %s", collection_id, e)
        return None
    finally:
        conn.close()


def list_collection_ids_for_user(user_id: str, is_admin: bool) -> List[str]:
    """Collection IDs a given user is allowed to see: all of them for admins,
    only their own (owner_id match) for everyone else. kind='pdf' only — chat
    collections have no per-row ownership and stay admin-gated at the route
    layer (router/chat.py), so they must never leak into this pdf-scoped list
    now that both kinds share one table (MS-274)."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            if is_admin:
                cur.execute("SELECT collection_id FROM collections WHERE kind = 'pdf'")
            else:
                cur.execute(
                    "SELECT collection_id FROM collections WHERE kind = 'pdf' AND owner_id = %s",
                    (user_id,),
                )
            rows = cur.fetchall()
        return [r["collection_id"] for r in rows]
    except Exception as e:
        logger.warning("list_collection_ids_for_user failed: %s", e)
        return []
    finally:
        conn.close()


def list_active_collections_for_user(user_id: str, is_admin: bool) -> List[Dict[str, Any]]:
    """The active collections list_collection_ids_for_user allows (collection_id,
    title, file_names, folder_id): one query, filtered in SQL, so the chat
    router can name/scope a user's collections without reading every tenant's
    rows (list_collections) on each message. Also the one access point of the
    Lens Guide scope (MS-1180, services/lens_guide/scope.py).

    Only active collections: these are the sources chat searches and names,
    and a file the user deactivated must not reach the answer (MS-665)."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            if is_admin:
                cur.execute(
                    "SELECT collection_id, title, file_names, folder_id FROM collections "
                    "WHERE kind = 'pdf' AND status = 'active' ORDER BY created_at DESC"
                )
            else:
                cur.execute(
                    "SELECT collection_id, title, file_names, folder_id FROM collections "
                    "WHERE kind = 'pdf' AND status = 'active' AND owner_id = %s ORDER BY created_at DESC",
                    (user_id,),
                )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        logger.warning("list_active_collections_for_user failed: %s", e)
        return []
    finally:
        conn.close()


def list_pdf_collections_for_user(user_id: str, is_admin: bool) -> List[Dict[str, Any]]:
    """Like list_active_collections_for_user, switched-off collections
    included: an analysis may check a document, or use a rule file, the user
    keeps out of chat answers (MS-1114)."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            if is_admin:
                cur.execute(
                    "SELECT collection_id, title, file_names, folder_id FROM collections "
                    "WHERE kind = 'pdf' ORDER BY created_at DESC"
                )
            else:
                cur.execute(
                    "SELECT collection_id, title, file_names, folder_id FROM collections "
                    "WHERE kind = 'pdf' AND owner_id = %s ORDER BY created_at DESC",
                    (user_id,),
                )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        logger.warning("list_pdf_collections_for_user failed: %s", e)
        return []
    finally:
        conn.close()


def collection_display_title(row: Dict[str, Any]) -> str:
    """Title, else the first file name, else the id, like the chat UI does."""
    return row.get("title") or (row.get("file_names") or [""])[0] or row["collection_id"]


def list_active_collection_titles_for_user(user_id: str, is_admin: bool) -> List[Tuple[str, str]]:
    """(collection_id, display title) of list_active_collections_for_user."""
    return [
        (r["collection_id"], collection_display_title(r))
        for r in list_active_collections_for_user(user_id, is_admin)
    ]


def set_collection_status(collection_id: str, active: bool) -> bool:
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE collections SET status = %s, updated_at = now() WHERE collection_id = %s AND kind = 'pdf'",
                ("active" if active else "inactive", collection_id),
            )
            updated = cur.rowcount > 0
        return updated
    except Exception as e:
        logger.warning("set_collection_status failed for %s: %s", collection_id, e)
        return False
    finally:
        conn.close()


def set_collection_reference_framework(collection_id: str, flagged: bool) -> bool:
    """Flag (or unflag) a PDF collection as a reference framework (MS-848)."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE collections SET is_reference_framework = %s, updated_at = now() "
                "WHERE collection_id = %s AND kind = 'pdf'",
                (flagged, collection_id),
            )
            updated = cur.rowcount > 0
        return updated
    except Exception as e:
        logger.warning("set_collection_reference_framework failed for %s: %s", collection_id, e)
        return False
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# gap_analysis_runs / gap_analysis_items — generic "Skill" persistence
# (compliance_gap_check today, scenario_regulatory_impact scaffolded).
# Schema is skill-agnostic on purpose: no ISO/pajak-specific columns.
# ---------------------------------------------------------------------------

def create_gap_analysis_run(
    run_id: str,
    skill_id: str,
    reference_collection_ids: List[str],
    framework_name: str = "",
    target_collection_ids: Optional[List[str]] = None,
    scenario_input: Optional[str] = None,
    owner_id: Optional[str] = None,
    status: str = "completed",
    analysis_id: Optional[str] = None,
    rule_set_version: Optional[int] = None,
    searched: Optional[Dict[str, Any]] = None,
) -> bool:
    conn = db.get_conn("storage")
    if not conn:
        logger.warning("create_gap_analysis_run: no DB connection, skipping insert")
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO gap_analysis_runs
                    (run_id, skill_id, framework_name, reference_collection_ids,
                     target_collection_ids, scenario_input, owner_id, status,
                     analysis_id, rule_set_version, searched)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE SET
                    status = EXCLUDED.status
            """, (run_id, skill_id, framework_name, reference_collection_ids,
                  target_collection_ids or [], scenario_input, owner_id, status,
                  analysis_id, rule_set_version, json.dumps(searched) if searched is not None else None))
            if analysis_id:
                cur.execute("UPDATE analyses SET updated_at = now() WHERE analysis_id = %s", (analysis_id,))
        logger.info("Created gap_analysis_run: %s (skill=%s)", run_id, skill_id)
        return True
    except Exception as e:
        logger.warning("create_gap_analysis_run failed: %s", e)
        return False
    finally:
        conn.close()


def save_gap_analysis_items(run_id: str, items: List[Dict[str, Any]]) -> bool:
    """items: dicts as services/rag/gap_locations.finalize_item builds them
    (label, status, the MS-1112 fields, and the older evidence /
    source_citation / recommendation / target_collection_id), plus trend."""
    if not items:
        return True
    conn = db.get_conn("storage")
    if not conn:
        logger.warning("save_gap_analysis_items: no DB connection, skipping insert")
        return False
    try:
        with conn.cursor() as cur:
            _insert_items(cur, run_id, items)
        return True
    except Exception as e:
        logger.warning("save_gap_analysis_items failed for run %s: %s", run_id, e)
        return False
    finally:
        conn.close()


def _insert_items(cur, run_id: str, items: List[Dict[str, Any]]) -> None:
    def as_json(value):
        return json.dumps(value) if value is not None else None

    for item in items:
        cur.execute("""
            INSERT INTO gap_analysis_items
                (run_id, label, status, evidence, source_citation, recommendation, target_collection_id,
                 requirement_key, code, reason, summary, next_step, findings, searched, trend, answered,
                 correction, corrected_by, evidence_outcome, sign_off)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            run_id,
            item.get("label", ""),
            item.get("status", "needs_decision"),
            item.get("evidence"),
            item.get("source_citation"),
            item.get("recommendation"),
            item.get("target_collection_id"),
            item.get("requirement_key"),
            item.get("code"),
            item.get("reason"),
            item.get("summary"),
            as_json(item.get("next_step")),
            json.dumps(item.get("findings") or []),
            as_json(item.get("searched")),
            item.get("trend"),
            item.get("answered", True),
            as_json(item.get("correction")),
            (item.get("correction") or {}).get("corrected_by"),
            as_json(item.get("evidence_outcome")),
            item.get("sign_off"),
        ))


class RunMovedOn(Exception):
    """The analysis got a newer run while a recheck was running (MS-1118)."""


def store_run_after(run: Dict[str, Any], items: List[Dict[str, Any]], after_run_id: str) -> bool:
    """Store a run made by rechecking part of an analysis (MS-1118), with its
    items, in one transaction, only while `after_run_id` is still the
    analysis's newest run. An advisory lock on the analysis makes that check
    and the insert one step across every server worker. Raises RunMovedOn
    when another run came first; False when the database failed."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (run["analysis_id"],))
            cur.execute("""
                SELECT run_id FROM gap_analysis_runs WHERE analysis_id = %s ORDER BY created_at DESC LIMIT 1
            """, (run["analysis_id"],))
            latest = cur.fetchone()
            if not latest or latest["run_id"] != after_run_id:
                conn.rollback()
                raise RunMovedOn(run["analysis_id"])
            cur.execute("""
                INSERT INTO gap_analysis_runs
                    (run_id, skill_id, framework_name, reference_collection_ids, target_collection_ids, scenario_input,
                     owner_id, status, analysis_id, rule_set_version, searched, recheck)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'completed', %s, %s, %s, %s)
            """, (run["run_id"], run["skill_id"], run.get("framework_name") or "", run["reference_collection_ids"],
                  run["target_collection_ids"], run.get("scenario_input"), run.get("owner_id"), run["analysis_id"],
                  run.get("rule_set_version"), json.dumps(run.get("searched")) if run.get("searched") is not None else None,
                  json.dumps(run.get("recheck")) if run.get("recheck") is not None else None))
            _insert_items(cur, run["run_id"], items)
            cur.execute("UPDATE analyses SET updated_at = now() WHERE analysis_id = %s", (run["analysis_id"],))
        conn.commit()
        return True
    except RunMovedOn:
        raise
    except Exception as e:
        conn.rollback()
        logger.warning("store_run_after failed for %s: %s", run.get("run_id"), e)
        return False
    finally:
        conn.close()


# A run's collections by name ({collection_id: title}), for LEFT JOIN LATERAL
# against gap_analysis_runs r: whoever reads a run may not own its collections
# (an admin opening a member's run), so their own collection list can't name them.
_RUN_COLLECTION_LABELS = """
                    SELECT jsonb_object_agg(
                               c.collection_id,
                               COALESCE(NULLIF(c.title, ''), c.file_names[1], c.collection_id)
                           ) AS labels
                    FROM collections c
                    WHERE c.collection_id = ANY(r.reference_collection_ids || r.target_collection_ids)
"""


# The statuses a run's summary counts (MS-1112); not_checked is counted apart.
RUN_SUMMARY_STATUSES = ("done", "incomplete", "missing", "needs_decision", "not_applicable")

# An item's status as results, summaries and trends use it: a person's
# correction (MS-1115) over the status its evidence leaves it at (MS-1116),
# over the AI's own status.
# Never done while a new version it rests on is not signed off (MS-1118).
_EFFECTIVE_STATUS = """(CASE WHEN i.sign_off = 'not_signed'
                             AND COALESCE(i.correction->>'status', i.evidence_outcome->>'status', i.status) = 'done'
                        THEN 'incomplete'
                        ELSE COALESCE(i.correction->>'status', i.evidence_outcome->>'status', i.status) END)"""


def list_gap_analysis_runs(owner_id: Optional[str] = None, is_admin: bool = False) -> List[Dict[str, Any]]:
    """Runs newest first (all of them for an admin, else the owner's), each with
    its result counts per status and, for runs from the caller's own workspace
    (theirs, or a member they added), its owner's email, in one query: the
    history page shows both without opening every run (MS-916). An admin sees
    other workspaces' runs but not who in them ran one. Each run also names its
    collections (_RUN_COLLECTION_LABELS)."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT r.run_id, r.skill_id, r.framework_name, r.name, r.reference_collection_ids,
                       r.target_collection_ids, r.scenario_input, r.owner_id, r.status, r.created_at,
                       CASE WHEN r.owner_id = %(owner_id)s OR u.created_by = %(owner_id)s
                            THEN u.email END AS owner_email,
                       r.analysis_id, r.rule_set_version, r.searched, a.goal,
                       COALESCE(a.target_folder_ids, '{}') AS target_folder_ids,
                       s.done, s.incomplete, s.missing, s.needs_decision, s.not_applicable, s.not_checked,
                       COALESCE(l.labels, '{}'::jsonb) AS collection_labels
                FROM gap_analysis_runs r
                LEFT JOIN users u ON u.user_id = r.owner_id
                LEFT JOIN analyses a ON a.analysis_id = r.analysis_id
                -- Counted per listed run (LATERAL, on idx_gap_analysis_items_run), not
                -- for the whole items table before the owner filter applies. Old
                -- status values count as their MS-1112 equivalents, corrected
                -- items as their corrected status (MS-1115).
                LEFT JOIN LATERAL (
                    SELECT COUNT(*) FILTER (WHERE st IN ('done', 'met'))               AS done,
                           COUNT(*) FILTER (WHERE st IN ('incomplete', 'partial'))     AS incomplete,
                           COUNT(*) FILTER (WHERE st IN ('missing', 'not_met'))        AS missing,
                           COUNT(*) FILTER (WHERE st IN ('needs_decision', 'unknown')) AS needs_decision,
                           COUNT(*) FILTER (WHERE st = 'not_applicable')               AS not_applicable,
                           COUNT(*) FILTER (WHERE st = 'not_checked')                  AS not_checked
                    FROM (SELECT """ + _EFFECTIVE_STATUS + """ AS st
                          FROM gap_analysis_items i WHERE i.run_id = r.run_id) per_item
                ) s ON true
                LEFT JOIN LATERAL (""" + _RUN_COLLECTION_LABELS + """) l ON true
                WHERE %(is_admin)s OR r.owner_id = %(owner_id)s
                ORDER BY r.created_at DESC
            """, {"is_admin": is_admin, "owner_id": owner_id})
            rows = cur.fetchall()
        runs = []
        for r in rows:
            run = dict(r)
            run["summary"] = {key: int(run.pop(key)) for key in RUN_SUMMARY_STATUSES}
            run["not_checked"] = int(run.pop("not_checked"))
            runs.append(run)
        return runs
    except Exception as e:
        logger.warning("list_gap_analysis_runs failed: %s", e)
        return []
    finally:
        conn.close()


def get_gap_analysis_run(run_id: str) -> Optional[Dict[str, Any]]:
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT r.run_id, r.skill_id, r.framework_name, r.name, r.reference_collection_ids,
                       r.target_collection_ids, r.scenario_input, r.owner_id, r.status, r.created_at,
                       r.analysis_id, r.rule_set_version, r.searched, r.recheck, a.goal,
                       COALESCE(a.target_folder_ids, '{}') AS target_folder_ids,
                       p.run_id AS previous_run_id, p.created_at AS previous_run_at,
                       lr.run_id AS latest_run_id,
                       COALESCE(l.labels, '{}'::jsonb) AS collection_labels
                FROM gap_analysis_runs r
                LEFT JOIN analyses a ON a.analysis_id = r.analysis_id
                -- The run before this one in the same analysis: what its trends compare against.
                LEFT JOIN LATERAL (
                    SELECT pr.run_id, pr.created_at FROM gap_analysis_runs pr
                    WHERE pr.analysis_id = r.analysis_id AND pr.created_at < r.created_at
                    ORDER BY pr.created_at DESC LIMIT 1
                ) p ON r.analysis_id IS NOT NULL
                -- The analysis's newest run: a new version is uploaded against it (MS-1118).
                LEFT JOIN LATERAL (
                    SELECT nr.run_id FROM gap_analysis_runs nr
                    WHERE nr.analysis_id = r.analysis_id
                    ORDER BY nr.created_at DESC LIMIT 1
                ) lr ON r.analysis_id IS NOT NULL
                LEFT JOIN LATERAL (""" + _RUN_COLLECTION_LABELS + """) l ON true
                WHERE r.run_id = %s
            """, (run_id,))
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("get_gap_analysis_run failed for %s: %s", run_id, e)
        return None
    finally:
        conn.close()


def get_gap_analysis_items(run_id: str) -> List[Dict[str, Any]]:
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id AS item_id, label, status, evidence, source_citation, recommendation, target_collection_id,
                       requirement_key, code, reason, summary, next_step,
                       COALESCE(findings, '[]'::jsonb) AS findings, searched, trend, answered,
                       correction, evidence_outcome, sign_off, created_at
                FROM gap_analysis_items WHERE run_id = %s ORDER BY id ASC
            """, (run_id,))
            rows = cur.fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning("get_gap_analysis_items failed for %s: %s", run_id, e)
        return []
    finally:
        conn.close()


def rename_gap_analysis_run(run_id: str, name: str) -> bool:
    """MS-1239: sets the run's own name; framework_name is left as checked."""
    conn = db.get_conn("storage")
    if not conn:
        logger.warning("rename_gap_analysis_run: no DB connection, skipping rename")
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE gap_analysis_runs SET name = %s WHERE run_id = %s", (name, run_id))
        return True
    except Exception as e:
        logger.warning("rename_gap_analysis_run failed for %s: %s", run_id, e)
        return False
    finally:
        conn.close()


def delete_gap_analysis_run(run_id: str) -> bool:
    """Deletes the run row; gap_analysis_items cascade-delete via the FK
    (ON DELETE CASCADE), so no separate items cleanup is needed here."""
    conn = db.get_conn("storage")
    if not conn:
        logger.warning("delete_gap_analysis_run: no DB connection, skipping delete")
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM gap_analysis_runs WHERE run_id = %s", (run_id,))
        return True
    except Exception as e:
        logger.warning("delete_gap_analysis_run failed for %s: %s", run_id, e)
        return False
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# analyses / analysis_rule_sets (MS-1112): what a run belongs to. A rule set
# is never changed in place; a change is a new version, so every run still
# names the exact requirement list it was checked against.
# ---------------------------------------------------------------------------

def create_analysis(
    analysis_id: str,
    owner_id: Optional[str],
    goal: str,
    target_folder_ids: List[str],
    framework_name: str,
    reference_collection_ids: List[str],
    requirements: List[Dict[str, Any]],
    directions: str = "",
) -> bool:
    """The analysis row and its rule set version 1, together."""
    conn = db.get_conn("storage")
    if not conn:
        logger.warning("create_analysis: no DB connection, skipping insert")
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO analyses (analysis_id, owner_id, goal, target_folder_ids)
                VALUES (%s, %s, %s, %s)
            """, (analysis_id, owner_id, goal, target_folder_ids))
            cur.execute("""
                INSERT INTO analysis_rule_sets
                    (analysis_id, version, framework_name, reference_collection_ids, requirements, directions)
                VALUES (%s, 1, %s, %s, %s, %s)
            """, (analysis_id, framework_name, reference_collection_ids, json.dumps(requirements), directions))
        return True
    except Exception as e:
        logger.warning("create_analysis failed: %s", e)
        return False
    finally:
        conn.close()


def add_rule_set_version(
    analysis_id: str,
    framework_name: str,
    reference_collection_ids: List[str],
    requirements: List[Dict[str, Any]],
    directions: str,
) -> Optional[int]:
    """Store a changed rule set as the analysis's next version; returns that
    version number, or None when it could not be stored."""
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO analysis_rule_sets
                    (analysis_id, version, framework_name, reference_collection_ids, requirements, directions)
                SELECT %s, COALESCE(MAX(version), 0) + 1, %s, %s, %s, %s
                FROM analysis_rule_sets WHERE analysis_id = %s
                RETURNING version
            """, (analysis_id, framework_name, reference_collection_ids, json.dumps(requirements), directions, analysis_id))
            row = cur.fetchone()
        return row["version"] if row else None
    except Exception as e:
        logger.warning("add_rule_set_version failed for %s: %s", analysis_id, e)
        return None
    finally:
        conn.close()


def get_analysis(analysis_id: str) -> Optional[Dict[str, Any]]:
    """An analysis with its latest rule set (version, framework_name,
    reference_collection_ids, requirements, directions)."""
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT a.analysis_id, a.owner_id, a.goal, a.target_folder_ids, a.created_at, a.updated_at,
                       rs.version AS rule_set_version, rs.framework_name, rs.reference_collection_ids,
                       rs.requirements, rs.directions
                FROM analyses a
                LEFT JOIN LATERAL (
                    SELECT * FROM analysis_rule_sets s
                    WHERE s.analysis_id = a.analysis_id ORDER BY s.version DESC LIMIT 1
                ) rs ON true
                WHERE a.analysis_id = %s
            """, (analysis_id,))
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("get_analysis failed for %s: %s", analysis_id, e)
        return None
    finally:
        conn.close()


def update_analysis_targets(analysis_id: str, target_folder_ids: List[str]) -> bool:
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE analyses SET target_folder_ids = %s, updated_at = now() WHERE analysis_id = %s",
                (target_folder_ids, analysis_id),
            )
        return True
    except Exception as e:
        logger.warning("update_analysis_targets failed for %s: %s", analysis_id, e)
        return False
    finally:
        conn.close()


def list_reusable_analyses(owner_id: str, is_admin: bool) -> List[Dict[str, Any]]:
    """Analyses whose latest rule set holds requirements, newest first (all for
    an admin, else the owner's): what a new check can reuse (MS-1114). Each
    with its latest rule set's summary and its last run's documents."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT a.analysis_id, a.goal, a.target_folder_ids,
                       rs.version AS rule_set_version, rs.framework_name, rs.reference_collection_ids,
                       jsonb_array_length(rs.requirements) AS requirement_count,
                       lr.run_id AS last_run_id, lr.created_at AS last_run_at,
                       COALESCE(lr.target_collection_ids, '{}') AS last_target_collection_ids
                FROM analyses a
                JOIN LATERAL (
                    SELECT * FROM analysis_rule_sets s WHERE s.analysis_id = a.analysis_id
                    ORDER BY s.version DESC LIMIT 1
                ) rs ON true
                LEFT JOIN LATERAL (
                    SELECT r.run_id, r.created_at, r.target_collection_ids FROM gap_analysis_runs r
                    WHERE r.analysis_id = a.analysis_id ORDER BY r.created_at DESC LIMIT 1
                ) lr ON true
                WHERE (%(is_admin)s OR a.owner_id = %(owner_id)s) AND jsonb_array_length(rs.requirements) > 0
                ORDER BY COALESCE(lr.created_at, a.updated_at) DESC
                LIMIT 50
            """, {"is_admin": is_admin, "owner_id": owner_id})
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        logger.warning("list_reusable_analyses failed: %s", e)
        return []
    finally:
        conn.close()


def collection_reference_flags(collection_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """{collection_id: {"file_names", "is_reference_framework"}} for the given
    collections, in one query (MS-1114: which documents could be rule files)."""
    if not collection_ids:
        return {}
    conn = db.get_conn("storage")
    if not conn:
        return {}
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT collection_id, file_names, COALESCE(is_reference_framework, false) AS is_reference_framework
                FROM collections WHERE collection_id = ANY(%s)
            """, (list(collection_ids),))
            return {r["collection_id"]: dict(r) for r in cur.fetchall()}
    except Exception as e:
        logger.warning("collection_reference_flags failed: %s", e)
        return {}
    finally:
        conn.close()


def get_latest_run_statuses(analysis_id: str) -> Dict[str, str]:
    """{requirement_key: status} each requirement had in the analysis's newest
    run that answered it: what a new run's trends compare against. A run where
    the AI gave no answer for a requirement is skipped for that requirement,
    so a failed check never counts as a baseline; one a person corrected
    counts, with the corrected status (MS-1115). Empty when the analysis has
    no run yet."""
    conn = db.get_conn("storage")
    if not conn:
        return {}
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT ON (i.requirement_key) i.requirement_key, """ + _EFFECTIVE_STATUS + """ AS status
                FROM gap_analysis_items i
                JOIN gap_analysis_runs r ON r.run_id = i.run_id
                WHERE r.analysis_id = %s AND i.requirement_key IS NOT NULL
                      AND (i.answered OR i.correction IS NOT NULL)
                ORDER BY i.requirement_key, r.created_at DESC, i.id DESC
            """, (analysis_id,))
            rows = cur.fetchall()
        return {r["requirement_key"]: r["status"] for r in rows}
    except Exception as e:
        logger.warning("get_latest_run_statuses failed for %s: %s", analysis_id, e)
        return {}
    finally:
        conn.close()


def set_item_correction(run_id: str, item_id: int, correction: Optional[Dict[str, Any]]) -> bool:
    """Store a person's correction of one item (MS-1115), or clear it (None)
    to undo. False when the item is not in that run or the write failed."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE gap_analysis_items SET correction = %s, corrected_by = %s
                WHERE run_id = %s AND id = %s
            """, (
                json.dumps(correction) if correction else None,
                (correction or {}).get("corrected_by"),
                run_id, item_id,
            ))
            return cur.rowcount == 1
    except Exception as e:
        logger.warning("set_item_correction failed for %s/%s: %s", run_id, item_id, e)
        return False
    finally:
        conn.close()


def get_latest_corrections(analysis_id: str) -> Dict[str, Dict[str, Any]]:
    """{requirement_key: correction} a new run may carry over (MS-1115): for
    each requirement, the correction on the newest run of the analysis that
    checked it. A run without that requirement (one that stored no items, say)
    is skipped, so it does not wipe the correction; a newer run that has the
    requirement without a correction (it was undone there) wins, so an undone
    correction never comes back. Each correction names the run it was made on
    in `carried_from_run_id`."""
    conn = db.get_conn("storage")
    if not conn:
        return {}
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT ON (i.requirement_key) i.requirement_key, i.correction, i.run_id
                FROM gap_analysis_items i
                JOIN gap_analysis_runs r ON r.run_id = i.run_id
                WHERE r.analysis_id = %s AND i.requirement_key IS NOT NULL
                ORDER BY i.requirement_key, r.created_at DESC, i.id DESC
            """, (analysis_id,))
            rows = cur.fetchall()
        return {
            r["requirement_key"]: {**r["correction"], "carried_from_run_id": r["correction"].get("carried_from_run_id") or r["run_id"]}
            for r in rows if r["correction"]
        }
    except Exception as e:
        logger.warning("get_latest_corrections failed for %s: %s", analysis_id, e)
        return {}
    finally:
        conn.close()


def add_rule_set_direction(analysis_id: str, line: str) -> Optional[int]:
    """Add one direction line to the analysis's rule set as its next version
    (MS-1115, "Remember for next checks"), read and written in one statement
    so two corrections remembered at once can't drop each other's line: the
    one that loses the race on the version number tries again on the newer
    version. Returns the new version, the current one when the line is
    already there, or None when it could not be stored."""
    for _ in range(3):
        conn = db.get_conn("storage")
        if not conn:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    WITH latest AS (
                        SELECT * FROM analysis_rule_sets WHERE analysis_id = %(analysis_id)s
                        ORDER BY version DESC LIMIT 1
                    ), added AS (
                        INSERT INTO analysis_rule_sets
                            (analysis_id, version, framework_name, reference_collection_ids, requirements, directions)
                        SELECT analysis_id, version + 1, framework_name, reference_collection_ids, requirements,
                               CASE WHEN directions = '' THEN %(line)s ELSE directions || E'\\n' || %(line)s END
                        FROM latest
                        WHERE NOT (%(line)s = ANY(string_to_array(directions, E'\\n')))
                        RETURNING version
                    )
                    SELECT COALESCE((SELECT version FROM added), (SELECT version FROM latest)) AS version
                """, {"analysis_id": analysis_id, "line": line})
                row = cur.fetchone()
            return row["version"] if row else None
        except psycopg2.errors.UniqueViolation:
            continue  # another direction took this version number: retry on the newer version
        except Exception as e:
            logger.warning("add_rule_set_direction failed for %s: %s", analysis_id, e)
            return None
        finally:
            conn.close()
    return None


# ---------------------------------------------------------------------------
# analysis_evidence — proof attached to a requirement of an analysis (MS-1116)
# ---------------------------------------------------------------------------

_EVIDENCE_COLUMNS = """evidence_id, analysis_id, requirement_key, kind, source, collection_id, file_name,
                       content_version, note, record_location, verdict, checks, covers, summary,
                       added_by, added_by_name, created_at"""


def list_evidence(analysis_id: str, requirement_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """The evidence of one requirement (or, without a key, of every
    requirement of the analysis), oldest first."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            if requirement_key is None:
                cur.execute(
                    f"SELECT {_EVIDENCE_COLUMNS} FROM analysis_evidence WHERE analysis_id = %s ORDER BY created_at, id",
                    (analysis_id,),
                )
            else:
                cur.execute(
                    f"SELECT {_EVIDENCE_COLUMNS} FROM analysis_evidence "
                    "WHERE analysis_id = %s AND requirement_key = %s ORDER BY created_at, id",
                    (analysis_id, requirement_key),
                )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        logger.warning("list_evidence failed for %s: %s", analysis_id, e)
        return []
    finally:
        conn.close()


def add_evidence(evidence: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Store one piece of evidence and return it as stored; None on failure."""
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                INSERT INTO analysis_evidence
                    (analysis_id, requirement_key, kind, source, collection_id, file_name, content_version,
                     note, record_location, verdict, checks, covers, summary, added_by, added_by_name)
                VALUES (%(analysis_id)s, %(requirement_key)s, %(kind)s, %(source)s, %(collection_id)s,
                        %(file_name)s, %(content_version)s, %(note)s, %(record_location)s, %(verdict)s,
                        %(checks)s, %(covers)s, %(summary)s, %(added_by)s, %(added_by_name)s)
                RETURNING {_EVIDENCE_COLUMNS}
            """, {
                **{key: evidence.get(key) for key in (
                    "analysis_id", "requirement_key", "kind", "source", "collection_id", "file_name",
                    "content_version", "note", "record_location", "verdict", "summary", "added_by", "added_by_name",
                )},
                "checks": json.dumps(evidence.get("checks") or []),
                "covers": json.dumps(evidence.get("covers") or []),
            })
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("add_evidence failed for %s: %s", evidence.get("analysis_id"), e)
        return None
    finally:
        conn.close()


def update_evidence_rating(evidence_id: str, rating: Dict[str, Any]) -> bool:
    """Store a new rating of a file (after it changed): verdict, checks,
    covers, summary and the content version it was rated at."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE analysis_evidence
                   SET verdict = %s, checks = %s, covers = %s, summary = %s, content_version = %s
                 WHERE evidence_id = %s
            """, (
                rating["verdict"], json.dumps(rating.get("checks") or []), json.dumps(rating.get("covers") or []),
                rating.get("summary"), rating.get("content_version"), evidence_id,
            ))
            return cur.rowcount == 1
    except Exception as e:
        logger.warning("update_evidence_rating failed for %s: %s", evidence_id, e)
        return False
    finally:
        conn.close()


def delete_evidence(analysis_id: str, requirement_key: str, evidence_id: str) -> bool:
    """Remove one piece of evidence from a requirement. False when it is not
    that requirement's, or the delete failed."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM analysis_evidence WHERE evidence_id = %s AND analysis_id = %s AND requirement_key = %s",
                (evidence_id, analysis_id, requirement_key),
            )
            return cur.rowcount == 1
    except Exception as e:
        logger.warning("delete_evidence failed for %s: %s", evidence_id, e)
        return False
    finally:
        conn.close()


def get_evidence_needs(analysis_id: str, requirement_key: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """{requirement_key: needs} written for the analysis (one requirement's
    when a key is given)."""
    conn = db.get_conn("storage")
    if not conn:
        return {}
    try:
        with conn.cursor() as cur:
            if requirement_key is None:
                cur.execute(
                    "SELECT requirement_key, needs FROM analysis_evidence_needs WHERE analysis_id = %s",
                    (analysis_id,),
                )
            else:
                cur.execute(
                    "SELECT requirement_key, needs FROM analysis_evidence_needs "
                    "WHERE analysis_id = %s AND requirement_key = %s",
                    (analysis_id, requirement_key),
                )
            return {r["requirement_key"]: r["needs"] for r in cur.fetchall()}
    except Exception as e:
        logger.warning("get_evidence_needs failed for %s: %s", analysis_id, e)
        return {}
    finally:
        conn.close()


def save_evidence_needs(analysis_id: str, requirement_key: str, needs: Dict[str, Any]) -> Dict[str, Any]:
    """Store what a requirement needs as proof, once: when two requests write
    it at the same time the first stays and both read it back, so the needs
    an evidence's covers name never change under it."""
    conn = db.get_conn("storage")
    if not conn:
        return needs
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO analysis_evidence_needs (analysis_id, requirement_key, needs)
                VALUES (%s, %s, %s) ON CONFLICT (analysis_id, requirement_key) DO NOTHING
            """, (analysis_id, requirement_key, json.dumps(needs)))
            cur.execute(
                "SELECT needs FROM analysis_evidence_needs WHERE analysis_id = %s AND requirement_key = %s",
                (analysis_id, requirement_key),
            )
            row = cur.fetchone()
        return row["needs"] if row else needs
    except Exception as e:
        logger.warning("save_evidence_needs failed for %s/%s: %s", analysis_id, requirement_key, e)
        return needs
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# analysis_revisions — the AI's suggestions to complete a document (MS-1117)
# ---------------------------------------------------------------------------

_REVISION_COLUMNS = """analysis_id, requirement_key, collection_id, file_name, content_version, headline,
                       suggestions, downloaded_by, downloaded_by_name, downloaded_at, created_by,
                       created_at, updated_at"""


def list_revisions(analysis_id: str, requirement_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """The suggestions written for one requirement (or, without a key, for
    every requirement of the analysis)."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            if requirement_key is None:
                cur.execute(f"SELECT {_REVISION_COLUMNS} FROM analysis_revisions WHERE analysis_id = %s", (analysis_id,))
            else:
                cur.execute(
                    f"SELECT {_REVISION_COLUMNS} FROM analysis_revisions WHERE analysis_id = %s AND requirement_key = %s",
                    (analysis_id, requirement_key),
                )
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        logger.warning("list_revisions failed for %s: %s", analysis_id, e)
        return []
    finally:
        conn.close()


def save_revision(revision: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Store new suggestions for a requirement, replacing any written for an
    earlier version of its document (and the mark of its download). When the
    stored ones are already for this version of this file (written meanwhile
    by another request), they are kept, with the choices made on them, and
    returned instead. None on failure."""
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                INSERT INTO analysis_revisions
                    (analysis_id, requirement_key, collection_id, file_name, content_version, headline,
                     suggestions, created_by)
                VALUES (%(analysis_id)s, %(requirement_key)s, %(collection_id)s, %(file_name)s,
                        %(content_version)s, %(headline)s, %(suggestions)s, %(created_by)s)
                ON CONFLICT (analysis_id, requirement_key) DO UPDATE SET
                    collection_id = EXCLUDED.collection_id, file_name = EXCLUDED.file_name,
                    content_version = EXCLUDED.content_version, headline = EXCLUDED.headline,
                    suggestions = EXCLUDED.suggestions, created_by = EXCLUDED.created_by,
                    downloaded_by = NULL, downloaded_by_name = NULL, downloaded_at = NULL,
                    created_at = now(), updated_at = now()
                 WHERE (analysis_revisions.collection_id, analysis_revisions.file_name,
                        analysis_revisions.content_version)
                       IS DISTINCT FROM (EXCLUDED.collection_id, EXCLUDED.file_name, EXCLUDED.content_version)
                RETURNING {_REVISION_COLUMNS}
            """, {
                **{key: revision.get(key) for key in (
                    "analysis_id", "requirement_key", "collection_id", "file_name", "content_version",
                    "headline", "created_by",
                )},
                "suggestions": json.dumps(revision.get("suggestions") or []),
            })
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    f"SELECT {_REVISION_COLUMNS} FROM analysis_revisions WHERE analysis_id = %s AND requirement_key = %s",
                    (revision.get("analysis_id"), revision.get("requirement_key")),
                )
                row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("save_revision failed for %s: %s", revision.get("analysis_id"), e)
        return None
    finally:
        conn.close()


def change_revision_suggestions(analysis_id: str, requirement_key: str, content_version: str,
                                change: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """Apply `change` (one user choice) to the stored suggestions and store
    the result, with the row locked from read to write: two choices made at
    once are both kept. Only while they are still the ones written for
    `content_version`: suggestions written again for a new version of the
    document never get choices made on the old ones. None when they are not
    (or on failure); an exception raised by `change` is raised again, with
    nothing stored."""
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_REVISION_COLUMNS} FROM analysis_revisions
                 WHERE analysis_id = %s AND requirement_key = %s AND content_version = %s
                   FOR UPDATE
            """, (analysis_id, requirement_key, content_version))
            row = cur.fetchone()
            if row is None:
                conn.rollback()
                return None
            suggestions = change(list(row["suggestions"] or []))
            cur.execute(f"""
                UPDATE analysis_revisions SET suggestions = %s, updated_at = now()
                 WHERE analysis_id = %s AND requirement_key = %s
                RETURNING {_REVISION_COLUMNS}
            """, (json.dumps(suggestions), analysis_id, requirement_key))
            row = cur.fetchone()
        conn.commit()
        return dict(row) if row else None
    except (LookupError, ValueError):
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.warning("change_revision_suggestions failed for %s/%s: %s", analysis_id, requirement_key, e)
        return None
    finally:
        conn.close()


def mark_revision_downloaded(analysis_id: str, requirement_key: str, content_version: str,
                             user_id: str, user_name: str) -> Optional[Dict[str, Any]]:
    """Record who downloaded the document to revise it, and when."""
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                UPDATE analysis_revisions
                   SET downloaded_by = %s, downloaded_by_name = %s, downloaded_at = now(), updated_at = now()
                 WHERE analysis_id = %s AND requirement_key = %s AND content_version = %s
                RETURNING {_REVISION_COLUMNS}
            """, (user_id, user_name, analysis_id, requirement_key, content_version))
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("mark_revision_downloaded failed for %s/%s: %s", analysis_id, requirement_key, e)
        return None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# document_versions: a revised document uploaded to an analysis (MS-1118)
# ---------------------------------------------------------------------------

_VERSION_COLUMNS = """analysis_id, collection_id, file_name, recognition, replaces_collection_id,
                      replaces_file_name, run_id, confirmed_by, confirmed_at, created_at"""


def save_recognised_version(analysis_id: str, collection_id: str, file_name: str,
                            recognition: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Store what the AI read in an uploaded document, before the user
    confirms it. Read again, the newer reading replaces the older; a version
    already confirmed is left as it is and None is returned."""
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                INSERT INTO document_versions (analysis_id, collection_id, file_name, recognition)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (analysis_id, collection_id, file_name) DO UPDATE
                   SET recognition = EXCLUDED.recognition
                 WHERE document_versions.confirmed_at IS NULL
                RETURNING {_VERSION_COLUMNS}
            """, (analysis_id, collection_id, file_name, json.dumps(recognition)))
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("save_recognised_version failed for %s/%s: %s", analysis_id, collection_id, e)
        return None
    finally:
        conn.close()


def get_document_version(analysis_id: str, collection_id: str, file_name: str) -> Optional[Dict[str, Any]]:
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_VERSION_COLUMNS} FROM document_versions
                 WHERE analysis_id = %s AND collection_id = %s AND file_name = %s
            """, (analysis_id, collection_id, file_name))
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("get_document_version failed for %s/%s: %s", analysis_id, collection_id, e)
        return None
    finally:
        conn.close()


def claim_document_version(analysis_id: str, collection_id: str, file_name: str,
                           replaces: Optional[Dict[str, str]], user_id: str) -> bool:
    """Confirm a recognised version, once: False when it was confirmed
    already (by a second click or another tab), so its requirements are
    never rechecked twice. release_document_version undoes it when the
    recheck fails."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE document_versions
                   SET confirmed_at = now(), confirmed_by = %s,
                       replaces_collection_id = %s, replaces_file_name = %s
                 WHERE analysis_id = %s AND collection_id = %s AND file_name = %s AND confirmed_at IS NULL
            """, (user_id, (replaces or {}).get("collection_id"), (replaces or {}).get("file_name"),
                  analysis_id, collection_id, file_name))
            return cur.rowcount == 1
    except Exception as e:
        logger.warning("claim_document_version failed for %s/%s: %s", analysis_id, collection_id, e)
        return False
    finally:
        conn.close()


def release_document_version(analysis_id: str, collection_id: str, file_name: str) -> None:
    conn = db.get_conn("storage")
    if not conn:
        return
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE document_versions
                   SET confirmed_at = NULL, confirmed_by = NULL, replaces_collection_id = NULL, replaces_file_name = NULL
                 WHERE analysis_id = %s AND collection_id = %s AND file_name = %s AND run_id IS NULL
            """, (analysis_id, collection_id, file_name))
    except Exception as e:
        logger.warning("release_document_version failed for %s/%s: %s", analysis_id, collection_id, e)
    finally:
        conn.close()


def finish_document_version(analysis_id: str, collection_id: str, file_name: str, run_id: str) -> bool:
    """The run its requirements were rechecked in: from here on the replaced
    file counts as replaced (replaced_documents)."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE document_versions SET run_id = %s
                 WHERE analysis_id = %s AND collection_id = %s AND file_name = %s
            """, (run_id, analysis_id, collection_id, file_name))
            return cur.rowcount == 1
    except Exception as e:
        logger.warning("finish_document_version failed for %s/%s: %s", analysis_id, collection_id, e)
        return False
    finally:
        conn.close()


def list_document_versions(analysis_id: str) -> List[Dict[str, Any]]:
    """The confirmed, rechecked versions uploaded to an analysis, oldest first."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_VERSION_COLUMNS} FROM document_versions
                 WHERE analysis_id = %s AND confirmed_at IS NOT NULL AND run_id IS NOT NULL
                 ORDER BY confirmed_at
            """, (analysis_id,))
            return [dict(r) for r in cur.fetchall()]
    except Exception as e:
        logger.warning("list_document_versions failed for %s: %s", analysis_id, e)
        return []
    finally:
        conn.close()


def replaced_documents(collection_ids: List[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """{(collection_id, file_name): the version that replaced it} for files
    in these collections that a confirmed, rechecked upload replaced."""
    ids = [cid for cid in dict.fromkeys(collection_ids) if cid]
    if not ids:
        return {}
    conn = db.get_conn("storage")
    if not conn:
        return {}
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_VERSION_COLUMNS} FROM document_versions
                 WHERE replaces_collection_id = ANY(%s) AND confirmed_at IS NOT NULL AND run_id IS NOT NULL
                 ORDER BY confirmed_at
            """, (ids,))
            rows = cur.fetchall()
        return {(r["replaces_collection_id"], r["replaces_file_name"]): dict(r) for r in rows}
    except Exception as e:
        logger.warning("replaced_documents failed: %s", e)
        return {}
    finally:
        conn.close()


def set_item_evidence_outcome(run_id: str, item_id: int, outcome: Optional[Dict[str, Any]]) -> bool:
    """Store the status an item's evidence leaves it at (None: no evidence)."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE gap_analysis_items SET evidence_outcome = %s WHERE run_id = %s AND id = %s",
                (json.dumps(outcome) if outcome else None, run_id, item_id),
            )
            return cur.rowcount == 1
    except Exception as e:
        logger.warning("set_item_evidence_outcome failed for %s/%s: %s", run_id, item_id, e)
        return False
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# skills — user-uploaded skill instructions (MS-251)
# Visibility is derived, not stored: a "team" skill belongs to the admin who
# uploaded it and is visible to every account that admin created
# (users.created_by), so there is no separate assignment table to keep in sync.
# ---------------------------------------------------------------------------

def _team_admin_id(user_id: str, is_admin: bool) -> Optional[str]:
    """Which admin's team skills this user can see: their own id if they are an
    admin, otherwise users.created_by. Looked up rather than read off the JWT —
    the token (router/auth.py) carries no created_by, and widening it would log
    every active session out."""
    if is_admin:
        return user_id
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT created_by FROM users WHERE user_id = %s", (user_id,))
            row = cur.fetchone()
        return row["created_by"] if row else None
    except Exception as e:
        logger.warning("_team_admin_id failed for %s: %s", user_id, e)
        return None
    finally:
        conn.close()


def create_skill(
    skill_id: str,
    name: str,
    slash_command: str,
    instruction: str,
    owner_id: str,
    description: str = "",
    scope: str = "personal",
) -> bool:
    conn = db.get_conn("storage")
    if not conn:
        logger.warning("create_skill: no DB connection, skipping insert")
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO skills
                    (skill_id, name, slash_command, description, instruction, scope, owner_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (skill_id, name, slash_command, description, instruction, scope, owner_id))
        logger.info("Created skill: %s (scope=%s, owner=%s)", skill_id, scope, owner_id)
        return True
    except Exception as e:
        logger.warning("create_skill failed: %s", e)
        return False
    finally:
        conn.close()


def list_skills_for_user(user_id: str, is_admin: bool) -> List[Dict[str, Any]]:
    """Skills this account may use: its own personal ones, plus the team skills
    of the admin it belongs to."""
    admin_id = _team_admin_id(user_id, is_admin)
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT skill_id, name, slash_command, description, instruction,
                       scope, owner_id, created_at, updated_at
                FROM skills
                WHERE (scope = 'personal' AND owner_id = %s)
                   OR (scope = 'team' AND owner_id = %s)
                ORDER BY created_at DESC
            """, (user_id, admin_id))
            rows = cur.fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning("list_skills_for_user failed for %s: %s", user_id, e)
        return []
    finally:
        conn.close()


def get_skill_for_user(skill_id: str, user_id: str, is_admin: bool) -> Optional[Dict[str, Any]]:
    """One skill, but only if this account may use it — same visibility rule as
    list_skills_for_user. Returns None when it does not exist OR is not visible,
    so callers cannot tell the two apart."""
    admin_id = _team_admin_id(user_id, is_admin)
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT skill_id, name, slash_command, description, instruction,
                       scope, owner_id, created_at, updated_at
                FROM skills
                WHERE skill_id = %s
                  AND ((scope = 'personal' AND owner_id = %s)
                    OR (scope = 'team' AND owner_id = %s))
            """, (skill_id, user_id, admin_id))
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("get_skill_for_user failed for %s: %s", skill_id, e)
        return None
    finally:
        conn.close()


def update_skill(skill_id: str, owner_id: str, fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Partial update, owner-only. Returns the updated row, or None if the skill
    does not exist or belongs to someone else."""
    allowed = ("name", "slash_command", "description", "instruction", "scope")
    sets = [(k, v) for k, v in fields.items() if k in allowed and v is not None]
    if not sets:
        return None
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        assignments = ", ".join(f"{k} = %s" for k, _ in sets)
        params = [v for _, v in sets] + [skill_id, owner_id]
        with conn.cursor() as cur:
            cur.execute(f"""
                UPDATE skills SET {assignments}, updated_at = now()
                WHERE skill_id = %s AND owner_id = %s
                RETURNING skill_id, name, slash_command, description, instruction,
                          scope, owner_id, created_at, updated_at
            """, params)
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("update_skill failed for %s: %s", skill_id, e)
        return None
    finally:
        conn.close()


def delete_skill(skill_id: str, owner_id: str) -> bool:
    """Owner-only hard delete, matching how collections and gap-analysis runs are
    removed. Returns False when nothing matched (missing, or not the owner)."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM skills WHERE skill_id = %s AND owner_id = %s",
                (skill_id, owner_id),
            )
            deleted = cur.rowcount
        return deleted > 0
    except Exception as e:
        logger.warning("delete_skill failed for %s: %s", skill_id, e)
        return False
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# chat collections (kind='chat' rows in the unified `collections` table)
# ---------------------------------------------------------------------------

def register_chat_collection(
    collection_id: str,
    file_name: str,
    platform: str,
    message_count: int,
    participants: List[str],
    date_range: Optional[Dict[str, Any]],
    keywords: Optional[List[str]] = None,
    storage_paths: Optional[List[str]] = None,
    owner_id: Optional[str] = None,
    size_bytes: int = 0,
    replace_size: bool = False,
) -> bool:
    """`replace_size`: a collection rebuilt under the same id (a Telegram re-sync
    with a shorter range) takes the new size, which may be smaller. Otherwise the
    larger of the old and new size stays."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    metadata = {
        "platform": platform,
        "participants": participants or [],
        "date_range": date_range,
        "keywords": keywords or [],
    }
    size_on_conflict = "EXCLUDED.size_bytes" if replace_size else "GREATEST(EXCLUDED.size_bytes, collections.size_bytes)"
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                INSERT INTO collections
                    (collection_id, kind, file_names, item_count, storage_paths, metadata, owner_id, size_bytes)
                VALUES (%s, 'chat', %s, %s, %s, %s, %s, %s)
                ON CONFLICT (collection_id) DO UPDATE SET
                    file_names    = EXCLUDED.file_names,
                    item_count    = EXCLUDED.item_count,
                    storage_paths = EXCLUDED.storage_paths,
                    metadata      = EXCLUDED.metadata,
                    owner_id      = COALESCE(EXCLUDED.owner_id, collections.owner_id),
                    size_bytes    = {size_on_conflict},
                    updated_at    = now()
            """, (
                collection_id, [file_name], message_count,
                storage_paths or [],
                json.dumps(metadata),
                owner_id, size_bytes,
            ))
        logger.info("Registered chat collection: %s", collection_id)
        return True
    except Exception as e:
        logger.warning("register_chat_collection failed: %s", e)
        return False
    finally:
        conn.close()


def get_chat_collection_size(collection_id: str) -> int:
    """Bytes a chat collection counts for in the storage quota; 0 when it has no
    row yet or the database is unreachable."""
    conn = db.get_conn("storage")
    if not conn:
        return 0
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT size_bytes FROM collections WHERE collection_id = %s AND kind = 'chat'",
                (collection_id,),
            )
            row = cur.fetchone()
        return int(row["size_bytes"] or 0) if row else 0
    except Exception as e:
        logger.warning("get_chat_collection_size failed: %s", e)
        return 0
    finally:
        conn.close()


def list_chat_collections(owner_id: str) -> List[Dict[str, Any]]:
    """The chat collections `owner_id` added. Chats are private to whoever added
    them (MS-913): never listed for anyone else, admins included, and a row
    with no owner is listed for nobody."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_COLLECTIONS_SELECT}
                FROM collections WHERE kind = 'chat' AND owner_id = %s ORDER BY created_at DESC
            """, (owner_id,))
            rows = cur.fetchall()
            telegram_collection_ids = set()
            if any((row.get("metadata") or {}).get("platform") == "telegram" for row in rows):
                try:
                    cur.execute("""
                        SELECT to_regclass('telegram_connections') AS connections,
                               to_regclass('telegram_selected_chats') AS selected_chats
                    """)
                    tables = cur.fetchone()
                    if tables["connections"] and tables["selected_chats"]:
                        cur.execute("""
                            SELECT DISTINCT selected.chat_collection_id
                            FROM telegram_selected_chats AS selected
                            JOIN telegram_connections AS connection
                              ON connection.connection_id = selected.connection_id
                            WHERE connection.status = 'active'
                              AND connection.user_id = %s
                              AND selected.status = 'active'
                              AND selected.chat_collection_id IS NOT NULL
                        """, (owner_id,))
                        telegram_collection_ids = {row["chat_collection_id"] for row in cur.fetchall()}
                except Exception as e:
                    logger.warning("Telegram source status lookup failed: %s", e)
        collections = [_chat_row_from_unified(dict(row)) for row in rows]
        # A synced Telegram index may outlive its connection. Keep the data,
        # but never advertise or query it as an active source after unlinking.
        for collection in collections:
            if (collection["platform"] == "telegram"
                    and collection["collection_id"] not in telegram_collection_ids):
                collection["status"] = "inactive"
        return collections
    except Exception as e:
        logger.warning("list_chat_collections failed: %s", e)
        return []
    finally:
        conn.close()


def list_owned_active_chat_collection_ids() -> List[str]:
    """Every active chat whose owner is a DocuLens user, whoever it is.
    Housekeeping only (prefetching indexes, the health count): what a question
    searches is the asker's own chats, list_chat_collections(owner_id)."""
    conn = db.get_conn("storage")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT c.collection_id FROM collections AS c
                JOIN users AS u ON u.user_id = c.owner_id
                WHERE c.kind = 'chat' AND c.status = 'active'
            """)
            return [row["collection_id"] for row in cur.fetchall()]
    except Exception as e:
        logger.warning("list_owned_active_chat_collection_ids failed: %s", e)
        return []
    finally:
        conn.close()


def get_chat_collection(collection_id: str, owner_id: str) -> Optional[Dict[str, Any]]:
    """The chat collection, only if `owner_id` added it; someone else's reads as not found."""
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_COLLECTIONS_SELECT}
                FROM collections WHERE collection_id = %s AND kind = 'chat' AND owner_id = %s
            """, (collection_id, owner_id))
            row = cur.fetchone()
        return _chat_row_from_unified(dict(row)) if row else None
    except Exception as e:
        logger.warning("get_chat_collection failed for %s: %s", collection_id, e)
        return None
    finally:
        conn.close()


def set_chat_collection_status(collection_id: str, active: bool, owner_id: str) -> bool:
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE collections SET status = %s, updated_at = now()
                WHERE collection_id = %s AND kind = 'chat' AND owner_id = %s
                """,
                ("active" if active else "inactive", collection_id, owner_id),
            )
            updated = cur.rowcount > 0
        return updated
    except Exception as e:
        logger.warning("set_chat_collection_status failed for %s: %s", collection_id, e)
        return False
    finally:
        conn.close()


def delete_chat_collection_from_db(collection_id: str, owner_id: Optional[str]) -> bool:
    """Deletes the chat collection if `owner_id` added it (None: a row with no
    owner, see scripts/delete_ownerless_chats.py). True only when a row was
    deleted. Storage files are cleaned up too, also for an id with no row at
    all (left over), but never while the row belongs to someone else."""
    removed = False
    someone_elses = False
    conn = db.get_conn("storage")
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM collections
                    WHERE collection_id = %s AND kind = 'chat' AND owner_id IS NOT DISTINCT FROM %s
                    """,
                    (collection_id, owner_id),
                )
                removed = cur.rowcount > 0
                if not removed:
                    cur.execute("SELECT 1 FROM collections WHERE collection_id = %s", (collection_id,))
                    someone_elses = cur.fetchone() is not None
        except Exception as e:
            logger.warning("delete chat row failed: %s", e)
            return False
        finally:
            conn.close()
    if someone_elses:
        return False
    s3 = _s3_client()
    if s3:
        for bucket in (_CHAT_UPLOADS_BUCKET, _CHAT_INDICES_BUCKET):
            try:
                resp = s3.list_objects_v2(Bucket=bucket, Prefix=f"{collection_id}/")
                for obj in resp.get("Contents", []):
                    s3.delete_object(Bucket=bucket, Key=obj["Key"])
            except Exception as e:
                logger.warning("Chat S3 delete failed (%s): %s", bucket, e)
    logger.info("Deleted chat collection: %s (row existed: %s)", collection_id, removed)
    return removed


# ---------------------------------------------------------------------------
# folders — group `collections` rows for the Files tab (MS-274/MS-557)
# Owner-scoped like collections themselves; there is no workspace/team table
# to attach to (see _team_admin_id above for why "team" is derived, not
# stored). Root is level 0; folders may occupy levels 1 through 3.
# ---------------------------------------------------------------------------

MAX_FOLDER_DEPTH = 3


class FolderHierarchyError(ValueError):
    """The requested parent would produce an invalid folder hierarchy."""


def _validate_folder_parent(
    folders: List[Dict[str, Any]], folder_id: str, parent_folder_id: Optional[str]
) -> None:
    by_id = {folder["folder_id"]: folder for folder in folders}
    parent_depth = 0
    current_id = parent_folder_id
    visited = {folder_id}
    while current_id is not None:
        if current_id in visited:
            raise FolderHierarchyError("A folder cannot contain itself")
        visited.add(current_id)
        parent = by_id.get(current_id)
        if parent is None:
            raise FolderHierarchyError("Parent folder not found")
        parent_depth += 1
        current_id = parent.get("parent_folder_id")

    children: Dict[str, List[str]] = {}
    for folder in folders:
        parent_id = folder.get("parent_folder_id")
        if parent_id is not None:
            children.setdefault(parent_id, []).append(folder["folder_id"])

    def subtree_height(node_id: str, path: set[str]) -> int:
        if node_id in path:
            raise FolderHierarchyError("Folder hierarchy contains a cycle")
        next_path = path | {node_id}
        return 1 + max(
            (subtree_height(child_id, next_path) for child_id in children.get(node_id, [])),
            default=0,
        )

    height = subtree_height(folder_id, set()) if folder_id in by_id else 1
    if parent_depth + height > MAX_FOLDER_DEPTH:
        raise FolderHierarchyError(f"Folders can be at most {MAX_FOLDER_DEPTH} levels deep")


def create_folder(
    folder_id: str, name: str, owner_id: str, parent_folder_id: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    conn = db.get_conn("storage")
    if not conn:
        logger.warning("create_folder: no DB connection, skipping insert")
        return None
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(
                "SELECT folder_id, parent_folder_id FROM folders WHERE owner_id = %s FOR UPDATE",
                (owner_id,),
            )
            _validate_folder_parent(cur.fetchall(), folder_id, parent_folder_id)
            cur.execute("""
                INSERT INTO folders (folder_id, name, owner_id, parent_folder_id)
                VALUES (%s, %s, %s, %s)
                RETURNING folder_id, name, owner_id, parent_folder_id, created_at, updated_at
            """, (folder_id, name, owner_id, parent_folder_id))
            row = cur.fetchone()
        conn.commit()
        logger.info("Created folder: %s (owner=%s)", folder_id, owner_id)
        return dict(row) if row else None
    except FolderHierarchyError:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.warning("create_folder failed: %s", e)
        return None
    finally:
        conn.close()


def list_folders_for_user(user_id: str, is_admin: bool, strict: bool = False) -> List[Dict[str, Any]]:
    """Folders a given user is allowed to see: all of them for admins, only
    their own (owner_id match) for everyone else, the same rule as collections.

    strict: raise instead of returning [] when the database fails, for a caller
    that must not mistake a failure for "this user has no folders" (MS-1181)."""
    conn = db.get_conn("storage")
    if not conn:
        if strict:
            raise RuntimeError("list_folders_for_user: no storage connection")
        return []
    try:
        with conn.cursor() as cur:
            if is_admin:
                cur.execute("""
                    SELECT folder_id, name, owner_id, parent_folder_id, created_at, updated_at
                    FROM folders ORDER BY created_at DESC
                """)
            else:
                cur.execute("""
                    SELECT folder_id, name, owner_id, parent_folder_id, created_at, updated_at
                    FROM folders WHERE owner_id = %s ORDER BY created_at DESC
                """, (user_id,))
            rows = cur.fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.warning("list_folders_for_user failed: %s", e)
        if strict:
            raise
        return []
    finally:
        conn.close()


def get_user_names(user_ids: List[str]) -> Dict[str, str]:
    """user_id -> name, or email when the user set no name. Users that don't
    exist are left out; a database failure gives {}."""
    if not user_ids:
        return {}
    conn = db.get_conn("storage")
    if not conn:
        return {}
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT user_id, COALESCE(NULLIF(name, ''), email) AS label FROM users WHERE user_id = ANY(%s)",
                (list(user_ids),),
            )
            return {r["user_id"]: r["label"] for r in cur.fetchall()}
    except Exception as e:
        logger.warning("get_user_names failed: %s", e)
        return {}
    finally:
        conn.close()


def get_folder(folder_id: str) -> Optional[Dict[str, Any]]:
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT folder_id, name, owner_id, parent_folder_id, created_at, updated_at
                FROM folders WHERE folder_id = %s
            """, (folder_id,))
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("get_folder failed for %s: %s", folder_id, e)
        return None
    finally:
        conn.close()


def rename_folder(
    folder_id: str, name: str, parent_folder_id: Optional[str]
) -> Optional[Dict[str, Any]]:
    conn = db.get_conn("storage")
    if not conn:
        return None
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(
                "SELECT folder_id, owner_id FROM folders WHERE folder_id = %s FOR UPDATE",
                (folder_id,),
            )
            existing = cur.fetchone()
            if not existing:
                conn.rollback()
                return None
            cur.execute(
                "SELECT folder_id, parent_folder_id FROM folders WHERE owner_id = %s FOR UPDATE",
                (existing["owner_id"],),
            )
            _validate_folder_parent(cur.fetchall(), folder_id, parent_folder_id)
            cur.execute("""
                UPDATE folders SET name = %s, parent_folder_id = %s, updated_at = now()
                WHERE folder_id = %s
                RETURNING folder_id, name, owner_id, parent_folder_id, created_at, updated_at
            """, (name, parent_folder_id, folder_id))
            row = cur.fetchone()
        conn.commit()
        return dict(row) if row else None
    except FolderHierarchyError:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.warning("rename_folder failed for %s: %s", folder_id, e)
        return None
    finally:
        conn.close()


def delete_folder(folder_id: str) -> bool:
    """Move direct children and files to the parent before deleting a folder."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute(
                "SELECT parent_folder_id FROM folders WHERE folder_id = %s FOR UPDATE",
                (folder_id,),
            )
            row = cur.fetchone()
            if not row:
                conn.rollback()
                return False
            parent_folder_id = row["parent_folder_id"]
            cur.execute(
                "UPDATE folders SET parent_folder_id = %s, updated_at = now() WHERE parent_folder_id = %s",
                (parent_folder_id, folder_id),
            )
            cur.execute(
                "UPDATE collections SET folder_id = %s, updated_at = now() WHERE folder_id = %s",
                (parent_folder_id, folder_id),
            )
            cur.execute("DELETE FROM folders WHERE folder_id = %s", (folder_id,))
            deleted = cur.rowcount > 0
        conn.commit()
        return deleted
    except Exception as e:
        conn.rollback()
        logger.warning("delete_folder failed for %s: %s", folder_id, e)
        return False
    finally:
        conn.close()


def set_collection_folder(collection_id: str, folder_id: Optional[str]) -> bool:
    """Move (or unassign, when folder_id is None) a collection — works for
    either kind, since folder_id lives on the unified `collections` table.
    Which kinds a caller is allowed to move is enforced by the router layer
    (owner-gated for pdf, admin-gated for chat), not here."""
    conn = db.get_conn("storage")
    if not conn:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE collections SET folder_id = %s, updated_at = now() WHERE collection_id = %s",
                (folder_id, collection_id),
            )
            updated = cur.rowcount > 0
        return updated
    except Exception as e:
        logger.warning("set_collection_folder failed for %s: %s", collection_id, e)
        return False
    finally:
        conn.close()
