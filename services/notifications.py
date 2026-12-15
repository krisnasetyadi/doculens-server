# services/notifications.py
"""
MS-1120: the bell in the header. A notification tells one user that
something they started has finished, so they can leave the page while it
runs:

- analysis_done: to whoever started a check (a new analysis or "Check
  again") when it finishes: "N things to do", opening the results.
- recheck_done: to whoever uploaded a new version (MS-1118) when the
  requirements that use it were checked again: which items changed status,
  opening the results.

Only finished runs notify; a failed one keeps the error the page shows.
A notification is read once clicked, or once its result page is opened.

The client keeps a server-sent event stream open (stream): each worker
looks in the database for the user's new rows every few seconds, so it
works whichever worker the run finished on. The stream ends after a while
and the client reconnects, which also keeps proxies from cutting it.
"""
import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

import db
from models import Notification, NotificationList, NotificationReadRequest, UserRecord

logger = logging.getLogger(__name__)

ANALYSIS_DONE = "analysis_done"
RECHECK_DONE = "recheck_done"

# The bell's list.
LIST_LIMIT = 20
# recheck_done names this many changed items, then "+N more".
CHANGED_SHOWN = 3

# The stream: how often it looks for new rows, how often it says it is
# alive (proxies close a quiet connection), and when it ends for the client
# to reconnect.
STREAM_CHECK_SECONDS = 5
STREAM_HEARTBEAT_SECONDS = 20
STREAM_MAX_SECONDS = 15 * 60
# The account is checked again this often while the stream is open: a user
# switched off meanwhile stops receiving events.
STREAM_USER_CHECK_SECONDS = 60
# Ids are handed out before commit, so a row can become visible after a
# higher one was sent: each check also looks this far back for rows not sent.
STREAM_LOOKBACK_SECONDS = 60

STATUS_LABEL = {
    "done": "Done",
    "incomplete": "Incomplete",
    "missing": "Missing",
    "needs_decision": "Needs your decision",
    "not_applicable": "Not applicable",
    "not_checked": "Not checked",
}
TODO_STATUSES = ("missing", "incomplete", "needs_decision")


# ---------------------------------------------------------------------------
# What a notification says
# ---------------------------------------------------------------------------

def things_to_do(summary: Dict[str, int]) -> str:
    """"N things to do", as the results page counts them."""
    n = sum(int(summary.get(status) or 0) for status in TODO_STATUSES)
    return "1 thing to do" if n == 1 else f"{n} things to do"


def analysis_done_message(run: Dict[str, Any], summary: Dict[str, int]) -> Dict[str, Any]:
    name = run.get("goal") or run.get("framework_name") or "Your analysis"
    return {
        "kind": ANALYSIS_DONE,
        "title": f"Analysis finished: {name}",
        "body": things_to_do(summary),
        "link": f"/analysis/{run['run_id']}",
        "payload": {"run_id": run["run_id"], "analysis_id": run.get("analysis_id"), "summary": summary},
    }


def recheck_done_message(run: Dict[str, Any]) -> Dict[str, Any]:
    """The items whose status changed, the first few by name."""
    recheck = run.get("recheck") or {}
    document = (recheck.get("document") or {}).get("label") or (recheck.get("document") or {}).get("file_name") or "a new version"
    changed = [m for m in recheck.get("rechecked") or [] if m.get("status") != m.get("previous_status")]
    lines = [_moved(m) for m in changed[:CHANGED_SHOWN]]
    if len(changed) > CHANGED_SHOWN:
        lines.append(f"+{len(changed) - CHANGED_SHOWN} more")
    return {
        "kind": RECHECK_DONE,
        "title": f"Rechecked after {document} was uploaded",
        "body": "; ".join(lines) if lines else "No requirement changed",
        "link": f"/analysis/{run['run_id']}",
        "payload": {"run_id": run["run_id"], "analysis_id": run.get("analysis_id"), "changed": changed},
    }


def _moved(move: Dict[str, Any]) -> str:
    name = move.get("code") or move.get("label") or move.get("requirement_key") or "A requirement"
    before = STATUS_LABEL.get(move.get("previous_status") or "", "Not checked")
    after = STATUS_LABEL.get(move.get("status") or "", move.get("status") or "")
    return f"{name} {before} → {after}"


# ---------------------------------------------------------------------------
# Storing and reading
# ---------------------------------------------------------------------------

_COLUMNS = "id, notification_id, kind, title, body, link, payload, read_at, created_at"


def create(user_id: str, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Store one notification. Never raises: a notification that could not
    be stored must not fail the run it is about."""
    conn = db.get_conn("notifications")
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                INSERT INTO notifications (user_id, kind, title, body, link, payload)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING {_COLUMNS}
            """, (user_id, message["kind"], message["title"], message["body"], message.get("link"),
                  json.dumps(message.get("payload") or {})))
            row = cur.fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.warning("notifications: storing %s for %s failed: %s", message.get("kind"), user_id, e)
        return None
    finally:
        conn.close()


def notify(user_id: str, build: Callable[..., Dict[str, Any]], *args) -> None:
    """Build and store a notification; any failure is only logged."""
    try:
        create(user_id, build(*args))
    except Exception as e:
        logger.warning("notifications: building a notification failed: %s", e)


def _rows(user_id: str, after_id: Optional[int] = None, limit: int = LIST_LIMIT) -> List[Dict[str, Any]]:
    conn = db.get_conn("notifications")
    if not conn:
        return []
    try:
        with conn.cursor() as cur:
            if after_id is None:
                cur.execute(f"SELECT {_COLUMNS} FROM notifications WHERE user_id = %s ORDER BY id DESC LIMIT %s",
                            (user_id, limit))
            else:
                # Newer than the last one sent, and recent ones a late commit may have hidden.
                cur.execute(f"""
                    SELECT {_COLUMNS} FROM notifications
                     WHERE user_id = %s
                       AND (id > %s OR created_at > now() - make_interval(secs => %s))
                     ORDER BY id ASC LIMIT %s
                """, (user_id, after_id, STREAM_LOOKBACK_SECONDS, limit))
            return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _is_active(user_id: str) -> bool:
    """The account still exists and is switched on."""
    conn = db.get_conn("notifications")
    if not conn:
        return True  # can't tell: keep the stream, the next check tries again
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT is_active FROM users WHERE user_id = %s", (user_id,))
            row = cur.fetchone()
        return bool(row and row["is_active"])
    finally:
        conn.close()


def _unread_count(user_id: str) -> int:
    conn = db.get_conn("notifications")
    if not conn:
        return 0
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) AS n FROM notifications WHERE user_id = %s AND read_at IS NULL", (user_id,))
            return int(cur.fetchone()["n"])
    finally:
        conn.close()


def _latest_id(user_id: str) -> int:
    rows = _rows(user_id, limit=1)
    return int(rows[0]["id"]) if rows else 0


def _present(row: Dict[str, Any]) -> Notification:
    return Notification(
        notification_id=row["notification_id"], kind=row["kind"], title=row["title"], body=row["body"],
        link=row.get("link"), payload=row.get("payload") or {}, read=row.get("read_at") is not None,
        created_at=row["created_at"],
    )


# ---------------------------------------------------------------------------
# The endpoints
# ---------------------------------------------------------------------------

async def list_notifications(user: UserRecord) -> NotificationList:
    rows = await asyncio.to_thread(_rows, user.user_id)
    unread = await asyncio.to_thread(_unread_count, user.user_id)
    return NotificationList(items=[_present(r) for r in rows], unread_count=unread)


async def mark_read(body: NotificationReadRequest, user: UserRecord) -> NotificationList:
    """Mark the given notifications read, or every one that opens this run
    (the result page was opened). Only the user's own are touched."""
    await asyncio.to_thread(_mark_read, user.user_id, body.notification_ids, body.run_id)
    return await list_notifications(user)


async def mark_all_read(user: UserRecord) -> NotificationList:
    await asyncio.to_thread(_mark_read, user.user_id, None, None, True)
    return await list_notifications(user)


def _mark_read(user_id: str, ids: Optional[List[str]], run_id: Optional[str], everything: bool = False) -> None:
    if not everything and not ids and not run_id:
        return
    conn = db.get_conn("notifications")
    if not conn:
        return
    try:
        with conn.cursor() as cur:
            if everything:
                cur.execute("UPDATE notifications SET read_at = now() WHERE user_id = %s AND read_at IS NULL", (user_id,))
            else:
                cur.execute("""
                    UPDATE notifications SET read_at = now()
                     WHERE user_id = %s AND read_at IS NULL
                       AND (notification_id = ANY(%s) OR (%s::text IS NOT NULL AND payload->>'run_id' = %s))
                """, (user_id, ids or [], run_id, run_id))
    finally:
        conn.close()


def _event(name: str, data: Dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data, default=str)}\n\n"


async def stream(user: UserRecord, is_disconnected: Callable[[], Any]) -> AsyncIterator[str]:
    """Server-sent events for one user: "ready" with the unread count, then
    each new notification as it is stored, a comment line now and then to
    keep the connection open, and an end after STREAM_MAX_SECONDS (the
    client reconnects, and reloads the list, so nothing is missed)."""
    last_id = await asyncio.to_thread(_latest_id, user.user_id)
    # Rows already there or already sent: the look-back must not send them again.
    sent = {int(r["id"]) for r in await asyncio.to_thread(_rows, user.user_id, last_id)}
    yield _event("ready", {"unread_count": await asyncio.to_thread(_unread_count, user.user_id)})
    started = last_beat = last_user_check = time.monotonic()
    while time.monotonic() - started < STREAM_MAX_SECONDS:
        await asyncio.sleep(STREAM_CHECK_SECONDS)
        if await is_disconnected():
            return
        if time.monotonic() - last_user_check >= STREAM_USER_CHECK_SECONDS:
            last_user_check = time.monotonic()
            if not await asyncio.to_thread(_is_active, user.user_id):
                return
        try:
            rows = [r for r in await asyncio.to_thread(_rows, user.user_id, last_id) if int(r["id"]) not in sent]
        except Exception as e:
            logger.warning("notifications: stream check failed for %s: %s", user.user_id, e)
            rows = []
        for row in rows:
            sent.add(int(row["id"]))
            last_id = max(last_id, int(row["id"]))
            yield _event("notification", _present(row).model_dump(mode="json"))
        if rows:
            last_beat = time.monotonic()
        elif time.monotonic() - last_beat >= STREAM_HEARTBEAT_SECONDS:
            last_beat = time.monotonic()
            yield ": ping\n\n"
