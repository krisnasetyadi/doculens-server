# schema/notifications.py
"""Tables owned by router/notifications.py (MS-1120)."""

import logging

logger = logging.getLogger(__name__)

_tables_ensured = False


def ensure(conn) -> None:
    """The bell's notifications: one row per message to one user. `kind`
    says what happened (analysis_done, recheck_done), `link` is the page it
    opens, `payload` what the client needs to show it; read_at is set when
    the user clicks it or opens that page."""
    global _tables_ensured
    if _tables_ensured:
        return
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS notifications (
                    id               BIGSERIAL   PRIMARY KEY,
                    notification_id  TEXT        NOT NULL UNIQUE DEFAULT gen_random_uuid()::text,
                    user_id          TEXT        NOT NULL,
                    kind             TEXT        NOT NULL,
                    title            TEXT        NOT NULL DEFAULT '',
                    body             TEXT        NOT NULL DEFAULT '',
                    link             TEXT,
                    payload          JSONB       NOT NULL DEFAULT '{}'::jsonb,
                    read_at          TIMESTAMPTZ,
                    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                -- The bell's list and the stream: a user's newest first, and what came after an id.
                CREATE INDEX IF NOT EXISTS idx_notifications_user
                    ON notifications (user_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_notifications_unread
                    ON notifications (user_id) WHERE read_at IS NULL;
            """)
        _tables_ensured = True
        logger.info("notifications: Schema ensured successfully.")
    except Exception as e:
        logger.warning("notifications: ensure tables failed: %s", e)
        raise
