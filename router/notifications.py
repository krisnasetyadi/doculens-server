# router/notifications.py
"""The bell in the header (MS-1120): the user's notifications, marking them
read, and a server-sent event stream of new ones. Rules in
services/notifications.py."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from models import NotificationList, NotificationReadRequest, UserRecord
from services import notifications as notifications_service
from services.auth import get_current_user

router = APIRouter()


@router.get("/notifications", response_model=NotificationList)
async def list_notifications(user: UserRecord = Depends(get_current_user)):
    """The user's latest notifications, newest first, and how many are unread."""
    return await notifications_service.list_notifications(user)


@router.post("/notifications/read", response_model=NotificationList)
async def mark_notifications_read(body: NotificationReadRequest, user: UserRecord = Depends(get_current_user)):
    """Mark these notifications read, or every one that opens `run_id`."""
    return await notifications_service.mark_read(body, user)


@router.post("/notifications/read-all", response_model=NotificationList)
async def mark_all_notifications_read(user: UserRecord = Depends(get_current_user)):
    return await notifications_service.mark_all_read(user)


@router.get("/notifications/stream")
async def stream_notifications(request: Request, user: UserRecord = Depends(get_current_user)):
    """Server-sent events: "ready", then each new notification as it arrives."""
    return StreamingResponse(
        notifications_service.stream(user, request.is_disconnected),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
