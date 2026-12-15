"""MS-1120: the bell in the header. What analysis_done and recheck_done
say (services/notifications.py), the endpoints, the event stream, and that
a finished check notifies whoever started it. The endpoint tests run
against real SQL in a throwaway schema (testing_db) and are skipped when no
database is reachable."""

import asyncio
import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("JWT_SECRET", "ms657-local-test-secret-not-for-production")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from router import notifications as notifications_router
from services import notifications
from services.auth import get_current_user
from tests.test_compliance import ComplianceTestCase, user
from tests.testing_db import IsolatedSchemaTestCase

RUN = {"run_id": "run-1", "analysis_id": "an-1", "goal": "ISO 27001 audit", "framework_name": "ISO 27001"}


def move(code, before, after):
    return {"requirement_key": code, "code": code, "label": code, "previous_status": before, "status": after}


class MessagesTest(unittest.TestCase):
    def test_analysis_done_says_how_many_things_to_do(self):
        message = notifications.analysis_done_message(RUN, {"done": 3, "incomplete": 5, "missing": 2, "needs_decision": 1})
        self.assertEqual((message["kind"], message["title"], message["body"], message["link"]),
                         ("analysis_done", "Analysis finished: ISO 27001 audit", "8 things to do", "/analysis/run-1"))
        self.assertEqual(notifications.analysis_done_message(RUN, {"incomplete": 1})["body"], "1 thing to do")
        self.assertEqual(notifications.analysis_done_message({"run_id": "r"}, {})["title"], "Analysis finished: Your analysis")

    def test_recheck_done_lists_what_changed(self):
        run = {**RUN, "recheck": {"document": {"label": "Prosedur Backup", "file_name": "p.pdf"}, "rechecked": [
            move("A.8.13", "incomplete", "done"), move("A.5.1", "done", "done"), move("A.5.2", "missing", "incomplete"),
            move("A.5.3", "incomplete", "done"), move("A.5.4", None, "done"),
        ]}}
        message = notifications.recheck_done_message(run)
        self.assertEqual(message["title"], "Rechecked after Prosedur Backup was uploaded")
        self.assertEqual(message["body"], "A.8.13 Incomplete → Done; A.5.2 Missing → Incomplete; A.5.3 Incomplete → Done; +1 more")
        self.assertEqual(len(message["payload"]["changed"]), 4)  # unchanged A.5.1 left out
        nothing = notifications.recheck_done_message({**RUN, "recheck": {"rechecked": [move("A.5.1", "done", "done")]}})
        self.assertEqual((nothing["title"], nothing["body"]), ("Rechecked after a new version was uploaded", "No requirement changed"))

    def test_a_notification_that_cannot_be_stored_or_built_fails_nothing(self):
        with patch.object(notifications.db, "get_conn", return_value=None):
            self.assertIsNone(notifications.create("u1", notifications.analysis_done_message(RUN, {})))
        notifications.notify("u1", lambda: 1 / 0)  # only logged


class NotificationsEndpointTest(IsolatedSchemaTestCase):
    def setUp(self):
        self.me, self.other = user(), user()

    def client(self, who):
        app = FastAPI()
        app.include_router(notifications_router.router, prefix="/api/v1")
        app.dependency_overrides[get_current_user] = lambda: who
        return TestClient(app)

    def add(self, who, run_id="run-1"):
        return notifications.create(who.user_id, notifications.analysis_done_message({**RUN, "run_id": run_id}, {"missing": 2}))

    def test_the_bell_lists_ones_own_newest_first(self):
        first, second = self.add(self.me, "run-1"), self.add(self.me, "run-2")
        self.add(self.other)
        body = self.client(self.me).get("/api/v1/notifications").json()
        self.assertEqual([n["notification_id"] for n in body["items"]], [second["notification_id"], first["notification_id"]])
        self.assertEqual((body["unread_count"], body["items"][0]["body"], body["items"][0]["read"]), (2, "2 things to do", False))

    def test_read_by_click_by_opening_the_result_or_all(self):
        first, second, third = self.add(self.me, "run-1"), self.add(self.me, "run-2"), self.add(self.me, "run-3")
        theirs = self.add(self.other, "run-1")
        http = self.client(self.me)
        body = http.post("/api/v1/notifications/read", json={"notification_ids": [first["notification_id"]]}).json()
        self.assertEqual(body["unread_count"], 2)
        body = http.post("/api/v1/notifications/read", json={"run_id": "run-2"}).json()
        self.assertEqual(body["unread_count"], 1)
        # Someone else's notification is never touched, even by its id.
        http.post("/api/v1/notifications/read", json={"notification_ids": [theirs["notification_id"]]})
        self.assertEqual(self.client(self.other).get("/api/v1/notifications").json()["unread_count"], 1)
        self.assertEqual(http.post("/api/v1/notifications/read-all").json()["unread_count"], 0)
        self.assertTrue(all(n["read"] for n in http.get("/api/v1/notifications").json()["items"]))
        self.assertTrue(third)

    def test_the_stream_says_ready_then_sends_each_new_one(self):
        self.add(self.me, "run-old")

        async def read_events():
            events, checks = [], {"n": 0}

            async def disconnected():
                checks["n"] += 1
                if checks["n"] == 1:
                    await asyncio.to_thread(self.add, self.me, "run-new")
                    await asyncio.to_thread(self.add, self.other, "run-theirs")
                return checks["n"] > 2

            with patch.object(notifications, "STREAM_CHECK_SECONDS", 0), \
                 patch.object(notifications, "STREAM_HEARTBEAT_SECONDS", 0):
                async for chunk in notifications.stream(self.me, disconnected):
                    events.append(chunk)
            return events

        events = asyncio.run(read_events())
        self.assertTrue(events[0].startswith("event: ready"))
        self.assertEqual(json.loads(events[0].split("data: ")[1])["unread_count"], 1)
        sent = [json.loads(e.split("data: ")[1]) for e in events if e.startswith("event: notification")]
        self.assertEqual([n["payload"]["run_id"] for n in sent], ["run-new"])  # not the old one, not theirs
        self.assertIn(": ping\n\n", events)


    def stream_events(self, during_first_check, checks=2, **patches):
        """The events stream() yields while `during_first_check` runs at its first check."""
        async def read():
            events, state = [], {"n": 0}

            async def disconnected():
                state["n"] += 1
                if state["n"] == 1:
                    await asyncio.to_thread(during_first_check)
                return state["n"] > checks

            settings = {"STREAM_CHECK_SECONDS": 0, "STREAM_HEARTBEAT_SECONDS": 60, **patches}
            with patch.multiple(notifications, **settings):
                async for chunk in notifications.stream(self.me, disconnected):
                    events.append(chunk)
            return events
        return asyncio.run(read())

    def test_a_row_committed_late_is_still_sent_once(self):
        """Ids are handed out before commit: a lower id can appear after a higher one was sent."""
        early, later = self.add(self.me, "run-early"), self.add(self.me, "run-later")
        self.sql("DELETE FROM notifications WHERE notification_id = %s", (early["notification_id"],))

        def commit_late():
            self.sql("""INSERT INTO notifications (id, user_id, kind, title, body, link, payload)
                        VALUES (%s, %s, 'analysis_done', 'Late', '1 thing to do', '/analysis/run-late', '{"run_id": "run-late"}')""",
                     (early["id"], self.me.user_id))

        events = self.stream_events(commit_late, checks=3)
        sent = [json.loads(e.split("data: ")[1])["payload"]["run_id"] for e in events if e.startswith("event: notification")]
        self.assertEqual(sent, ["run-late"])  # once, and not run-later, which was there before
        self.assertTrue(later)

    def test_a_switched_off_account_stops_receiving(self):
        with patch.object(notifications, "_is_active", return_value=False):
            events = self.stream_events(lambda: self.add(self.me, "run-new"), STREAM_USER_CHECK_SECONDS=0)
        self.assertEqual([e.split("\n")[0] for e in events], ["event: ready"])


class FinishedCheckNotifiesTest(ComplianceTestCase):
    def test_whoever_started_the_check_gets_analysis_done(self):
        resp = self.run_check()
        self.assertEqual(resp.status_code, 200, resp.text)
        mine = asyncio.run(notifications.list_notifications(self.owner))
        self.assertEqual(len(mine.items), 1)
        self.assertEqual((mine.items[0].kind, mine.items[0].body, mine.items[0].link),
                         ("analysis_done", "2 things to do", f"/analysis/{resp.json()['run']['run_id']}"))
        self.assertEqual(asyncio.run(notifications.list_notifications(user())).items, [])

    def test_a_check_that_fails_sends_nothing(self):
        self.m["run"].side_effect = RuntimeError("engine down")
        with self.assertRaises(RuntimeError):
            self.run_check()
        self.assertEqual(asyncio.run(notifications.list_notifications(self.owner)).items, [])


if __name__ == "__main__":
    unittest.main()
