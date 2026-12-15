"""MS-1118: a revised document uploaded to an analysis rechecks only the
requirements that use it (services/compliance_new_version.py, wired up in
services/compliance.py). The rules run without a database; the endpoint
tests run against real SQL in a throwaway schema (testing_db) with the LLM
and the check engine faked, and are skipped when no database is reachable."""

import asyncio
import unittest
import uuid
from unittest.mock import MagicMock, patch

from services import analysis_setup
from services import collections as collections_service
from services import notifications
from services import compliance as compliance_service
from services.compliance_new_version import (
    NOT_SIGNED,
    documents_of,
    hold_unsigned,
    is_newer,
    merge_recheck,
    recheck_keys,
    recognise_document,
    requirements_using,
    settle_recognition,
    swap_document,
    unsigned_documents,
    what_moved,
)
from services.compliance_corrections import effective_status, present_item
from services.storage import supabase as storage
from tests.test_compliance import ITEMS, POINTER, ComplianceTestCase, engine_result, user

OLD = ("c-old", "MLT-INF-P05 Prosedur Backup Rev 00.docx")
NEW = ("c-new", "MLT-INF-P05 Prosedur Backup Rev 01 ttd.pdf")
CANDIDATES = [
    {"collection_id": "c-policy", "file_name": "Kebijakan Keamanan.pdf", "text": "MLT-ISMS-K01 Kebijakan"},
    {"collection_id": OLD[0], "file_name": OLD[1], "text": "MLT-INF-P05 Prosedur Backup Rev. 00\nDisetujui oleh:"},
]


def at(document, verdict="partial"):
    return {"verdict": verdict, "text": "Found", "quote": None, "suggested_place": None, "searched": None,
            "location": {**POINTER, "collection_id": document[0], "file_name": document[1]}}


def item(key, status, *documents, **extra):
    return {"requirement_key": key, "code": key, "label": f"Req {key}", "status": status,
            "findings": [at(d) for d in documents], **extra}


def answer(**extra):
    return {"title": "Prosedur Backup", "number": "MLT-INF-P05", "revision": "01", "approval": "signed",
            "approved_by": "Andi, Head of IT", "approved_on": "7 Nov 2026", "same_as": "D2",
            "previous_revision": "00", **extra}


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------

class WhichRequirementsTest(unittest.TestCase):
    def test_the_requirements_whose_findings_or_correction_use_the_document(self):
        items = [
            item("A.8.13", "incomplete", OLD),
            item("A.5.1", "done", ("c-policy", "Kebijakan Keamanan.pdf")),
            item("A.5.30", "done", ("c-policy", "Kebijakan Keamanan.pdf"),
                 correction={"status": "done", "document": {"collection_id": OLD[0], "file_name": OLD[1]}}),
            item("A.7.1", "not_checked", OLD),
        ]
        self.assertEqual(documents_of(items[2]), {("c-policy", "Kebijakan Keamanan.pdf"), OLD})
        self.assertEqual(requirements_using(items, OLD), ["A.8.13", "A.5.30"])  # not_checked says nothing
        self.assertEqual(requirements_using(items, None), [])
        # The item it was uploaded from is rechecked too, once.
        self.assertEqual(recheck_keys(items, OLD, "A.5.1"), ["A.8.13", "A.5.30", "A.5.1"])
        self.assertEqual(recheck_keys(items, OLD, "A.8.13"), ["A.8.13", "A.5.30"])
        self.assertEqual(recheck_keys(items, None, "A.5.1"), ["A.5.1"])
        self.assertEqual(recheck_keys(items, None, None), [])


class RecogniseTest(unittest.TestCase):
    def test_the_same_document_with_a_higher_revision(self):
        recognition = settle_recognition(answer(), NEW[1], CANDIDATES)
        self.assertEqual(recognition["match"], {"collection_id": OLD[0], "file_name": OLD[1]})
        self.assertEqual((recognition["revision"], recognition["previous_revision"], recognition["newer"]), ("01", "00", True))
        self.assertEqual(recognition["sign_off"], {"state": "signed", "approved_by": "Andi, Head of IT", "approved_on": "7 Nov 2026"})

    def test_the_ai_naming_a_document_is_not_enough(self):
        # It names the policy, whose title and number differ: no replace question.
        recognition = settle_recognition(answer(same_as="D1"), NEW[1], CANDIDATES)
        self.assertIsNone(recognition["match"])
        self.assertIsNone(settle_recognition(answer(same_as="D9"), NEW[1], CANDIDATES)["match"])
        self.assertIsNone(settle_recognition(answer(same_as=None), NEW[1], CANDIDATES)["match"])
        # Without a number, the title in the file name still matches.
        by_title = settle_recognition(answer(number=None), "Prosedur Backup v2.docx", CANDIDATES)
        self.assertEqual(by_title["match"]["file_name"], OLD[1])

    def test_revisions_and_approval_blocks(self):
        self.assertEqual((is_newer("Rev. 01", "Rev. 00"), is_newer("00", "01"), is_newer("01", "01"), is_newer(None, "00")),
                         (True, False, False, None))
        empty = settle_recognition(answer(approval="not_signed", approved_by="Andi"), NEW[1], CANDIDATES)
        self.assertEqual(empty["sign_off"], {"state": NOT_SIGNED, "approved_by": None, "approved_on": None})
        self.assertEqual(settle_recognition(answer(approval="maybe"), NEW[1], CANDIDATES)["sign_off"]["state"], "no_block")

    def test_a_failed_reading_claims_nothing(self):
        recognition = settle_recognition(None, NEW[1], CANDIDATES)
        self.assertEqual((recognition["read"], recognition["match"], recognition["title"], recognition["sign_off"]["state"]),
                         (False, None, "MLT-INF-P05 Prosedur Backup Rev 01 ttd", "no_block"))
        with patch("services.compliance_new_version.processor.get_llm", side_effect=RuntimeError("LLM down")):
            self.assertEqual(recognise_document(NEW[1], "text", CANDIDATES, "English"), (None, 0))
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content='{"title": "X", "same_as": "D2"}', response_metadata={}, usage_metadata=None)
        with patch("services.compliance_new_version.processor.get_llm", return_value=(llm, None)):
            self.assertEqual(recognise_document(NEW[1], "text", CANDIDATES, "English")[0]["same_as"], "D2")
        self.assertIn("[D2] " + OLD[1], llm.invoke.call_args[0][0])


class RecheckRulesTest(unittest.TestCase):
    def test_the_new_version_takes_the_old_ones_place(self):
        self.assertEqual(swap_document(["a", OLD[0]], OLD, NEW, replaced_alone=True), ["a", NEW[0]])
        # The old file shares its collection with others: the collection stays (the file is left out by name).
        self.assertEqual(swap_document(["a", OLD[0]], OLD, NEW, replaced_alone=False), ["a", OLD[0], NEW[0]])
        self.assertEqual(swap_document(["a"], None, NEW, replaced_alone=False), ["a", NEW[0]])

    def test_an_unsigned_version_is_never_done_whatever_says_so(self):
        items = [item("A.8.13", "done", NEW), item("A.5.1", "done", ("c-policy", "x.pdf")), item("A.8.14", "missing", NEW)]
        hold_unsigned(items, set())
        self.assertEqual([i["sign_off"] for i in items], [None, None, None])
        hold_unsigned(items, {NEW})
        self.assertEqual([i["sign_off"] for i in items], [NOT_SIGNED, None, NOT_SIGNED])
        self.assertEqual([effective_status(i) for i in items], ["incomplete", "done", "missing"])
        # Evidence or a correction saying done does not get past it either.
        raised = {**items[2], "evidence_outcome": {"status": "done"}}
        corrected = {**items[2], "correction": {"status": "done", "reason": "Signed on paper."}}
        self.assertEqual((effective_status(raised), effective_status(corrected)), ("incomplete", "incomplete"))
        shown = present_item(corrected)
        self.assertEqual((shown["status"], shown["ai_status"], shown["next_step"]["action"]), ("incomplete", "missing", "upload_signed"))

    def test_which_versions_are_unsigned(self):
        def version(doc, state, replaces=(None, None)):
            return {"collection_id": doc[0], "file_name": doc[1], "replaces_collection_id": replaces[0],
                    "replaces_file_name": replaces[1], "recognition": {"sign_off": {"state": state}}}
        signed_later = ("c-rev2", "Rev 02 ttd.pdf")
        self.assertEqual(unsigned_documents([version(NEW, NOT_SIGNED), version(OLD, "no_block")]), {NEW})
        # A signed Rev. 02 that replaced the unsigned Rev. 01 lifts it.
        self.assertEqual(unsigned_documents([version(NEW, NOT_SIGNED), version(signed_later, "signed", NEW)]), set())

    def test_the_new_run_copies_what_was_not_rechecked(self):
        previous = [
            {**item("A.5.1", "done", ("c-policy", "x.pdf")), "item_id": 1, "trend": "improved",
             "evidence_outcome": {"status": "done"}, "correction": {"status": "done"}},
            {**item("A.8.13", "incomplete", OLD), "item_id": 2},
        ]
        merged = merge_recheck(previous, [item("A.8.13", "done", NEW)])
        self.assertEqual([(i["requirement_key"], i["status"]) for i in merged], [("A.5.1", "done"), ("A.8.13", "done")])
        self.assertNotIn("item_id", merged[0])
        self.assertNotIn("trend", merged[0])
        self.assertNotIn("evidence_outcome", merged[0])
        self.assertEqual(merged[0]["correction"], {"status": "done"})
        self.assertEqual(previous[0]["item_id"], 1)  # the previous items are not changed

    def test_what_moved_lists_the_rechecked_ones_changed_first(self):
        items = [{**item("A.1", "done"), "trend": "unchanged"}, {**item("A.2", "done"), "trend": "improved"},
                 {**item("A.3", "done"), "trend": None}]
        moved = what_moved(items, {"A.1": "done", "A.2": "incomplete", "A.3": "done"}, ["A.1", "A.2"])
        self.assertEqual([(m["requirement_key"], m["previous_status"], m["trend"]) for m in moved],
                         [("A.2", "incomplete", "improved"), ("A.1", "done", "unchanged")])


# ---------------------------------------------------------------------------
# The endpoints
# ---------------------------------------------------------------------------

class NewVersionEndpointTest(ComplianceTestCase):
    def setUp(self):
        super().setUp()
        for name in ("enforce_rate_limit", "log_token_usage"):
            patch.object(analysis_setup, name).start()
        patch.object(analysis_setup, "resolve_workspace_id", side_effect=lambda u: f"w-{u.user_id}").start()
        patch.object(analysis_setup, "enforce_plan_limit", return_value=None).start()
        patch.object(analysis_setup, "enforce_member_allocation", return_value=None).start()
        patch.object(compliance_service, "document_text", side_effect=lambda cid, name: f"{name}\nMLT-INF-P05").start()
        self.recognise = patch.object(compliance_service, "recognise_document",
                                      side_effect=lambda *a: (answer(same_as="D1"), 200)).start()

        self.folder = storage.create_folder(str(uuid.uuid4()), "IT Infra", self.owner.user_id)
        self.assertTrue(self.folder)
        self.old = self.document("MLT-INF-P05 Prosedur Backup Rev 00.docx", folder=(self.folder or {}).get("folder_id"))
        items = [dict(i) for i in ITEMS]
        backup = next(i for i in items if i["requirement_key"] == "A.9")
        backup["findings"] = [at((self.old, "MLT-INF-P05 Prosedur Backup Rev 00.docx"))]
        self.m["run"].side_effect = lambda **_: engine_result(items)
        self.run = self.run_check(target_collection_ids=[self.target, self.old]).json()
        self.run_id = self.run["run"]["run_id"]
        self.ids = {i["requirement_key"]: i["item_id"] for i in self.run["items"]}
        self.new = self.document("MLT-INF-P05 Prosedur Backup Rev 01 ttd.pdf")

    def document(self, name, owner=None, folder=None):
        cid = str(uuid.uuid4())
        self.assertTrue(storage.register_collection(cid, [name], 3, title=name, owner_id=(owner or self.owner).user_id))
        if folder:
            storage.set_collection_folder(cid, folder)
        return cid

    def url(self, tail=""):
        return f"/api/v1/analysis/gap-analysis/{self.run_id}/new-version{tail}"

    def body(self, **extra):
        return {"collection_id": self.new, "file_name": "MLT-INF-P05 Prosedur Backup Rev 01 ttd.pdf", **extra}

    def recognised(self, who=None, **extra):
        resp = self.client(who or self.owner).post(self.url("/recognise"), json=self.body(**extra))
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def confirm(self, who=None, **extra):
        return self.client(who or self.owner).post(self.url(), json=self.body(**extra))

    def rechecked_backup(self, status="done"):
        """The engine's answer for the recheck: A.9 against the new version."""
        new_item = {**next(i for i in ITEMS if i["requirement_key"] == "A.9"), "status": status, "reason": "Restore tests added.",
                    "findings": [at((self.new, "MLT-INF-P05 Prosedur Backup Rev 01 ttd.pdf"), "met")]}
        self.m["run"].side_effect = lambda **_: engine_result([new_item])

    def test_the_ai_recognises_the_new_version_and_says_what_is_rechecked(self):
        page = self.recognised(item_id=self.ids["A.9"])
        self.assertEqual((page["title"], page["revision"], page["newer"], page["sign_off"]["state"]),
                         ("Prosedur Backup", "01", True, "signed"))
        self.assertEqual((page["match"]["collection_id"], page["match"]["revision"]), (self.old, "00"))
        self.assertEqual([r["requirement_key"] for r in page["rechecks"]], ["A.9"])
        self.assertEqual((page["from_item"]["requirement_key"], page["missing_item"]), ("A.9", False))
        self.assertEqual({d["collection_id"] for d in page["documents"]}, {self.target, self.old})
        # The item's own document is offered to the AI first.
        self.assertEqual(self.recognise.call_args[0][2][0]["collection_id"], self.old)

    def test_confirming_rechecks_only_the_requirements_that_use_it(self):
        self.recognised(item_id=self.ids["A.9"])
        self.rechecked_backup()
        resp = self.confirm(item_id=self.ids["A.9"], replaces={"collection_id": self.old, "file_name": "MLT-INF-P05 Prosedur Backup Rev 00.docx"})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()

        engine = self.m["run"].call_args.kwargs
        self.assertEqual([r["key"] for r in engine["requirements"]], ["A.9"])
        self.assertEqual(engine["target_collection_ids"], [self.target, self.new])

        run = body["run"]
        self.assertNotEqual(run["run_id"], self.run_id)
        self.assertEqual((run["previous_run_id"], run["target_collection_ids"]), (self.run_id, [self.target, self.new]))
        self.assertEqual((run["recheck"]["document"]["revision"], run["recheck"]["replaced"]["revision"]), ("01", "00"))
        self.assertEqual([(m["requirement_key"], m["previous_status"], m["status"], m["trend"]) for m in run["recheck"]["rechecked"]],
                         [("A.9", "incomplete", "done", "improved")])
        by_key = {i["requirement_key"]: i for i in body["items"]}
        self.assertEqual({k: (i["status"], i["trend"]) for k, i in by_key.items()},
                         {"A.5.1": ("done", "unchanged"), "A.8.2": ("missing", "unchanged"),
                          "A.9": ("done", "improved"), "A.7.1": ("not_checked", None)})

        # The old version stays in Sources, switched off; the new one goes in its folder.
        old, new = storage.get_collection(self.old), storage.get_collection(self.new)
        self.assertEqual(old["status"], "inactive")
        if self.folder:
            self.assertEqual(new["folder_id"], self.folder["folder_id"])
        version = storage.get_document_version(run["analysis_id"], self.new, "MLT-INF-P05 Prosedur Backup Rev 01 ttd.pdf")
        self.assertEqual((version["replaces_collection_id"], version["run_id"]), (self.old, run["run_id"]))
        sources = {c.collection_id: c for c in asyncio.run(collections_service.list_collections(self.owner))}
        self.assertEqual((sources[self.old].replaced_by, sources[self.new].replaced_by),
                         ("MLT-INF-P05 Prosedur Backup Rev 01 ttd.pdf", None))

        # MS-1120: the uploader is told what changed (after the first check's analysis_done).
        bell = asyncio.run(notifications.list_notifications(self.owner)).items
        self.assertEqual((bell[0].kind, bell[0].title, bell[0].body, bell[0].link),
                         ("recheck_done", "Rechecked after Prosedur Backup was uploaded", "A.9 Incomplete → Done",
                          f"/analysis/{run['run_id']}"))

        # Once only; and the old run now starts from the new one.
        self.assertEqual(self.confirm(replaces={"collection_id": self.old, "file_name": "MLT-INF-P05 Prosedur Backup Rev 00.docx"}).status_code, 409)
        self.assertEqual(self.client(self.owner).post(self.url("/recognise"), json=self.body()).status_code, 409)

    def test_a_correction_resting_on_the_replaced_document_no_longer_holds(self):
        url = f"/api/v1/analysis/gap-analysis/{self.run_id}/items/{self.ids['A.9']}/correction"
        resp = self.client(self.owner).put(url, json={"kind": "wrong_status", "status": "done", "reason": "Restore tests are done."})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.recognised(item_id=self.ids["A.9"])
        self.rechecked_backup("incomplete")  # the AI repeats its answer, on the new version
        body = self.confirm(replaces={"collection_id": self.old, "file_name": "MLT-INF-P05 Prosedur Backup Rev 00.docx"}).json()
        backup = next(i for i in body["items"] if i["requirement_key"] == "A.9")
        self.assertEqual((backup["status"], backup["correction"]), ("incomplete", None))

    def test_an_unsigned_version_keeps_the_requirement_incomplete(self):
        self.recognise.side_effect = lambda *a: (answer(same_as="D1", approval="not_signed"), 200)
        page = self.recognised(item_id=self.ids["A.9"])
        self.assertEqual(page["sign_off"]["state"], "not_signed")
        self.rechecked_backup("done")
        body = self.confirm(replaces={"collection_id": self.old, "file_name": "MLT-INF-P05 Prosedur Backup Rev 00.docx"}).json()
        backup = next(i for i in body["items"] if i["requirement_key"] == "A.9")
        self.assertEqual((backup["status"], backup["ai_status"], backup["sign_off"], backup["next_step"]["action"]),
                         ("incomplete", "done", "not_signed", "upload_signed"))
        self.assertEqual(body["run"]["recheck"]["rechecked"][0]["sign_off"], "not_signed")
        self.assertEqual(body["summary"]["done"], 1)  # A.5.1 only: the summary counts it as incomplete too

        # "Check again" later still holds it back: the same unsigned file is read.
        again = self.run_check(analysis_id=body["run"]["analysis_id"], target_collection_ids=body["run"]["target_collection_ids"]).json()
        backup = next(i for i in again["items"] if i["requirement_key"] == "A.9")
        self.assertEqual((backup["status"], backup["sign_off"]), ("incomplete", "not_signed"))

    def test_a_missing_items_upload_is_checked_without_a_replace_question(self):
        page = self.recognised(item_id=self.ids["A.8.2"])
        self.assertEqual((page["missing_item"], page["match"]), (True, None))
        self.assertEqual(self.recognise.call_args[0][2], [])  # nothing to compare with
        access = {**next(i for i in ITEMS if i["requirement_key"] == "A.8.2"), "status": "done",
                  "findings": [at((self.new, "MLT-INF-P05 Prosedur Backup Rev 01 ttd.pdf"), "met")]}
        self.m["run"].side_effect = lambda **_: engine_result([access])
        body = self.confirm(item_id=self.ids["A.8.2"]).json()
        engine = self.m["run"].call_args.kwargs
        self.assertEqual([r["key"] for r in engine["requirements"]], ["A.8.2"])
        self.assertEqual(engine["target_collection_ids"], [self.target, self.old, self.new])
        self.assertEqual(body["run"]["recheck"]["replaced"], None)
        self.assertEqual(storage.get_collection(self.old)["status"], "active")  # nothing replaced

    def test_a_different_document_from_the_results_page_rechecks_nothing(self):
        self.recognise.side_effect = lambda *a: (answer(same_as=None), 200)
        page = self.recognised()
        self.assertIsNone(page["match"])
        calls = self.m["run"].call_count
        body = self.confirm().json()
        self.assertEqual(self.m["run"].call_count, calls)  # no AI check
        self.assertEqual(body["run"]["recheck"]["rechecked"], [])
        self.assertIn(self.new, body["run"]["target_collection_ids"])

    def test_a_failed_recheck_changes_nothing_and_can_be_tried_again(self):
        self.recognised(item_id=self.ids["A.9"])
        self.m["run"].side_effect = RuntimeError("engine down")
        replaces = {"collection_id": self.old, "file_name": "MLT-INF-P05 Prosedur Backup Rev 00.docx"}
        with self.assertRaises(RuntimeError):
            self.confirm(replaces=replaces)
        self.assertEqual(storage.get_collection(self.old)["status"], "active")
        self.rechecked_backup()
        self.assertEqual(self.confirm(replaces=replaces).status_code, 200)

    def test_an_ai_that_gives_no_answer_stores_nothing(self):
        self.recognised(item_id=self.ids["A.9"])
        unanswered = {**next(i for i in ITEMS if i["requirement_key"] == "A.9"), "status": "needs_decision", "answered": False}
        self.m["run"].side_effect = lambda **_: engine_result([unanswered])
        replaces = {"collection_id": self.old, "file_name": "MLT-INF-P05 Prosedur Backup Rev 00.docx"}
        self.assertEqual(self.confirm(replaces=replaces).status_code, 502)
        self.assertEqual(storage.get_collection(self.old)["status"], "active")
        self.rechecked_backup()
        self.assertEqual(self.confirm(replaces=replaces).status_code, 200)

    def test_a_run_added_meanwhile_is_not_overwritten(self):
        self.recognised(item_id=self.ids["A.9"])
        analysis_id = self.run["run"]["analysis_id"]

        def engine(**_):
            # Another version lands while this recheck is running.
            self.assertTrue(storage.create_gap_analysis_run(str(uuid.uuid4()), "compliance_gap_check", [self.reference],
                                                            target_collection_ids=[self.target], analysis_id=analysis_id))
            return engine_result([{**next(i for i in ITEMS if i["requirement_key"] == "A.9"), "status": "done"}])

        self.m["run"].side_effect = engine
        resp = self.confirm(replaces={"collection_id": self.old, "file_name": "MLT-INF-P05 Prosedur Backup Rev 00.docx"})
        self.assertEqual(resp.status_code, 409, resp.text)
        self.assertEqual(storage.get_collection(self.old)["status"], "active")
        version = storage.get_document_version(analysis_id, self.new, "MLT-INF-P05 Prosedur Backup Rev 01 ttd.pdf")
        self.assertIsNone(version["confirmed_at"])  # released: it can be confirmed again

    def test_a_file_sharing_its_collection_is_left_out_by_name(self):
        shared = str(uuid.uuid4())
        names = ["MLT-INF-P05 Prosedur Backup Rev 00.docx", "MLT-INF-P06 Logging.docx"]
        self.assertTrue(storage.register_collection(shared, names, 3, title="IT procedures", owner_id=self.owner.user_id))
        items = [dict(i) for i in ITEMS]
        next(i for i in items if i["requirement_key"] == "A.9")["findings"] = [at((shared, names[0]))]
        self.m["run"].side_effect = lambda **_: engine_result(items)
        self.run = self.run_check(target_collection_ids=[self.target, shared]).json()
        self.run_id = self.run["run"]["run_id"]
        self.recognise.side_effect = lambda *a: (answer(same_as="D1"), 200)  # the item's document comes first
        page = self.recognised(item_id=next(i["item_id"] for i in self.run["items"] if i["requirement_key"] == "A.9"))
        self.assertEqual(page["match"]["file_name"], names[0])
        self.rechecked_backup()
        body = self.confirm(replaces={"collection_id": shared, "file_name": names[0]}).json()
        engine = self.m["run"].call_args.kwargs
        self.assertEqual(engine["target_collection_ids"], [self.target, shared, self.new])
        self.assertEqual(engine["excluded_files"], [(shared, names[0])])
        self.assertEqual(storage.get_collection(shared)["status"], "active")  # the other file is still in use
        sources = {c.collection_id: c for c in asyncio.run(collections_service.list_collections(self.owner))}
        self.assertIsNone(sources[shared].replaced_by)
        # Later checks leave it out too, and it is not offered as a document any more.
        self.run_check(analysis_id=body["run"]["analysis_id"], target_collection_ids=body["run"]["target_collection_ids"])
        self.assertEqual(self.m["run"].call_args.kwargs["excluded_files"], [(shared, names[0])])

    def test_the_replace_question_counts_the_item_it_came_from(self):
        # From A.5.1, whose findings point elsewhere: the old procedure is D2 in the list.
        self.recognise.side_effect = lambda *a: (answer(same_as="D2"), 200)
        page = self.recognised(item_id=self.ids["A.5.1"])
        self.assertEqual(page["match"]["collection_id"], self.old)
        self.assertEqual([r["requirement_key"] for r in page["rechecks"]], ["A.5.1", "A.9"])

    def test_the_replaced_revision_is_only_named_for_the_ais_match(self):
        self.recognised(item_id=self.ids["A.9"])  # the AI matched the old backup procedure (Rev. 00)
        policy = storage.get_collection(self.target)["file_names"][0]
        body = self.confirm(replaces={"collection_id": self.target, "file_name": policy}).json()
        self.assertEqual((body["run"]["recheck"]["replaced"]["file_name"], body["run"]["recheck"]["replaced"]["revision"]),
                         (policy, None))

    def test_what_is_refused(self):
        self.assertEqual(self.client(user()).post(self.url("/recognise"), json=self.body()).status_code, 403)
        someone_elses = self.document("theirs.pdf", owner=user())
        self.assertEqual(self.client(self.owner).post(self.url("/recognise"), json=self.body(collection_id=someone_elses)).status_code, 403)
        self.assertEqual(self.client(self.owner).post(self.url("/recognise"), json=self.body(file_name="other.pdf")).status_code, 400)
        self.assertEqual(self.client(self.owner).post(self.url("/recognise"), json=self.body(collection_id=self.old, file_name="MLT-INF-P05 Prosedur Backup Rev 00.docx")).status_code, 409)
        self.assertEqual(self.client(self.owner).post(self.url("/recognise"), json=self.body(item_id=999999)).status_code, 404)
        self.assertEqual(self.confirm().status_code, 409)  # not read yet
        self.recognised()
        self.assertEqual(self.confirm(replaces={"collection_id": self.new, "file_name": "x.pdf"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
