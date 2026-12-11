"""MS-1117: "Complete with AI": the AI's suggestions to complete an Incomplete
requirement's Word document, the user's choices, and the download with the
used ones as tracked changes (services/compliance_revision.py, wired up in
services/compliance.py). The rules run without a database; the endpoint
tests run against real SQL in a throwaway schema (testing_db) with the LLM
faked, and are skipped when no database is reachable."""

import io
import os
import shutil
import tempfile
import unittest
import uuid
import zipfile
from unittest.mock import MagicMock, patch

from config import config
from services import analysis_setup
from services import compliance as compliance_service
from services.compliance_revision import (
    ANSWER_SLOT,
    ChoiceRefused,
    can_complete,
    can_use,
    decide,
    download_name,
    final_text,
    finished,
    restart,
    revisable_document,
    revising_mark,
    settle_suggestions,
    tracked_changes_for,
    write_suggestions,
)
from services.rag.processor import processor
from services.storage import supabase as storage
from services.word.tracked_changes import apply_tracked_changes, read_paragraphs
from tests.test_compliance import ITEMS, POINTER, ComplianceTestCase, engine_result, user
from tests.test_tracked_changes import accept_all, backup_procedure, document_root, texts, with_para_ids

DOCX = with_para_ids(backup_procedure())
PARAGRAPHS = read_paragraphs(DOCX)
SOURCES = [{"id": "S1", "file_name": "IT meeting notes.pdf", "collection_id": "c-notes", "page": 3,
            "text": "Restore tests every 3 months; checked by the Head of IT."}]


def pid(text: str) -> str:
    """The [P..] id the AI sees for the paragraph starting with `text`."""
    return f"P{next(p.index for p in PARAGRAPHS if p.text.startswith(text))}"


def ai_answer():
    """What the AI answers: a new section with a blank and its question, a
    sentence added, and an optional sentence replaced."""
    return {"suggestions": [
        {"kind": "replace_sentence", "required": False, "title": "Check the log weekly", "why": "Monthly is too late.",
         "paragraph": pid("Backup disimpan"), "old": "Log backup diperiksa setiap bulan.",
         "text": "Log backup diperiksa setiap minggu.", "source": None, "question": None},
        {"kind": "new_section", "required": True, "title": "Add a new section: Restore test",
         "why": "A.8.13 asks for restore tests.", "after": pid("Backup disimpan"), "heading": "5. Uji Pemulihan",
         "text": f"Uji pemulihan dilakukan setiap 3 bulan.\n\nHasilnya diperiksa oleh {ANSWER_SLOT}.",
         "source": "S1", "question": {"text": "Who checks the restore test?", "options": ["Head of IT", "head of it", "Lead IT Infra"]}},
        {"kind": "add_sentence", "required": True, "title": "Name who runs the backup", "why": "Roles must be named.",
         "paragraph": pid("Tim Infrastruktur"), "text": "Kepala Infrastruktur meninjau laporannya.", "source": None},
    ]}


def settled():
    return settle_suggestions(ai_answer(), PARAGRAPHS, SOURCES)


def docx_pointer(collection_id: str) -> dict:
    return {**POINTER, "file_name": "Backup procedure.docx", "collection_id": collection_id, "kind": "docx",
            "page": None, "section": "4. Prosedur", "paragraph": 4, "label": "Backup procedure.docx · Section 4. Prosedur"}


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------

class WhichItemsTest(unittest.TestCase):
    def item(self, status="incomplete", kind="docx"):
        location = docx_pointer("c1") if kind == "docx" else POINTER
        return {"status": status, "findings": [
            {"verdict": "met", "location": POINTER},
            {"verdict": "partial", "location": location},
        ]}

    def test_an_incomplete_item_whose_document_is_a_docx(self):
        self.assertEqual(revisable_document(self.item()), {"collection_id": "c1", "file_name": "Backup procedure.docx"})
        self.assertTrue(can_complete(self.item()))

    def test_not_for_a_pdf_or_another_status(self):
        self.assertIsNone(revisable_document(self.item(kind="pdf")))
        self.assertFalse(can_complete(self.item(kind="pdf")))
        for status in ("missing", "done", "needs_decision", "not_applicable"):
            self.assertFalse(can_complete(self.item(status=status)), status)


class SettleSuggestionsTest(unittest.TestCase):
    def test_what_the_ai_wrote_is_kept_when_it_points_at_real_paragraphs(self):
        suggestions = settled()
        # Required first; ids follow the order shown.
        self.assertEqual([(s["id"], s["kind"], s["required"]) for s in suggestions],
                         [("s1", "new_section", True), ("s2", "add_sentence", True), ("s3", "replace_sentence", False)])
        section = suggestions[0]
        self.assertTrue(section["anchor"]["para_id"])
        self.assertEqual(section["heading_like"]["text"], "4. Prosedur")
        self.assertEqual(section["question"], {"text": "Who checks the restore test?", "options": ["Head of IT", "Lead IT Infra"]})
        self.assertEqual(section["source"]["label"], "IT meeting notes.pdf, p. 3")
        self.assertEqual(section["preview"]["context_heading"], "4. Prosedur")
        self.assertEqual(section["preview"]["next_heading"], {"text": "5. Referensi", "becomes": "6. Referensi"})
        self.assertEqual(section["text"], "Uji pemulihan dilakukan setiap 3 bulan.\n\nHasilnya diperiksa oleh {{answer}}.")
        self.assertIsNone(suggestions[1]["question"])

    def test_what_is_dropped(self):
        bad = [
            {"kind": "add_sentence", "paragraph": "P999", "text": "Teks."},  # no such paragraph
            {"kind": "new_section", "after": pid("Disetujui oleh"), "heading": "6. X", "text": "Teks."},  # in a table
            {"kind": "replace_sentence", "paragraph": pid("Tim Infrastruktur"), "old": "Tidak ada.", "text": "Baru."},
            {"kind": "add_sentence", "paragraph": pid("Tim Infrastruktur"), "text": f"Oleh {ANSWER_SLOT}."},  # a blank, no question
            {"kind": "rewrite_everything", "paragraph": pid("Tim Infrastruktur"), "text": "Teks."},
        ]
        self.assertIsNone(settle_suggestions({"suggestions": bad}, PARAGRAPHS, SOURCES))
        self.assertIsNone(settle_suggestions({"nothing": True}, PARAGRAPHS, SOURCES))

    def test_a_question_without_a_blank_is_dropped_and_at_most_four_are_kept(self):
        raw = [{"kind": "add_sentence", "paragraph": pid("Tim Infrastruktur"), "text": f"Teks {n}.",
                "question": {"text": "Who?", "options": []}} for n in range(6)]
        suggestions = settle_suggestions({"suggestions": raw}, PARAGRAPHS, SOURCES)
        self.assertEqual(len(suggestions), 4)
        self.assertTrue(all(s["question"] is None and can_use(s) for s in suggestions))

    def test_a_failed_or_unusable_ai_answer_gives_no_suggestions(self):
        item = {"code": "A.8.13", "label": "Backup", "findings": []}
        with patch("services.compliance_revision.processor.get_llm", side_effect=RuntimeError("LLM down")):
            self.assertEqual(write_suggestions(item, PARAGRAPHS, SOURCES, "English"), (None, 0))
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content="not json", response_metadata={}, usage_metadata=None)
        with patch("services.compliance_revision.processor.get_llm", return_value=(llm, None)):
            self.assertIsNone(write_suggestions(item, PARAGRAPHS, SOURCES, "English")[0])


class ChoicesTest(unittest.TestCase):
    def test_use_stays_unavailable_until_the_question_is_answered(self):
        suggestions = settled()
        self.assertFalse(can_use(suggestions[0]))
        with self.assertRaises(ChoiceRefused):
            decide(suggestions, "s1", "use", None, "Dewi")
        answered = decide(suggestions, "s1", "answer", "  Head of IT ", "Dewi")
        self.assertTrue(can_use(answered[0]))
        self.assertEqual(final_text(answered[0]), "Uji pemulihan dilakukan setiap 3 bulan.\n\nHasilnya diperiksa oleh Head of IT.")
        used = decide(answered, "s1", "use", None, "Dewi")
        self.assertEqual(used[0]["decision"], "use")
        self.assertIsNone(suggestions[0]["answer"])  # the list passed in is not changed

    def test_edited_text_is_the_users_and_needs_no_answer(self):
        edited = decide(settled(), "s1", "edit", "Uji pemulihan dilakukan tiap bulan oleh Andi.", "Dewi")
        self.assertEqual((edited[0]["edited_text"], edited[0]["edited_by_name"]),
                         ("Uji pemulihan dilakukan tiap bulan oleh Andi.", "Dewi"))
        self.assertTrue(can_use(edited[0]))
        self.assertEqual(final_text(edited[0]), "Uji pemulihan dilakukan tiap bulan oleh Andi.")
        with self.assertRaises(ChoiceRefused):
            decide(settled(), "s1", "edit", "   ", "Dewi")
        with self.assertRaises(ChoiceRefused):
            decide(settled(), "s1", "edit", f"Oleh {ANSWER_SLOT}.", "Dewi")
        with self.assertRaises(ChoiceRefused):
            decide(settled(), "s2", "answer", "x", "Dewi")  # no question
        with self.assertRaises(LookupError):
            decide(settled(), "s9", "skip", None, "Dewi")

    def test_finishing_and_starting_again(self):
        suggestions = decide(settled(), "s1", "answer", "Head of IT", "Dewi")
        for sid, action in (("s1", "use"), ("s2", "skip")):
            suggestions = decide(suggestions, sid, action, None, "Dewi")
        self.assertFalse(finished(suggestions))
        suggestions = decide(suggestions, "s3", "use", None, "Dewi")
        self.assertTrue(finished(suggestions))
        again = restart(suggestions)
        self.assertEqual([s["decision"] for s in again], [None, None, None])
        self.assertEqual(again[0]["answer"], "Head of IT")


class DownloadTest(unittest.TestCase):
    def test_the_used_suggestions_become_tracked_changes_in_the_document(self):
        suggestions = decide(settled(), "s1", "answer", "Head of IT", "Dewi")
        for sid, action in (("s1", "use"), ("s2", "skip"), ("s3", "use")):
            suggestions = decide(suggestions, sid, action, None, "Dewi")
        changes = tracked_changes_for(suggestions)
        self.assertEqual(len(changes), 2)  # the skipped one is left out
        accepted = texts(accept_all(document_root(apply_tracked_changes(DOCX, changes, "Dewi").docx)))
        start = accepted.index("5. Uji Pemulihan")
        self.assertEqual(accepted[start - 1], "Backup disimpan selama 30 hari sebelum dihapus. Log backup diperiksa setiap minggu.")
        self.assertEqual(accepted[start + 1:start + 3],
                         ["Uji pemulihan dilakukan setiap 3 bulan.", "Hasilnya diperiksa oleh Head of IT."])
        self.assertIn("6. Referensi", accepted)
        self.assertNotIn("Kepala Infrastruktur meninjau laporannya.", " ".join(accepted))

    def test_names_and_the_revising_mark(self):
        self.assertEqual(download_name("MLT-INF-P05 Backup.docx"), "MLT-INF-P05 Backup (draft).docx")
        revision = {"content_version": "v1", "downloaded_at": "2026-12-10T03:00:00Z", "downloaded_by_name": "Dewi"}
        self.assertEqual(revising_mark(revision, "v1"), {"by_name": "Dewi", "downloaded_at": "2026-12-10T03:00:00Z"})
        self.assertIsNone(revising_mark(revision, "v2"))  # a new version is in Sources
        self.assertIsNone(revising_mark({**revision, "downloaded_at": None}, "v1"))
        self.assertIsNone(revising_mark(None, "v1"))


# ---------------------------------------------------------------------------
# The endpoints
# ---------------------------------------------------------------------------

class RevisionEndpointTest(ComplianceTestCase):
    def setUp(self):
        super().setUp()
        for name in ("enforce_rate_limit", "log_token_usage"):
            patch.object(analysis_setup, name).start()
        patch.object(analysis_setup, "resolve_workspace_id", side_effect=lambda u: f"w-{u.user_id}").start()
        patch.object(analysis_setup, "enforce_plan_limit", return_value=None).start()
        patch.object(analysis_setup, "enforce_member_allocation", return_value=None).start()
        self.write = patch.object(compliance_service, "write_suggestions", side_effect=lambda *a: (settled(), 300)).start()
        patch.object(compliance_service, "fact_sources", return_value=SOURCES).start()

        self.uploads = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.uploads, True)
        patch.object(config, "upload_folder", self.uploads).start()
        self.procedure = str(uuid.uuid4())
        self.assertTrue(storage.register_collection(self.procedure, ["Backup procedure.docx"], 5,
                                                    title="Backup procedure", owner_id=self.owner.user_id))
        os.makedirs(os.path.join(self.uploads, self.procedure))
        self.path = os.path.join(self.uploads, self.procedure, "Backup procedure.docx")
        with open(self.path, "wb") as f:
            f.write(DOCX)

        items = [dict(i) for i in ITEMS]
        backup = next(i for i in items if i["requirement_key"] == "A.9")
        backup["findings"] = [{**backup["findings"][0], "location": docx_pointer(self.procedure)}]
        self.m["run"].side_effect = lambda **_: engine_result(items)
        self.run = self.run_check(target_collection_ids=[self.target, self.procedure]).json()
        self.run_id = self.run["run"]["run_id"]
        self.ids = {i["requirement_key"]: i["item_id"] for i in self.run["items"]}

    def url(self, key="A.9", run_id=None, item_id=None, tail=""):
        return f"/api/v1/analysis/gap-analysis/{run_id or self.run_id}/items/{item_id or self.ids[key]}/revision{tail}"

    def choose(self, sid, action, value=None, who=None):
        return self.client(who or self.owner).put(self.url(tail=f"/suggestions/{sid}"), json={"action": action, "value": value})

    def item(self, key="A.9", run_id=None):
        body = self.client(self.owner).get(f"/api/v1/analysis/gap-analysis/{run_id or self.run_id}").json()
        return next(i for i in body["items"] if i["requirement_key"] == key)

    def open(self):
        resp = self.client(self.owner).get(self.url())
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def use_all(self):
        self.open()
        self.choose("s1", "answer", "Head of IT")
        for sid, action in (("s1", "use"), ("s2", "use"), ("s3", "skip")):
            resp = self.choose(sid, action)
            self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def test_complete_with_ai_is_offered_on_an_incomplete_item_with_a_docx(self):
        offered = {i["requirement_key"]: i["can_complete"] for i in self.run["items"]}
        self.assertEqual(offered, {"A.5.1": False, "A.8.2": False, "A.9": True, "A.7.1": False})
        self.assertEqual(self.client(self.owner).get(self.url("A.5.1")).status_code, 400)
        self.assertEqual(self.client(user()).get(self.url()).status_code, 403)

    def test_the_suggestions_are_written_once_and_shown_one_step_each(self):
        resp = self.client(self.owner).get(self.url())
        self.assertEqual(resp.status_code, 200, resp.text)
        page = resp.json()
        self.assertEqual((page["file_name"], page["headline"], page["finished"], page["revising"]),
                         ("Backup procedure.docx", "Weekly only.", False, None))
        first = page["suggestions"][0]
        self.assertEqual((first["title"], first["can_use"], first["source"]["label"], first["preview"]["next_heading"]["becomes"]),
                         ("Add a new section: Restore test", False, "IT meeting notes.pdf, p. 3", "6. Referensi"))
        self.client(self.owner).get(self.url())
        self.write.assert_called_once()

    def test_use_waits_for_the_answer_and_the_choices_are_stored(self):
        self.assertEqual(self.choose("s1", "skip").status_code, 404)  # not opened yet
        self.open()
        self.assertEqual(self.choose("s1", "use").status_code, 422)  # not answered yet
        answered = self.choose("s1", "answer", "Head of IT").json()["suggestions"][0]
        self.assertEqual((answered["can_use"], answered["final_text"].splitlines()[-1]),
                         (True, "Hasilnya diperiksa oleh Head of IT."))
        edited = self.choose("s2", "edit", "Andi meninjau laporannya.").json()["suggestions"][1]
        self.assertEqual(edited["edited_by_name"], self.owner.email)
        page = self.use_all()
        self.assertTrue(page["finished"])
        self.assertEqual([s["decision"] for s in self.client(self.owner).get(self.url()).json()["suggestions"]],
                         ["use", "use", "skip"])
        again = self.client(self.owner).post(self.url(tail="/restart")).json()
        self.assertEqual(([s["decision"] for s in again["suggestions"]], again["suggestions"][0]["answer"]),
                         ([None, None, None], "Head of IT"))
        self.assertEqual(self.choose("s9", "skip").status_code, 404)

    def test_the_download_has_the_changes_tracked_and_the_original_is_not_changed(self):
        self.open()
        self.assertEqual(self.client(self.owner).get(self.url(tail="/download")).status_code, 400)  # nothing used yet
        self.use_all()
        resp = self.client(self.owner).get(self.url(tail="/download"))
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertIn("wordprocessingml", resp.headers["content-type"])
        self.assertIn("Backup%20procedure%20%28draft%29.docx", resp.headers["content-disposition"])
        root = document_root(resp.content)
        accepted = texts(accept_all(root))
        self.assertIn("Hasilnya diperiksa oleh Head of IT.", accepted)
        self.assertIn("Tim Infrastruktur menjalankan backup harian. Kepala Infrastruktur meninjau laporannya.", accepted)
        authors = {el.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}author")
                   for el in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}ins")}
        self.assertEqual(authors, {self.owner.email})
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), DOCX)  # Sources keeps the original

        mark = self.item()["revising"]
        self.assertEqual(mark["by_name"], self.owner.email)
        self.assertTrue(mark["downloaded_at"])
        self.assertEqual(self.client(self.owner).get(self.url()).json()["revising"]["by_name"], self.owner.email)

    def test_the_mark_carries_to_a_later_run_until_the_document_changes(self):
        self.use_all()
        self.client(self.owner).get(self.url(tail="/download"))
        second = self.run_check(analysis_id=self.run["run"]["analysis_id"],
                                target_collection_ids=[self.target, self.procedure]).json()
        backup = next(i for i in second["items"] if i["requirement_key"] == "A.9")
        self.assertEqual(backup["revising"]["by_name"], self.owner.email)

        # A new version of the document is uploaded.
        self.assertTrue(storage.register_collection(self.procedure, ["Backup procedure.docx"], 9,
                                                    title="Backup procedure", owner_id=self.owner.user_id))
        self.assertIsNone(self.item()["revising"])
        self.assertEqual(self.choose("s1", "skip").status_code, 409)  # those suggestions were for the old version
        page = self.client(self.owner).get(self.url()).json()  # written again for the new one
        self.assertEqual(self.write.call_count, 2)
        self.assertEqual(([s["decision"] for s in page["suggestions"]], page["revising"]), ([None, None, None], None))

    def test_suggestions_written_again_for_the_same_version_keep_the_choices(self):
        # A second request that wrote suggestions at the same time (two tabs) must not wipe
        # what was chosen on the first ones, nor the download mark.
        self.use_all()
        self.client(self.owner).get(self.url(tail="/download"))
        analysis_id = self.run["run"]["analysis_id"]
        stored = storage.list_revisions(analysis_id, "A.9")[0]
        again = storage.save_revision({**stored, "suggestions": settled(), "created_by": self.owner.user_id})
        self.assertEqual([s["decision"] for s in again["suggestions"]], ["use", "use", "skip"])
        self.assertIsNotNone(again["downloaded_at"])

    def test_two_choices_made_at_once_are_both_kept(self):
        import threading
        import time
        self.open()
        analysis_id = self.run["run"]["analysis_id"]
        version = storage.list_revisions(analysis_id, "A.9")[0]["content_version"]

        def slow(sid):
            def change(suggestions):
                time.sleep(0.3)  # both read before either writes, without the row lock
                return decide(suggestions, sid, "skip", None, "Dewi")
            return change

        threads = [threading.Thread(target=storage.change_revision_suggestions, args=(analysis_id, "A.9", version, slow(sid)))
                   for sid in ("s2", "s3")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        decisions = [s["decision"] for s in storage.list_revisions(analysis_id, "A.9")[0]["suggestions"]]
        self.assertEqual(decisions, [None, "skip", "skip"])

    def test_a_long_answer_is_refused_not_cut(self):
        self.open()
        resp = self.choose("s1", "answer", "x" * 201)
        self.assertEqual(resp.status_code, 400, resp.text)
        self.assertIsNone(self.client(self.owner).get(self.url()).json()["suggestions"][0]["answer"])

    def test_suggestions_the_ai_could_not_write_are_not_stored(self):
        self.write.side_effect = lambda *a: (None, 0)
        resp = self.client(self.owner).get(self.url())
        self.assertEqual(resp.status_code, 503, resp.text)
        self.assertEqual(storage.list_revisions(self.run["run"]["analysis_id"]), [])
        self.write.side_effect = lambda *a: (settled(), 300)
        self.assertEqual(self.client(self.owner).get(self.url()).status_code, 200)

    def test_a_document_that_is_gone_or_unreadable(self):
        with open(self.path, "wb") as f:
            f.write(b"not a zip")
        self.assertEqual(self.client(self.owner).get(self.url()).status_code, 400)
        self.assertTrue(storage.register_collection(self.procedure, ["Other.docx"], 5,
                                                    title="Backup procedure", owner_id=self.owner.user_id))
        self.assertEqual(self.client(self.owner).get(self.url()).status_code, 404)


if __name__ == "__main__":
    unittest.main()
