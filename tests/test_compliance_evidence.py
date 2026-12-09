"""MS-1116: evidence that a procedure was carried out, on an item of a gap
analysis. The rules (services/compliance_evidence.py) are tested on their
own; the endpoints run against real SQL in a throwaway schema, with the AI's
needs and ratings faked."""

import os
import unittest
import uuid
from unittest.mock import patch

from services import analysis_setup
from services import compliance as compliance_service
from services.compliance_evidence import (
    evidence_outcome,
    needs_checklist,
    rate_file,
    settle_needs,
    settle_rating,
    suggest_files,
    write_needs,
)
from services.storage import supabase as storage
from tests.test_compliance import ComplianceTestCase, user

NEEDS = {
    "headline": "Show that access is actually reviewed",
    "explain": "A policy says it should happen; a record shows it did.",
    "needs": [
        {"key": "n1", "title": "Access review record", "note": None},
        {"key": "n2", "title": "Reviewer sign-off", "note": None},
    ],
}


def answer(filled="yes", dated="yes", reviewer="yes", matches="yes", covers=("n1", "n2"), blank=False):
    return {
        "blank_template": blank,
        "checks": {key: {"result": value, "note": f"{key} seen"} for key, value in
                   (("filled_in", filled), ("dated", dated), ("reviewer", reviewer), ("matches", matches))},
        "covers": list(covers),
        "summary": "An access review from March.",
    }


def file_evidence(evidence_id, verdict, covers=()):
    return {"evidence_id": evidence_id, "kind": "file", "verdict": verdict, "covers": list(covers)}


class RatingRulesTest(unittest.TestCase):
    def test_a_filled_in_dated_reviewed_matching_record_is_usable(self):
        rating = settle_rating(answer(), NEEDS)
        self.assertEqual((rating["verdict"], rating["covers"]), ("usable", ["n1", "n2"]))
        self.assertEqual([c["key"] for c in rating["checks"]], ["filled_in", "dated", "reviewer", "matches"])

    def test_an_empty_template_is_never_evidence_whatever_the_ai_says_it_covers(self):
        for case in (answer(blank=True), answer(filled="no"), answer(matches="no")):
            rating = settle_rating(case, NEEDS)
            self.assertEqual((rating["verdict"], rating["covers"]), ("not_evidence", []))

    def test_a_record_missing_a_date_or_reviewer_needs_checking_and_covers_nothing(self):
        for case in (answer(dated="no"), answer(reviewer="no"), answer(filled="unclear")):
            rating = settle_rating(case, NEEDS)
            self.assertEqual((rating["verdict"], rating["covers"]), ("needs_checking", []))

    def test_unknown_need_keys_are_dropped_and_a_single_need_is_covered(self):
        self.assertEqual(settle_rating(answer(covers=["n1", "n9"]), NEEDS)["covers"], ["n1"])
        one = {"needs": [{"key": "n1", "title": "Record", "note": None}]}
        self.assertEqual(settle_rating(answer(covers=[]), one)["covers"], ["n1"])

    def test_an_unknown_check_result_is_unclear(self):
        self.assertEqual({c["result"] for c in settle_rating({"checks": {"dated": "maybe"}}, NEEDS)["checks"]}, {"unclear"})

    def test_a_failed_or_unusable_ai_answer_is_no_rating(self):
        item = {"code": "A.8.2", "label": "Access"}
        with patch("services.compliance_evidence.processor.get_llm", side_effect=RuntimeError("LLM down")):
            self.assertEqual(rate_file(item, NEEDS, "log.pdf", "Access review", "English"), (None, 0))
            self.assertEqual(write_needs(item, "English"), (None, 0))
        rubbish = type("Reply", (), {"content": "Sorry, I can't help with that."})()
        llm = type("Llm", (), {"invoke": lambda self, prompt: rubbish})()
        with patch("services.compliance_evidence.processor.get_llm", return_value=(llm, None)):
            self.assertIsNone(rate_file(item, NEEDS, "log.pdf", "Access review", "English")[0])
            self.assertIsNone(write_needs(item, "English")[0])
        # No readable text is a rating: a person has to check the file.
        self.assertEqual(rate_file(item, NEEDS, "scan.png", "  ", "English")[0]["verdict"], "needs_checking")

    def test_needs_get_keys_and_an_empty_list_is_none(self):
        settled = settle_needs({"headline": "h", "needs": [{"title": "A"}, {"title": ""}, "x", {"title": "B"}]})
        self.assertEqual([(n["key"], n["title"]) for n in settled["needs"]], [("n1", "A"), ("n2", "B")])
        self.assertIsNone(settle_needs({"needs": []}))
        self.assertIsNone(settle_needs(None))


class OutcomeRulesTest(unittest.TestCase):
    def test_every_need_covered_makes_the_item_done(self):
        evidence = [file_evidence("e1", "usable", ["n1"]), file_evidence("e2", "usable", ["n2"])]
        outcome = evidence_outcome("incomplete", NEEDS, evidence, {})
        self.assertEqual((outcome["status"], outcome["needs_covered"], outcome["usable_count"]), ("done", 2, 2))

    def test_usable_proof_for_a_missing_item_makes_it_incomplete(self):
        outcome = evidence_outcome("missing", NEEDS, [file_evidence("e1", "usable", ["n1"])], {})
        self.assertEqual((outcome["status"], outcome["needs_covered"]), ("incomplete", 1))

    def test_a_note_never_covers_a_need(self):
        note = {"evidence_id": "e1", "kind": "note", "verdict": "self_declared", "covers": ["n1", "n2"]}
        outcome = evidence_outcome("incomplete", NEEDS, [note], {})
        self.assertEqual((outcome["status"], outcome["needs_covered"], outcome["self_declared_count"]), ("incomplete", 0, 1))
        self.assertEqual(evidence_outcome("missing", NEEDS, [note], {})["status"], "missing")

    def test_a_changed_or_deleted_file_covers_nothing(self):
        evidence = [file_evidence("e1", "usable", ["n1", "n2"])]
        for state in ("changed", "gone"):
            self.assertEqual(evidence_outcome("incomplete", NEEDS, evidence, {"e1": state})["status"], "incomplete")
        self.assertFalse(needs_checklist(NEEDS, evidence, {"e1": "changed"})[0]["covered"])
        self.assertEqual(needs_checklist(NEEDS, evidence, {})[0]["covered_by"], ["e1"])

    def test_evidence_only_raises_a_status_it_can(self):
        evidence = [file_evidence("e1", "usable", ["n1", "n2"])]
        for status in ("done", "not_applicable", "not_checked"):
            self.assertEqual(evidence_outcome(status, NEEDS, evidence, {})["status"], status)
        self.assertEqual(evidence_outcome("needs_decision", NEEDS, evidence, {})["status"], "done")
        self.assertIsNone(evidence_outcome("missing", NEEDS, [], {}))


class SuggestionRulesTest(unittest.TestCase):
    def test_record_like_files_about_the_requirement_come_first_and_attached_ones_are_left_out(self):
        candidates = [
            {"collection_id": "c1", "file_name": "Access review log 2026.xlsx", "title": "", "folder_path": ["IT"]},
            {"collection_id": "c2", "file_name": "Access control policy.pdf", "title": "", "folder_path": ["IT"]},
            {"collection_id": "c3", "file_name": "Holiday photos.jpg", "title": "", "folder_path": ["IT"]},
            {"collection_id": "c4", "file_name": "Access review minutes.docx", "title": "", "folder_path": []},
        ]
        item = {"code": "A.8.2", "label": "Access review"}
        picked = suggest_files(item, NEEDS, candidates, attached={("c4", "Access review minutes.docx")})
        self.assertEqual([p["file_name"] for p in picked], ["Access review log 2026.xlsx", "Access control policy.pdf"])
        self.assertEqual((picked[0]["record_like"], picked[0]["folder_path"]), (True, ["IT"]))


class ImageEvidenceTest(unittest.TestCase):
    """A photographed form is read with the OCR scanned PDFs use."""

    def setUp(self):
        import tempfile
        from PIL import Image

        handle, self.path = tempfile.mkstemp(suffix=".png")
        os.close(handle)
        Image.new("RGB", (40, 20), "white").save(self.path)
        self.addCleanup(os.remove, self.path)

    def test_an_image_is_one_page_of_ocr_text(self):
        from config import config
        from services.ingest.documents import CONTENT_TYPE_BY_EXT, DOCUMENT_EXTRACTORS, INLINE_VIEWABLE_EXTS

        extract = DOCUMENT_EXTRACTORS[".png"]
        self.assertIs(DOCUMENT_EXTRACTORS[".jpg"], extract)
        self.assertEqual(CONTENT_TYPE_BY_EXT[".jpeg"], "image/jpeg")
        self.assertIn(".png", INLINE_VIEWABLE_EXTS)
        with patch.object(config, "ocr_enabled", True), \
                patch("services.ingest.ocr.read_image_text", return_value="Signed by Dewi"):
            self.assertEqual(extract(self.path), [{"text": "Signed by Dewi", "page": 1}])
        with patch.object(config, "ocr_enabled", True), patch("services.ingest.ocr.read_image_text", return_value=""):
            self.assertIsNone(extract(self.path))
        with patch.object(config, "ocr_enabled", False):
            self.assertIsNone(extract(self.path))


class EvidenceEndpointTest(ComplianceTestCase):
    def setUp(self):
        super().setUp()
        for name in ("enforce_rate_limit", "log_token_usage"):
            patch.object(analysis_setup, name).start()
        patch.object(analysis_setup, "resolve_workspace_id", side_effect=lambda u: f"w-{u.user_id}").start()
        patch.object(analysis_setup, "enforce_plan_limit", return_value=None).start()
        patch.object(analysis_setup, "enforce_member_allocation", return_value=None).start()
        self.write_needs = patch.object(compliance_service, "write_needs", return_value=(NEEDS, 100)).start()
        self.rate = patch.object(compliance_service, "rate_file", return_value=(settle_rating(answer(), NEEDS), 200)).start()
        patch.object(compliance_service, "document_text", return_value="Access review, 3 March, signed by Dewi").start()

        self.folder = str(uuid.uuid4())
        self.assertTrue(storage.create_folder(self.folder, "02 IT Infra", self.owner.user_id))
        self.assertTrue(storage.set_collection_folder(self.target, self.folder))
        self.log = self.collection(self.owner, "Access review log")
        self.assertTrue(storage.set_collection_folder(self.log, self.folder))
        self.run = self.run_check(target_folder_ids=[self.folder]).json()
        self.run_id = self.run["run"]["run_id"]
        self.ids = {i["requirement_key"]: i["item_id"] for i in self.run["items"]}

    def url(self, key, run_id=None, item_id=None):
        return f"/api/v1/analysis/gap-analysis/{run_id or self.run_id}/items/{item_id or self.ids[key]}/evidence"

    def add_file(self, key="A.8.2", collection_id=None, who=None, source="sources"):
        body = {"kind": "file", "source": source, "collection_id": collection_id or self.log,
                "file_name": "Access review log.pdf" if (collection_id or self.log) == self.log else "Our policies.pdf"}
        return self.client(who or self.owner).post(self.url(key), json=body)

    def item(self, run_id, key):
        body = self.client(self.owner).get(f"/api/v1/analysis/gap-analysis/{run_id}").json()
        return next(i for i in body["items"] if i["requirement_key"] == key)

    def test_the_page_says_what_is_needed_once_and_suggests_files_from_the_same_folder(self):
        page = self.client(self.owner).get(self.url("A.8.2"))
        self.assertEqual(page.status_code, 200, page.text)
        body = page.json()
        self.assertEqual((body["headline"], [n["title"] for n in body["needs"]]),
                         (NEEDS["headline"], ["Access review record", "Reviewer sign-off"]))
        self.assertEqual((body["status"], body["ai_status"], body["evidence"], body["outcome"]), ("missing", "missing", [], None))
        self.assertEqual([s["file_name"] for s in body["suggestions"]], ["Access review log.pdf"])  # never the rule file
        self.client(self.owner).get(self.url("A.8.2"))
        self.write_needs.assert_called_once()

    def test_a_usable_file_covering_every_need_makes_the_item_done(self):
        resp = self.add_file(source="suggested")
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        evidence = body["evidence"][0]
        self.assertEqual((evidence["verdict"], evidence["source"], evidence["covers"], evidence["added_by_name"]),
                         ("usable", "suggested", ["n1", "n2"], self.owner.email))
        self.assertEqual((body["status"], body["outcome"]["needs_covered"], body["suggestions"]), ("done", 2, []))
        self.assertTrue(all(n["covered"] for n in body["needs"]))

        access = self.item(self.run_id, "A.8.2")
        self.assertEqual((access["status"], access["ai_status"], access["next_step"]), ("done", "missing", None))
        runs = self.client(self.owner).get("/api/v1/analysis/gap-analysis/runs").json()
        self.assertEqual((runs[0]["summary"]["done"], runs[0]["summary"]["missing"]), (2, 0))

    def test_evidence_still_incomplete_is_saved_and_the_status_stays(self):
        self.rate.return_value = (settle_rating(answer(covers=["n1"]), NEEDS), 200)
        body = self.add_file(key="A.9").json()
        self.assertEqual((body["status"], body["outcome"]["needs_covered"], body["outcome"]["needs_total"]),
                         ("incomplete", 1, 2))
        self.assertEqual(self.item(self.run_id, "A.9")["status"], "incomplete")

    def test_a_note_is_self_declared_and_covers_nothing(self):
        resp = self.client(self.owner).post(self.url("A.8.2"), json={
            "kind": "note", "note": "We review access every quarter.", "record_location": "HR binder, shelf 2"})
        body = resp.json()
        note = body["evidence"][0]
        self.assertEqual((note["verdict"], note["record_location"], note["covers"]), ("self_declared", "HR binder, shelf 2", []))
        self.assertEqual((body["status"], body["outcome"]["self_declared_count"]), ("missing", 1))
        self.rate.assert_not_called()
        empty = self.client(self.owner).post(self.url("A.8.2"), json={"kind": "note", "note": "  "})
        self.assertEqual(empty.status_code, 400)

    def test_an_empty_template_is_not_evidence_and_can_be_removed(self):
        self.rate.return_value = (settle_rating(answer(blank=True), NEEDS), 200)
        body = self.add_file().json()
        evidence_id = body["evidence"][0]["evidence_id"]
        self.assertEqual((body["evidence"][0]["verdict"], body["status"]), ("not_evidence", "missing"))
        removed = self.client(self.owner).delete(f"{self.url('A.8.2')}/{evidence_id}")
        self.assertEqual(removed.status_code, 200, removed.text)
        self.assertEqual((removed.json()["evidence"], removed.json()["outcome"]), ([], None))
        self.assertEqual(self.client(self.owner).delete(f"{self.url('A.8.2')}/{evidence_id}").status_code, 404)

    def test_what_can_be_attached(self):
        self.add_file()
        self.assertEqual(self.add_file().status_code, 409)  # already attached
        stranger = self.collection(user(), "Someone else's log")
        self.assertEqual(self.add_file(collection_id=stranger).status_code, 403)
        missing_file = self.client(self.owner).post(self.url("A.8.2"), json={
            "kind": "file", "source": "upload", "collection_id": self.target, "file_name": "nope.pdf"})
        self.assertEqual(missing_file.status_code, 400)
        self.assertEqual(self.client(self.owner).get(self.url("A.7.1")).status_code, 400)  # not checked
        self.assertEqual(self.client(user()).get(self.url("A.8.2")).status_code, 403)

    def test_a_later_run_keeps_the_evidence_until_its_file_changes(self):
        self.add_file()
        analysis_id = self.run["run"]["analysis_id"]
        second = self.run_check(analysis_id=analysis_id).json()
        access = next(i for i in second["items"] if i["requirement_key"] == "A.8.2")
        self.assertEqual((access["status"], access["ai_status"], access["trend"]), ("done", "missing", "unchanged"))

        # The log is uploaded again: it covers nothing until it is rated again.
        self.assertTrue(storage.register_collection(self.log, ["Access review log.pdf"], 9,
                                                    title="Access review log", owner_id=self.owner.user_id))
        third = self.run_check(analysis_id=analysis_id).json()
        access = next(i for i in third["items"] if i["requirement_key"] == "A.8.2")
        self.assertEqual(access["status"], "missing")

        # Opening the evidence page rates it again, and the item follows.
        self.rate.reset_mock()
        page = self.client(self.owner).get(self.url("A.8.2", third["run"]["run_id"], access["item_id"])).json()
        self.rate.assert_called_once()
        self.assertEqual((page["status"], page["evidence"][0]["file_state"]), ("done", "current"))

    def test_needs_the_ai_could_not_write_are_not_stored_and_asked_again(self):
        self.write_needs.return_value = (None, 0)
        resp = self.client(self.owner).get(self.url("A.8.2"))
        self.assertEqual(resp.status_code, 503, resp.text)
        self.assertEqual(storage.get_evidence_needs(self.run["run"]["analysis_id"]), {})
        self.write_needs.return_value = (NEEDS, 100)
        self.assertEqual(self.client(self.owner).get(self.url("A.8.2")).status_code, 200)
        self.assertEqual(self.write_needs.call_count, 2)

    def test_a_file_the_ai_could_not_check_is_not_stored(self):
        self.rate.return_value = (None, 0)
        resp = self.add_file()
        self.assertEqual(resp.status_code, 503, resp.text)
        self.assertEqual(self.client(self.owner).get(self.url("A.8.2")).json()["evidence"], [])
        self.rate.return_value = (settle_rating(answer(), NEEDS), 200)
        self.assertEqual(self.add_file().status_code, 200)  # trying again works

    def test_a_failed_recheck_keeps_the_old_rating_and_tries_again(self):
        self.add_file()
        self.assertTrue(storage.register_collection(self.log, ["Access review log.pdf"], 9,
                                                    title="Access review log", owner_id=self.owner.user_id))
        self.rate.return_value = (None, 0)
        page = self.client(self.owner).get(self.url("A.8.2")).json()
        evidence = page["evidence"][0]
        self.assertEqual((evidence["verdict"], evidence["file_state"], page["status"]), ("usable", "changed", "missing"))
        self.rate.return_value = (settle_rating(answer(), NEEDS), 200)
        page = self.client(self.owner).get(self.url("A.8.2")).json()
        self.assertEqual((page["evidence"][0]["file_state"], page["status"]), ("current", "done"))

    def test_a_correction_still_wins_over_the_evidence(self):
        self.add_file()
        url = f"/api/v1/analysis/gap-analysis/{self.run_id}/items/{self.ids['A.8.2']}/correction"
        self.client(self.owner).put(url, json={"kind": "not_applicable", "status": "not_applicable", "reason": "No access."})
        page = self.client(self.owner).get(self.url("A.8.2")).json()
        self.assertEqual((page["status"], page["corrected"]), ("not_applicable", True))
        self.assertEqual(self.item(self.run_id, "A.8.2")["status"], "not_applicable")


if __name__ == "__main__":
    unittest.main()
