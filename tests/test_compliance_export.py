"""MS-1119: "Download for auditor", the analysis as an Excel checklist
(services/compliance_export.py, wired up in services/compliance.py
export_run). The row rules run without a database; the endpoint tests run
against real SQL in a throwaway schema (testing_db) and are skipped when no
database is reachable."""

import io
import unittest

from openpyxl import load_workbook

from services.compliance_export import COLUMNS, auditor_rows, render_xlsx
from services.storage import supabase as storage
from tests.test_compliance import POINTER, ComplianceTestCase, user

HEADERS = [header for header, _ in COLUMNS]


def finding(**extra):
    return {"verdict": "partial", "text": "x", "quote": None, "location": None, "suggested_place": None, "searched": None, **extra}


class RowsTest(unittest.TestCase):
    def test_a_corrected_item_shows_the_status_in_use_and_why(self):
        # As present_item leaves it: the correction's reason shown, the AI's own summary kept apart.
        item = {"code": "A.8.2", "label": "Access", "requirement_key": "A.8.2", "status": "done", "ai_status": "missing",
                "correction": {"status": "done", "reason": "The review is in the HR folder.", "corrected_by_name": "Dewi"},
                "findings": [finding(location=POINTER)], "summary": "The review is in the HR folder.",
                "ai_summary": "No access review was found."}
        row = auditor_rows([item], {}, {})[0]
        self.assertEqual((row["No."], row["Requirement"], row["Status"], row["AI status"], row["Correction reason"], row["Corrected by"]),
                         ("A.8.2", "Access", "Done", "Missing", "The review is in the HR folder.", "Dewi"))
        self.assertEqual((row["Document & location"], row["Notes"], row["Auditor notes"]),
                         ("policy.pdf · p. 2", "No access review was found.", ""))

    def test_evidence_that_raised_the_status_shows_what_the_ai_said(self):
        row = auditor_rows([{"code": "A.9", "label": "Backup", "status": "incomplete", "ai_status": "missing", "findings": []}], {}, {})[0]
        self.assertEqual((row["Status"], row["AI status"], row["Correction reason"]), ("Incomplete", "Missing", ""))

    def test_a_run_stored_before_pointers_still_names_the_number_and_the_place(self):
        legacy = {"code": None, "label": "A.5.1 Policies for information security", "status": "done", "ai_status": "done",
                  "findings": [finding(location=None, text="Approved yearly")], "source_citation": "policy.pdf p.3"}
        row = auditor_rows([legacy], {}, {})[0]
        self.assertEqual((row["No."], row["Requirement"], row["Document & location"]),
                         ("A.5.1", "Policies for information security", "policy.pdf p.3"))
        self.assertEqual(auditor_rows([{"label": "Screening", "status": "done", "findings": []}], {}, {})[0]["No."], "")

    def test_not_checked_is_never_missing_and_uncorrected_leaves_the_ai_columns_empty(self):
        rows = auditor_rows([
            {"code": "A.7.1", "label": "Screening", "status": "not_checked", "ai_status": "not_checked", "findings": []},
            {"code": "A.9", "label": "Backup", "status": "incomplete", "ai_status": "incomplete", "sign_off": "not_signed",
             "summary": "Restore tests every 3 months.",
             "findings": [finding(location=POINTER), finding(location=POINTER),
                          finding(location=None, searched="Searched 2 folders (5 documents)")]},
        ], {}, {})
        self.assertEqual((rows[0]["Status"], rows[0]["AI status"], rows[0]["Correction reason"]), ("Not checked", "", ""))
        # Not signed off: Status filters with the other Incomplete ones, Notes says why.
        self.assertEqual((rows[1]["Status"], rows[1]["Notes"]),
                         ("Incomplete", "Not signed off: the new version's approval block is empty.\nRestore tests every 3 months."))
        # Each place once; where the AI looked when nothing was found.
        self.assertEqual(rows[1]["Document & location"], "policy.pdf · p. 2\nSearched: Searched 2 folders (5 documents)")

    def test_evidence_lists_files_with_their_rating_and_notes_as_self_declared(self):
        evidence = {"A.9": [
            {"evidence_id": "e1", "kind": "file", "file_name": "restore-log.xlsx", "verdict": "usable"},
            {"evidence_id": "e2", "kind": "file", "file_name": "old.pdf", "verdict": "needs_checking"},
            {"evidence_id": "e3", "kind": "note", "note": "Restore tested on 3 Nov", "record_location": "IT logbook", "verdict": "self_declared"},
        ]}
        row = auditor_rows([{"requirement_key": "A.9", "status": "done", "findings": []}], evidence, {"e2": "changed"})[0]
        self.assertEqual(row["Evidence"].split("\n"), [
            "restore-log.xlsx: Usable", "old.pdf: Needs checking (changed since rated)",
            "Self-declared: Restore tested on 3 Nov (record: IT logbook)",
        ])


class FileStatesTest(unittest.TestCase):
    def test_each_collection_is_looked_up_once(self):
        from unittest.mock import patch
        from services import compliance as compliance_service
        evidence = [{"evidence_id": f"e{n}", "kind": "file", "collection_id": "c1", "file_name": f"f{n}.pdf",
                     "content_version": "v"} for n in range(5)]
        with patch("services.compliance_evidence.supabase_storage.get_collection", return_value=None) as lookup:
            states = compliance_service._file_states(evidence)
        self.assertEqual(lookup.call_count, 1)
        self.assertEqual(set(states.values()), {"gone"})


class WorkbookTest(unittest.TestCase):
    def test_the_checklist_can_be_filtered_and_text_never_runs_as_a_formula(self):
        rows = auditor_rows([{"code": "A.1", "label": "=HYPERLINK(\"http://x\",\"click\")", "status": "done", "findings": []}], {}, {})
        content = render_xlsx({"goal": "ISO audit", "framework_name": "ISO 27001", "searched": {"folders": ["IT"], "document_count": 4}},
                              rows, {"done": 1}, 2)
        book = load_workbook(io.BytesIO(content))
        sheet = book["Checklist"]
        self.assertEqual([c.value for c in sheet[1]], HEADERS)
        self.assertEqual(sheet.auto_filter.ref, "A1:J2")
        self.assertEqual(sheet.freeze_panes, "C2")
        cell = sheet["B2"]
        self.assertEqual((cell.value, cell.data_type), ('=HYPERLINK("http://x","click")', "s"))
        self.assertEqual(book["About"]["A1"].value, "Analysis")
        about = {row[0].value: row[1].value for row in book["About"].iter_rows()}
        self.assertEqual((about["Analysis"], about["Folders"], about["Documents checked"]), ("ISO audit", "IT", "4"))
        self.assertTrue(about["Result"].startswith("Done 1, Incomplete 0"))
        self.assertTrue(about["Not checked"].startswith("2 requirement(s)"))


    def test_control_characters_and_very_long_text_still_give_a_file(self):
        rows = auditor_rows([{"code": "A.1", "label": "Line\x0bbreak\x00 from Word", "status": "done", "findings": [],
                              "summary": "x" * 40_000}], {}, {})
        sheet = load_workbook(io.BytesIO(render_xlsx({}, rows, {}, 0)))["Checklist"]
        self.assertEqual(sheet["B2"].value, "Linebreak from Word")
        notes = sheet["I2"].value
        self.assertEqual(len(notes), 32_767)
        self.assertTrue(notes.endswith("… (truncated)"))


class ExportEndpointTest(ComplianceTestCase):
    def setUp(self):
        super().setUp()
        self.run = self.run_check().json()
        self.run_id = self.run["run"]["run_id"]
        self.ids = {i["requirement_key"]: i["item_id"] for i in self.run["items"]}

    def export(self, fmt, who=None):
        return self.client(who or self.owner).get(f"/api/v1/analysis/gap-analysis/{self.run_id}/export", params={"format": fmt})

    def test_download_for_auditor_gives_one_row_per_requirement(self):
        self.client(self.owner).put(f"/api/v1/analysis/gap-analysis/{self.run_id}/items/{self.ids['A.8.2']}/correction",
                                    json={"kind": "wrong_status", "status": "done", "reason": "The review is in HR."})
        storage.add_evidence({"analysis_id": self.run["run"]["analysis_id"], "requirement_key": "A.9", "kind": "note",
                              "source": "note", "note": "Backups checked weekly", "verdict": "self_declared"})
        resp = self.export("xlsx")
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.headers["content-type"], "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        self.assertIn(f'gap-analysis-{self.run_id}.xlsx', resp.headers["content-disposition"])
        sheet = load_workbook(io.BytesIO(resp.content))["Checklist"]
        rows = {r[0]: dict(zip(HEADERS, r)) for r in sheet.iter_rows(min_row=2, values_only=True)}
        self.assertEqual(set(rows), {"A.5.1", "A.8.2", "A.9", "A.7.1"})
        self.assertEqual((rows["A.8.2"]["Status"], rows["A.8.2"]["AI status"], rows["A.8.2"]["Correction reason"]),
                         ("Done", "Missing", "The review is in HR."))
        self.assertEqual(rows["A.8.2"]["Notes"], "No access review.")  # the AI's own summary, not the reason again
        self.assertEqual(rows["A.7.1"]["Status"], "Not checked")
        self.assertEqual(rows["A.9"]["Evidence"], "Self-declared: Backups checked weekly")
        self.assertEqual(rows["A.5.1"]["Document & location"], "policy.pdf · p. 2")

    def test_markdown_and_pdf_keep_working_and_others_are_refused(self):
        self.assertEqual(self.export("markdown").status_code, 200)
        self.assertEqual(self.export("pdf").status_code, 200)
        self.assertEqual(self.export("csv").status_code, 422)
        self.assertEqual(self.export("xlsx", who=user()).status_code, 403)


if __name__ == "__main__":
    unittest.main()
