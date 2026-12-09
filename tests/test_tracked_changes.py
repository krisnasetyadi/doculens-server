"""MS-1113 (spike): AI-suggested text written into an existing .docx as
tracked changes (services/word/tracked_changes.py). No database, no LLM."""

import copy
import io
import unittest
import zipfile
from datetime import datetime, timezone

from lxml import etree

from services.word.tracked_changes import (
    W,
    ChangeNotApplied,
    InsertSection,
    InsertSentence,
    ReplaceSentence,
    apply_tracked_changes,
)

WHEN = datetime(2026, 12, 9, 3, 0, tzinfo=timezone.utc)
AUTHOR = "Krisna (DocuLens AI)"


def backup_procedure() -> bytes:
    """A procedure the way MLT-INF-P05 is written: a header with its number
    and revision, numbered sections, a list Word numbers, a sentence split
    over runs with different formatting, and the approval block at the end."""
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "MLT-INF-P05 Prosedur Backup · Rev. 00"
    doc.add_heading("1. Tujuan", level=1)
    doc.add_paragraph("Prosedur ini mengatur pencadangan data sistem informasi Moonlay.")
    doc.add_heading("2. Ruang Lingkup", level=1)
    doc.add_paragraph("Berlaku untuk seluruh server produksi dan basis data.")
    doc.add_heading("3. Tanggung Jawab", level=1)
    doc.add_paragraph("Tim Infrastruktur menjalankan backup harian.")
    doc.add_heading("4. Prosedur", level=1)
    for step in ("Jalankan backup penuh setiap Minggu.", "Jalankan backup inkremental setiap hari.",
                 "Simpan salinan di lokasi terpisah."):
        doc.add_paragraph(step, style="List Number")
    mixed = doc.add_paragraph("Backup disimpan selama ")
    bold = mixed.add_run("30 hari")
    bold.bold = True
    bold.font.size = Pt(11)
    mixed.add_run(" sebelum dihapus. Log backup diperiksa setiap bulan.")
    doc.add_heading("5. Referensi", level=1)
    doc.add_paragraph("ISO/IEC 27001:2022 A.8.13.")
    doc.add_paragraph("Persetujuan")
    table = doc.add_table(rows=2, cols=3)
    for cell, text in zip(table.rows[0].cells, ("Dibuat oleh", "Diperiksa oleh", "Disetujui oleh")):
        cell.text = text
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def document_root(docx: bytes):
    with zipfile.ZipFile(io.BytesIO(docx)) as z:
        return etree.fromstring(z.read("word/document.xml"))


def accept_all(root):
    """What Word shows after Review → Accept All Changes."""
    root = copy.deepcopy(root)
    for el in root.iter(W + "del"):
        if el.getparent().tag != W + "rPr":
            el.getparent().remove(el)
    for el in list(root.iter(W + "ins")):
        parent = el.getparent()
        if parent.tag == W + "rPr":
            parent.remove(el)
            continue
        index = parent.index(el)
        for child in reversed(list(el)):
            parent.insert(index, child)
        parent.remove(el)
    return root


def reject_all(root):
    """What Word shows after Review → Reject All Changes."""
    root = copy.deepcopy(root)
    for p in list(root.iter(W + "p")):
        if p.find(f"{W}pPr/{W}rPr/{W}ins") is not None:
            p.getparent().remove(p)
    for el in list(root.iter(W + "ins")):
        el.getparent().remove(el)
    for el in list(root.iter(W + "del")):
        parent = el.getparent()
        index = parent.index(el)
        for child in reversed(list(el)):
            parent.insert(index, child)
        parent.remove(el)
    for t in root.iter(W + "delText"):
        t.tag = W + "t"
    return root


def paragraphs(root):
    """(paragraph properties, text) of every paragraph, tables included."""
    out = []
    for p in root.iter(W + "p"):
        properties = p.find(W + "pPr")
        out.append((etree.tostring(properties, method="c14n") if properties is not None else b"",
                    "".join(t.text or "" for t in p.iter(W + "t"))))
    return out


def texts(root):
    return [text for _, text in paragraphs(root)]


RESTORE_TEST = InsertSection(
    after="Log backup diperiksa setiap bulan.",
    heading="5. Uji Pemulihan",
    paragraphs=["Uji pemulihan dilakukan setiap tiga bulan dari salinan backup terbaru.",
                "Hasil uji dicatat dan ditinjau oleh Kepala Infrastruktur."],
    heading_like="4. Prosedur",
)


class TrackedChangesTest(unittest.TestCase):
    def setUp(self):
        self.original = backup_procedure()
        self.changes = [
            RESTORE_TEST,
            InsertSentence(paragraph="Tim Infrastruktur menjalankan backup harian.",
                           text="Kepala Infrastruktur meninjau laporan backup setiap minggu."),
            ReplaceSentence(paragraph="Backup disimpan selama",
                            old="Log backup diperiksa setiap bulan.",
                            new="Log backup diperiksa setiap minggu dan hasilnya dicatat."),
        ]
        self.result = apply_tracked_changes(self.original, self.changes, AUTHOR, WHEN)
        self.root = document_root(self.result.docx)

    def test_every_change_is_a_revision_by_the_user(self):
        revisions = list(self.root.iter(W + "ins")) + list(self.root.iter(W + "del"))
        # Section: 3 paragraph marks + 3 runs; sentence: 1; replacement: 1 del + 1 ins.
        self.assertEqual((len(revisions), self.result.revisions), (9, 9))
        self.assertEqual({(r.get(W + "author"), r.get(W + "date")) for r in revisions},
                         {(AUTHOR, "2026-12-09T03:00:00Z")})
        ids = [r.get(W + "id") for r in revisions]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len(self.result.applied), 3)

    def test_accepting_everything_reads_as_the_ai_proposed(self):
        accepted = texts(accept_all(self.root))
        # These headings carry their number as text, so the typed "5." stays.
        start = accepted.index("5. Uji Pemulihan")
        self.assertEqual(accepted[start - 1],
                         "Backup disimpan selama 30 hari sebelum dihapus. "
                         "Log backup diperiksa setiap minggu dan hasilnya dicatat.")
        self.assertEqual(accepted[start + 1:start + 3], list(RESTORE_TEST.paragraphs))
        self.assertIn("Tim Infrastruktur menjalankan backup harian. "
                      "Kepala Infrastruktur meninjau laporan backup setiap minggu.", accepted)

    def test_rejecting_everything_gives_back_the_original(self):
        self.assertEqual(paragraphs(reject_all(self.root)), paragraphs(document_root(self.original)))

    def test_nothing_outside_document_xml_changes(self):
        with zipfile.ZipFile(io.BytesIO(self.original)) as before, zipfile.ZipFile(io.BytesIO(self.result.docx)) as after:
            self.assertEqual(before.namelist(), after.namelist())
            for name in before.namelist():
                if name != "word/document.xml":
                    self.assertEqual(before.read(name), after.read(name), name)  # header, styles, numbering

    def test_the_approval_block_and_the_numbered_list_are_untouched(self):
        def table(root):
            return etree.tostring(root.find(f"{W}body/{W}tbl"), method="c14n")
        self.assertEqual(table(self.root), table(document_root(self.original)))
        numbered = [p for p in paragraphs(self.root) if b"ListNumber" in p[0]]
        self.assertEqual([text for _, text in numbered],
                         ["Jalankan backup penuh setiap Minggu.", "Jalankan backup inkremental setiap hari.",
                          "Simpan salinan di lokasi terpisah."])

    def test_the_replaced_sentence_keeps_the_formatting_around_it(self):
        paragraph = next(p for p in self.root.iter(W + "p") if "Backup disimpan" in "".join(p.itertext()))
        bold = [r for r in paragraph.iter(W + "r") if r.find(f"{W}rPr/{W}b") is not None]
        self.assertEqual(["".join(r.itertext()) for r in bold], ["30 hari"])  # not part of the change
        deleted = paragraph.find(W + "del")
        self.assertEqual("".join(t.text for t in deleted.iter(W + "delText")), "Log backup diperiksa setiap bulan.")
        self.assertEqual(deleted.getnext().tag, W + "ins")

    def test_the_new_heading_looks_like_the_others(self):
        heading = next(p for p in self.root.iter(W + "p") if "".join(p.itertext()) == "5. Uji Pemulihan")
        self.assertEqual(heading.find(f"{W}pPr/{W}pStyle").get(W + "val"), "Heading1")
        self.assertIsNotNone(heading.find(f"{W}pPr/{W}rPr/{W}ins"))  # rejecting removes the paragraph

    def test_python_docx_still_opens_it(self):
        from docx import Document
        Document(io.BytesIO(self.result.docx))


def with_document_xml(docx: bytes, edit) -> bytes:
    """The same package with word/document.xml passed through `edit` (text in, text out)."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(docx)) as source, zipfile.ZipFile(out, "w") as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "word/document.xml":
                data = edit(data.decode("utf-8")).encode("utf-8")
            target.writestr(info, data)
    return out.getvalue()


class NumberedHeadingsTest(unittest.TestCase):
    STEP = "Simpan salinan di lokasi terpisah."

    def new_heading(self, docx):
        change = InsertSection(after=self.STEP, heading="4. Verifikasi backup", paragraphs=[], heading_like=self.STEP)
        root = document_root(apply_tracked_changes(docx, [change], AUTHOR, WHEN).docx)
        return next(t for t in texts(root) if "Verifikasi backup" in t)

    def test_word_numbers_the_new_heading_so_the_typed_number_is_dropped(self):
        # The step's style (List Number) is numbered by Word, like its neighbours.
        self.assertEqual(self.new_heading(backup_procedure()), "Verifikasi backup")

    def test_numbering_switched_off_keeps_the_typed_number(self):
        # numId 0 on the paragraph switches its style's numbering off: Word writes no number.
        def switch_off(xml):
            start = xml.index(self.STEP)
            paragraph = xml.rindex("<w:p>", 0, start) if "<w:p>" in xml[:start] else xml.rindex("<w:p ", 0, start)
            properties = xml.index("<w:pPr>", paragraph) + len("<w:pPr>")
            return xml[:properties] + '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>' + xml[properties:]
        self.assertEqual(self.new_heading(with_document_xml(backup_procedure(), switch_off)), "4. Verifikasi backup")


class RefusedChangesTest(unittest.TestCase):
    def setUp(self):
        self.original = backup_procedure()

    def refused(self, change):
        with self.assertRaises(ChangeNotApplied) as raised:
            apply_tracked_changes(self.original, [change], AUTHOR, WHEN)
        return raised.exception.reason

    def test_a_paragraph_that_is_not_there(self):
        self.assertIn("no paragraph contains", self.refused(InsertSentence("Bab 9", "Teks.")))

    def test_a_paragraph_found_twice(self):
        # Two list steps and "menjalankan backup": matching ignores case.
        self.assertIn("3 paragraphs", self.refused(InsertSentence("Jalankan backup", "Teks.")))

    def test_a_sentence_that_is_not_in_the_paragraph(self):
        self.assertIn("not in the paragraph",
                      self.refused(ReplaceSentence("Backup disimpan selama", "Tidak ada.", "Baru.")))

    def test_a_section_after_a_paragraph_in_a_table(self):
        change = InsertSection(after="Disetujui oleh", heading="6. Lampiran", paragraphs=["Teks."],
                               heading_like="4. Prosedur")
        self.assertIn("inside a table", self.refused(change))

    def test_a_document_declaring_a_dtd_is_refused_and_reads_no_file(self):
        def external_entity(xml):
            xml = xml.replace("?>", '?><!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/hosts">]>', 1)
            return xml.replace("Prosedur ini mengatur", "&x;Prosedur ini mengatur", 1)
        with self.assertRaises(ValueError) as raised:
            apply_tracked_changes(with_document_xml(self.original, external_entity),
                                  [InsertSentence("Tim Infrastruktur", "Teks.")], AUTHOR, WHEN)
        self.assertNotIsInstance(raised.exception, ChangeNotApplied)

    def test_a_change_needs_an_author(self):
        with self.assertRaises(ValueError):
            apply_tracked_changes(self.original, [InsertSentence("Tujuan", "x")], " ", WHEN)

    def test_nothing_is_written_when_one_change_fails(self):
        with self.assertRaises(ChangeNotApplied):
            apply_tracked_changes(self.original, [RESTORE_TEST, InsertSentence("Bab 9", "x")], AUTHOR, WHEN)


if __name__ == "__main__":
    unittest.main()
