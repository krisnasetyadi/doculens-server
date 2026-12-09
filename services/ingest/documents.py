import pdfplumber
import os
import logging
import re
import subprocess
import urllib.parse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS # type: ignore
from langchain_core.documents import Document
from config import config
from services.ingest.ocr import PdfOcr, SlideOcr
from services.ingest.progress import ProgressCallback

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path, on_page=None, on_ocr_page=None, ocr_stats=None):
    """Extract page-by-page clean text and page numbers from PDF.

    A page with no embedded text (a scan) is read with OCR instead, so mixed
    PDFs keep every page. on_ocr_page(page, total) fires before each OCR'd
    page; ocr_stats, when given, collects what OCR read and what it skipped."""
    pages_data = []
    ocr = PdfOcr(pdf_path, ocr_stats)
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                page_text = re.sub(r'\s+', ' ', page.extract_text() or '').strip()
                if ocr.needs_ocr(page_text):
                    if on_ocr_page:
                        on_ocr_page(page_num, len(pdf.pages))
                    page_text = ocr.read_page(page_num - 1, page_text)
                if page_text:
                    pages_data.append({
                        "text": page_text,
                        "page": page_num
                    })
                if on_page:
                    on_page(page_num, len(pdf.pages))
        return pages_data if pages_data else None
    except Exception as e:
        logger.error(f"Failed to extract text from {pdf_path}: {str(e)}")
        return None
    finally:
        ocr.close()


def extract_text_from_docx(docx_path):
    """Extract paragraph + table text from a Word document as one page-like
    block — same {"text", "page"} shape as extract_text_from_pdf so the
    downstream chunking/indexing code doesn't need to know the source format."""
    try:
        import docx
        document = docx.Document(docx_path)
        parts = [p.text for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    parts.append(row_text)
        text = re.sub(r'\s+', ' ', "\n".join(parts)).strip()
        return [{"text": text, "page": 1}] if text else None
    except Exception as e:
        logger.error(f"Failed to extract text from {docx_path}: {str(e)}")
        return None


# A short numbered line such as "4. Backup" or "4.2 Restore test" reads as a
# heading even in documents that never use Word's Heading styles.
_NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*[.)]?\s+\S")
_DOCX_HEADING_MAX_CHARS = 120


def _is_docx_heading(paragraph) -> bool:
    style = (paragraph.style.name if paragraph.style is not None else "") or ""
    if style.lower().startswith(("heading", "title", "judul")):
        return True
    text = paragraph.text.strip()
    if len(text) > _DOCX_HEADING_MAX_CHARS or not _NUMBERED_HEADING.match(text):
        return False
    runs = [r for r in paragraph.runs if r.text.strip()]
    return bool(runs) and all(r.bold for r in runs)


def extract_docx_blocks(docx_path):
    """MS-1112: a Word document as numbered paragraphs under their section
    heading, in reading order (tables included, one paragraph per row), so a
    finding can point at "Section 4, paragraph 2" instead of the whole file.
    Paragraph numbers restart at 1 under each heading; text before the first
    heading has section None. `section_index` counts the headings (0 before
    the first one), so two sections with the same title ("Scope" twice) are
    still told apart. Returns [] when the file can't be read."""
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        document = docx.Document(docx_path)
        blocks = []
        section = None
        section_index = 0
        number = 0

        def add(text):
            nonlocal number
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                number += 1
                blocks.append({"section": section, "section_index": section_index, "paragraph": number, "text": text})

        for child in document.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                paragraph = Paragraph(child, document)
                if paragraph.text.strip() and _is_docx_heading(paragraph):
                    section = re.sub(r"\s+", " ", paragraph.text).strip()
                    section_index += 1
                    number = 0
                else:
                    add(paragraph.text)
            elif tag == "tbl":
                for row in Table(child, document).rows:
                    add(" | ".join(cell.text.strip() for cell in row.cells).strip(" |"))
        return blocks
    except Exception as e:
        logger.error(f"Failed to read Word structure from {docx_path}: {str(e)}")
        return []


def extract_xlsx_blocks(xlsx_path):
    """MS-1112: every non-empty spreadsheet row with its sheet name and its row
    number as Excel shows it, written "header: value" like the indexed text, so
    a finding can point at "Sheet Access, row 7". The first non-empty row of a
    sheet is its header and is not a block itself."""
    try:
        import openpyxl
        workbook = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        blocks = []
        for sheet in workbook.worksheets:
            header = None
            for cells in sheet.iter_rows():
                row = tuple(getattr(c, "value", None) for c in cells)
                if not any(v is not None and str(v).strip() for v in row):
                    continue
                # From the cell, not a counter: read-only mode may skip empty rows.
                row_number = next(c.row for c in cells if getattr(c, "row", None))
                if header is None:
                    header = row
                    continue
                if len(header) == len(row):
                    text = ", ".join(f"{h}: {v}" for h, v in zip(header, row) if v is not None)
                else:
                    text = ", ".join(str(v) for v in row if v is not None)
                blocks.append({"sheet": sheet.title, "row": row_number, "text": text})
        workbook.close()
        return blocks
    except Exception as e:
        logger.error(f"Failed to read spreadsheet rows from {xlsx_path}: {str(e)}")
        return []


def extract_text_from_doc(doc_path):
    """Extract text from a legacy binary .doc file via the `antiword` CLI.
    python-docx only understands the modern .docx XML format — the old
    binary .doc layout has no reliable pure-Python parser, so this shells
    out like the app already does elsewhere (e.g. reportlab for PDF export).
    Requires the `antiword` system package (added to the Dockerfile for
    deployment); if it's missing — e.g. a local dev machine without it —
    this logs and returns None, same as every other extractor's failure path,
    instead of crashing the whole upload."""
    try:
        result = subprocess.run(
            [config.antiword_path, doc_path],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.error(f"antiword failed for {doc_path}: {result.stderr.strip()}")
            return None
        text = re.sub(r'\s+', ' ', result.stdout).strip()
        return [{"text": text, "page": 1}] if text else None
    except FileNotFoundError:
        logger.error(
            f"antiword not found at '{config.antiword_path}' — cannot extract text from "
            "legacy .doc files. Install it (e.g. `apt-get install antiword`), or if it's "
            "already installed but not on this process's PATH, set ANTIWORD_PATH in .env "
            "to its full path."
        )
        return None
    except Exception as e:
        logger.error(f"Failed to extract text from {doc_path}: {str(e)}")
        return None


def extract_text_from_csv(csv_path):
    """Extract CSV rows as readable "header: value" text, one page-like block.

    Tries the same encoding fallback list as extract_text_from_txt below
    (utf-8-sig first so a BOM from Excel's own "CSV UTF-8" export doesn't
    leak into the header, then plain utf-8, then cp1252/latin-1). A CSV
    "downloaded"/"saved as" from Excel on Windows is routinely cp1252, not
    utf-8: smart quotes, en/em dashes and similar punctuation sit at byte
    values (e.g. 0x93, 0x94) that are not valid UTF-8 start bytes, so a
    utf-8-only read raises UnicodeDecodeError on the first such character
    and the whole file was rejected with "no text could be extracted",
    even though every other row was perfectly readable.
    """
    import csv as csv_module

    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(csv_path, encoding=enc, newline="") as f:
                rows_text = []
                reader = csv_module.reader(f)
                header = next(reader, None)
                for row in reader:
                    if header and len(header) == len(row):
                        line = ", ".join(f"{h}: {v}" for h, v in zip(header, row))
                    else:
                        line = ", ".join(row)
                    if line.strip(", "):
                        rows_text.append(line)
            text = "\n".join(rows_text).strip()
            return [{"text": text, "page": 1}] if text else None
        except UnicodeDecodeError:
            continue
        except Exception as e:
            logger.error(f"Failed to extract text from {csv_path}: {str(e)}")
            return None

    logger.error(f"Failed to decode CSV file {csv_path} with any supported encoding")
    return None


def extract_text_from_xlsx(xlsx_path):
    """Extract every sheet's rows as readable text — one page-like block per sheet
    (so a multi-sheet workbook chunks/cites per sheet, similar to per-page PDF text)."""
    try:
        import openpyxl
        workbook = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
        pages_data = []
        for sheet_index, sheet in enumerate(workbook.worksheets, 1):
            rows_iter = sheet.iter_rows(values_only=True)
            header = next(rows_iter, None)
            lines = []
            for row in rows_iter:
                if header and len(header) == len(row):
                    line = ", ".join(f"{h}: {v}" for h, v in zip(header, row) if v is not None)
                else:
                    line = ", ".join(str(v) for v in row if v is not None)
                if line.strip(", "):
                    lines.append(line)
            sheet_text = "\n".join(lines).strip()
            if sheet_text:
                pages_data.append({"text": f"[Sheet: {sheet.title}]\n{sheet_text}", "page": sheet_index})
        return pages_data if pages_data else None
    except Exception as e:
        logger.error(f"Failed to extract text from {xlsx_path}: {str(e)}")
        return None


def extract_text_from_txt(txt_path):
    """Read a plain-text file, trying a few encodings — one page-like block."""
    text = None
    for enc in ("utf-8", "utf-8-sig", "utf-16", "latin-1"):
        try:
            with open(txt_path, encoding=enc) as f:
                text = f.read()
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        logger.error(f"Failed to decode text file {txt_path} with any supported encoding")
        return None
    text = text.strip()
    return [{"text": text, "page": 1}] if text else None


# MS-910: a slide with less text than this (a title or section divider) is
# carried into the next slide and cited as that slide, so it still gives the
# AI context; a short last slide joins the one before it. Kept low so slides
# with real content keep their own slide number, as uploaded PDFs keep each page.
PPTX_MIN_SLIDE_CHARS = 80


def _pptx_shapes(shapes):
    """Every shape on a slide, with grouped shapes flattened."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _pptx_shapes(shape.shapes)
        else:
            yield shape


def _pptx_picture_text(ocr, slide_number, picture, total, on_ocr_page):
    """OCR'd text of one slide picture; icons, logos and pictures that cannot
    be loaded (linked, not embedded) give ""."""
    try:
        width, height = picture.image.size
        blob = picture.image.blob
    except Exception as e:
        logger.warning(f"Skipping a picture on slide {slide_number}: {str(e)}")
        return ""
    if width * height < config.ocr_min_picture_pixels:
        return ""
    if on_ocr_page:
        on_ocr_page(slide_number, total)
    return ocr.read_picture(slide_number, blob)


def _pptx_slide_parts(slide, ocr=None, slide_number=0, total=0, on_ocr_page=None):
    """The text pieces of one slide in reading order, speaker notes last."""
    from pptx.shapes.picture import Picture
    parts = []
    for shape in _pptx_shapes(slide.shapes):
        if shape.has_text_frame:
            parts.append(shape.text_frame.text)
        elif shape.has_table:
            parts.extend(" | ".join(cell.text for cell in row.cells) for row in shape.table.rows)
        elif ocr and isinstance(shape, Picture):
            parts.append(_pptx_picture_text(ocr, slide_number, shape, total, on_ocr_page))
    if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
        notes = slide.notes_slide.notes_text_frame.text.strip()
        if notes:
            parts.append(f"Speaker notes: {notes}")
    return parts


def _pptx_slide_text(slide, *args):
    return re.sub(r'\s+', ' ', " ".join(_pptx_slide_parts(slide, *args))).strip()


def pptx_preview_lines(pptx_path):
    """A deck as lines for the text viewer: a "Slide N" line, then that
    slide's text, for every visible slide. Pictures are not OCR'd here, so
    opening a preview stays instant. Also returns the index of each slide's
    "Slide N" line, so a source card can open the viewer at its slide."""
    from pptx import Presentation
    lines, slide_offsets = [], {}
    for slide_number, slide in enumerate(Presentation(pptx_path).slides, 1):
        if slide._element.get("show") == "0":
            continue
        slide_offsets[slide_number] = len(lines)
        lines.append(f"Slide {slide_number}")
        try:
            parts = _pptx_slide_parts(slide)
        except Exception as e:
            logger.warning(f"Preview skipped slide {slide_number} of {pptx_path}: {str(e)}")
            parts = []
        lines.extend(line.strip() for part in parts for line in part.splitlines() if line.strip())
    return lines, slide_offsets


def extract_text_from_pptx(pptx_path, on_page=None, on_ocr_page=None, ocr_stats=None):
    """Extract the text of every visible slide of a PowerPoint deck: text
    boxes, shapes, tables, grouped shapes, speaker notes, and the text inside
    slide pictures (OCR, as for scanned PDF pages). The slide number is the
    page number. A slide that cannot be read is skipped and the rest of the
    deck is kept; hidden slides are left out. The callbacks and ocr_stats
    work as in extract_text_from_pdf."""
    try:
        from pptx import Presentation
        deck = Presentation(pptx_path)
    except Exception as e:
        logger.error(f"Failed to open presentation {pptx_path}: {str(e)}")
        return None
    ocr = SlideOcr(pptx_path, ocr_stats)
    total = len(deck.slides)
    pages_data, carried, carried_from = [], "", None
    for slide_number, slide in enumerate(deck.slides, 1):
        if slide._element.get("show") == "0":
            continue
        try:
            text = _pptx_slide_text(slide, ocr, slide_number, total, on_ocr_page)
        except Exception as e:
            logger.warning(f"Skipping slide {slide_number} of {pptx_path}: {str(e)}")
            text = ""
        if on_page:
            on_page(slide_number, total)
        if not text:
            continue
        text = f"{carried} {text}" if carried else text
        if len(text) < PPTX_MIN_SLIDE_CHARS:
            carried, carried_from = text, carried_from or slide_number
            continue
        pages_data.append({"text": text, "page": slide_number})
        carried, carried_from = "", None
    if carried and pages_data:
        pages_data[-1]["text"] += " " + carried
    elif carried:
        pages_data.append({"text": carried, "page": carried_from})
    return pages_data if pages_data else None


def extract_text_from_image(image_path):
    """A photo or scan (PNG, JPG) read with the OCR scanned PDFs use: one
    page-like block, or None when OCR is off or finds no text (MS-1116: a
    photographed signed form or logbook page is evidence too)."""
    if not config.ocr_enabled:
        logger.warning("Image %s skipped: OCR is turned off", image_path)
        return None
    from PIL import Image
    from services.ingest.ocr import read_image_text

    try:
        with Image.open(image_path) as picture:
            text = read_image_text(picture.convert("RGB"))
    except Exception as e:
        logger.error("Failed to read image %s: %s", image_path, e)
        return None
    return [{"text": text, "page": 1}] if text else None


# Dispatch table for process_pdfs — keyed by lowercase file extension. PDF
# stays the default fallback so any caller relying on the old PDF-only
# behavior (e.g. a file with no/unknown extension) sees no change.
DOCUMENT_EXTRACTORS = {
    ".pdf": extract_text_from_pdf,
    ".docx": extract_text_from_docx,
    ".doc": extract_text_from_doc,
    ".csv": extract_text_from_csv,
    ".xlsx": extract_text_from_xlsx,
    ".txt": extract_text_from_txt,
    ".pptx": extract_text_from_pptx,
    ".png": extract_text_from_image,
    ".jpg": extract_text_from_image,
    ".jpeg": extract_text_from_image,
}

# Mirrors DOCUMENT_EXTRACTORS' key set — keyed by lowercase file extension,
# used wherever an uploaded document's real MIME type needs to be recorded
# (e.g. S3 object metadata) instead of assuming PDF.
CONTENT_TYPE_BY_EXT = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".doc": "application/msword",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

# MS-414: extensions a browser actually renders on its own in a tab or iframe.
# Everything else in CONTENT_TYPE_BY_EXT is served as a download instead of
# inline, because "inline" for those is an empty viewer, not a preview:
# Chrome hands text/csv straight to the download manager (an iframe pointed at
# one just goes blank) and has no renderer at all for the Office formats. The
# set doubles as the source of truth the UI mirrors when it decides between
# opening a file in a tab and downloading it.
INLINE_VIEWABLE_EXTS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}


def content_disposition(disposition_type: str, filename: str) -> str:
    """Build a Content-Disposition value for `filename`.

    Mirrors Starlette's own FileResponse encoding (RFC 5987 `filename*` when
    the name isn't plain ASCII) so the S3 signed-URL branch and the local-disk
    branch hand the browser byte-identical headers. Building this by hand with
    an f-string instead raises UnicodeEncodeError on any non-latin-1 name,
    because Starlette encodes outgoing header values as latin-1.
    """
    quoted = urllib.parse.quote(filename)
    if quoted != filename:
        return f"{disposition_type}; filename*=utf-8''{quoted}"
    return f'{disposition_type}; filename="{filename}"'


def build_source_index(documents, embeddings, on_progress: ProgressCallback | None = None):
    """Build the FAISS index, reporting each completed embedding batch so a
    large source doesn't sit at one percentage for the whole embed step."""
    if not on_progress:
        return FAISS.from_documents(documents, embeddings)
    vector_store = None
    batch_size = 32
    on_progress("preparing", 35)
    for start in range(0, len(documents), batch_size):
        batch = documents[start:start + batch_size]
        if vector_store is None:
            vector_store = FAISS.from_documents(batch, embeddings)
        else:
            vector_store.add_documents(batch)
        on_progress("preparing", 35 + int(50 * min(start + batch_size, len(documents)) / len(documents)))
    return vector_store


def _extract_pdf_with_progress(extract_text, pdf_path, file_index, file_count, on_progress, ocr_stats):
    """Read one PDF (or .pptx deck, slide by slide), reporting per-page
    progress inside this file's share of the reading band, and switching the
    stage to "ocr" on scanned pages (or slides whose pictures are OCR'd)."""
    if not on_progress:
        return extract_text(pdf_path, ocr_stats=ocr_stats)
    scanned_page = []  # filled while the page being read is OCR'd

    def band(done, total):
        return 10 + int(20 * (file_index + done / total) / file_count)

    def on_ocr_page(page, total):
        scanned_page[:] = [page]
        on_progress("ocr", band(page - 1, total), {"page": page, "total": total})

    def on_page(done, total):
        if scanned_page:
            scanned_page.clear()
            on_progress("ocr", band(done, total), {"page": done, "total": total})
        else:
            on_progress("reading", band(done, total))

    return extract_text(pdf_path, on_page=on_page, on_ocr_page=on_ocr_page, ocr_stats=ocr_stats)


def process_pdfs(pdf_paths, collection_id, on_progress: ProgressCallback | None = None, ocr_stats: dict | None = None):
    """Process uploaded documents (PDF, DOCX, CSV, XLSX, TXT, PPTX — despite the
    name, kept for backward compatibility with existing callers) with
    improved page-level text splitting."""
    documents = []

    if on_progress:
        on_progress("reading", 10)
    for file_index, pdf_path in enumerate(pdf_paths):
        ext = os.path.splitext(pdf_path)[1].lower()
        extract_text = DOCUMENT_EXTRACTORS.get(ext, extract_text_from_pdf)
        if ext in (".pdf", ".pptx"):
            pages_data = _extract_pdf_with_progress(
                extract_text, pdf_path, file_index, len(pdf_paths), on_progress, ocr_stats,
            )
        else:
            pages_data = extract_text(pdf_path)
        if on_progress:
            on_progress("reading", 10 + int(20 * (file_index + 1) / len(pdf_paths)))
        if pages_data:
            for page_entry in pages_data:
                doc = Document(
                    page_content=page_entry["text"],
                    metadata={
                        "source": os.path.basename(pdf_path),
                        "file_path": pdf_path,
                        "collection_id": collection_id,
                        "page": str(page_entry["page"])
                    }
                )
                documents.append(doc)

    if not documents:
        logger.error("No text could be extracted from any PDF")
        return 0

    # Improved text splitting
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        length_function=len,
        keep_separator=True
    )

    if on_progress:
        on_progress("preparing", 30)
    chunks = text_splitter.split_documents(documents)

    if not chunks:
        logger.error("No chunks created from documents")
        return 0

    # Create vector store
    try:
        from services.rag.processor import processor
        vector_store = build_source_index(chunks, processor.embeddings, on_progress)

        # Save vector store
        index_path = os.path.join(config.index_folder, collection_id)
        os.makedirs(index_path, exist_ok=True)
        vector_store.save_local(index_path)
        if on_progress:
            on_progress("saving", 88)

        logger.info(f"Created vector store with {len(chunks)} chunks for collection {collection_id}")
        return len(chunks)

    except Exception as e:
        logger.error(f"Failed to create vector store: {str(e)}")
        raise
