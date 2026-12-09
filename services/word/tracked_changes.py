"""
MS-1113 (spike): writing AI-suggested text into an existing .docx as real
tracked changes, so the document owner reviews them in Word under Review →
Track Changes, accepts or rejects each one, and signs the file as usual.

python-docx has no tracked-changes API, so this edits the WordprocessingML
directly (lxml), and only in word/document.xml:

- a new section (a heading and its paragraphs) goes in after a paragraph,
  each run wrapped in <w:ins> and each paragraph mark marked inserted, so
  rejecting it removes the paragraphs too. The heading copies the look of
  an existing heading (style, numbering): when headings are numbered by
  Word, the new one takes the next number and the ones after it move on;
- a sentence is added at the end of a paragraph inside <w:ins>;
- a sentence is replaced: its runs are split at the sentence's edges and
  moved into <w:del> (their text becomes <w:delText>), with the new text in
  <w:ins> right after.

Every other part of the package (styles, numbering, headers and footers,
images, settings) is copied byte for byte, and in document.xml nothing
outside the changed paragraphs is touched, so formatting, numbering, the
header and the approval block stay as they were. Rejecting every change in
Word gives back the original text.

A change whose paragraph can't be found exactly once is refused
(ChangeNotApplied) rather than guessed: the caller shows it to the user.
"""
import copy
import io
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
DOCUMENT_PART = "word/document.xml"
STYLES_PART = "word/styles.xml"

# Run children that hold nothing but text: such a run can be cut in two.
_PLAIN_RUN_CHILDREN = {W + "rPr", W + "t", W + "lastRenderedPageBreak"}
# What a paragraph's text is made of, for finding it and the sentence in it.
_TEXT_OF = {W + "t": None, W + "tab": "\t", W + "br": "\n", W + "cr": "\n", W + "noBreakHyphen": "-"}
# Stand-in for a child of a paragraph that is not a plain run (a hyperlink,
# a field, an earlier revision): a sentence can't be matched across it.
_BARRIER = "\u0000"
# "5. " / "5.1 " at the start of a heading, dropped when Word numbers headings.
_MANUAL_NUMBER = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+")


# ---------------------------------------------------------------------------
# What can be changed
# ---------------------------------------------------------------------------

@dataclass
class InsertSection:
    """A heading and its paragraphs, inserted after the paragraph containing
    `after`. The heading looks like the existing heading containing
    `heading_like`, the paragraphs like the one containing `body_like`
    (default: the paragraph they follow)."""
    after: str
    heading: str
    paragraphs: Sequence[str]
    heading_like: str
    body_like: Optional[str] = None


@dataclass
class InsertSentence:
    """`text` added at the end of the paragraph containing `paragraph`."""
    paragraph: str
    text: str


@dataclass
class ReplaceSentence:
    """`old` (exact text, inside the paragraph containing `paragraph`)
    replaced by `new`; an empty `new` only deletes."""
    paragraph: str
    old: str
    new: str


Change = Union[InsertSection, InsertSentence, ReplaceSentence]


class ChangeNotApplied(ValueError):
    """A change that could not be placed: the paragraph or sentence it names
    is missing, or found more than once."""

    def __init__(self, change: Change, reason: str):
        super().__init__(f"{type(change).__name__}: {reason}")
        self.change = change
        self.reason = reason


@dataclass
class TrackedDocument:
    docx: bytes
    revisions: int  # <w:ins>/<w:del> elements written, paragraph marks included
    applied: List[str] = field(default_factory=list)  # one line per change, for a log or a test


# ---------------------------------------------------------------------------
# Writing the changes
# ---------------------------------------------------------------------------

def apply_tracked_changes(docx: bytes, changes: Iterable[Change], author: str,
                          when: Optional[datetime] = None) -> TrackedDocument:
    """The .docx with every change written as a tracked change by `author`.
    All changes are applied or none (ChangeNotApplied names the first that
    failed)."""
    if not author or not author.strip():
        raise ValueError("A tracked change needs an author")
    with zipfile.ZipFile(io.BytesIO(docx)) as source:
        root = _read_xml(source, DOCUMENT_PART)
        styles = _read_xml(source, STYLES_PART) if STYLES_PART in source.namelist() else None
        revision = _Revision(author.strip(), when or datetime.now(timezone.utc), _highest_id(root))
        body = root.find(W + "body")
        applied = []
        for change in changes:
            if isinstance(change, InsertSection):
                applied.append(_insert_section(body, styles, change, revision))
            elif isinstance(change, InsertSentence):
                applied.append(_insert_sentence(body, change, revision))
            elif isinstance(change, ReplaceSentence):
                applied.append(_replace_sentence(body, change, revision))
            else:
                raise TypeError(f"Unknown change: {change!r}")
        document_xml = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
        return TrackedDocument(_repack(source, {DOCUMENT_PART: document_xml}), revision.count, applied)


class _Revision:
    """Author, date and the next free id of each <w:ins>/<w:del> written."""

    def __init__(self, author: str, when: datetime, highest_id: int):
        self.author = author
        self.date = when.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.next_id = highest_id + 1
        self.count = 0

    def element(self, kind: str) -> etree._Element:
        el = etree.Element(W + kind)
        el.set(W + "id", str(self.next_id))
        el.set(W + "author", self.author)
        el.set(W + "date", self.date)
        self.next_id += 1
        self.count += 1
        return el


def _read_xml(source: zipfile.ZipFile, part: str) -> etree._Element:
    """A part of the package, parsed without loading a DTD or expanding any
    entity: the file comes from a user, and what is parsed here goes back to
    them, so nothing on the server may be read into it. Word never writes a
    DTD into a .docx, so a part that has one is refused."""
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True, huge_tree=False)
    root = etree.fromstring(source.read(part), parser)
    if root.getroottree().docinfo.doctype:
        raise ValueError(f"{part} declares a DTD, which a Word document never does")
    return root


def _highest_id(root: etree._Element) -> int:
    """Revision ids must not repeat: start above every w:id already used."""
    ids = [int(v) for v in root.xpath("//@w:id", namespaces={"w": W_NS}) if str(v).lstrip("-").isdigit()]
    return max(ids, default=0)


def _repack(source: zipfile.ZipFile, replaced: dict) -> bytes:
    """The same package, entry order and compression kept, with `replaced`
    parts swapped in; every other part byte for byte."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as target:
        for info in source.infolist():
            data = replaced.get(info.filename)
            target.writestr(info, data if data is not None else source.read(info.filename))
    return out.getvalue()


# ---------------------------------------------------------------------------
# A new section
# ---------------------------------------------------------------------------

def _insert_section(body, styles, change: InsertSection, revision: _Revision) -> str:
    anchor = _find_paragraph(body, change.after, change)
    if next(anchor.iterancestors(W + "tc"), None) is not None:
        # After a paragraph in a cell, the section would land inside the table (the approval block).
        raise ChangeNotApplied(change, "a new section can't go inside a table")
    heading_like = _find_paragraph(body, change.heading_like, change)
    body_like = _find_paragraph(body, change.body_like, change) if change.body_like else anchor

    heading_text = change.heading.strip()
    if _numbered_by_word(heading_like, styles):
        heading_text = _MANUAL_NUMBER.sub("", heading_text)  # Word writes the number
    new = [_inserted_paragraph(heading_like, heading_text, revision)]
    new += [_inserted_paragraph(body_like, text.strip(), revision) for text in change.paragraphs if text.strip()]
    for paragraph in reversed(new):
        anchor.addnext(paragraph)
    return f"section {heading_text!r} ({len(new) - 1} paragraphs) after {change.after!r}"


def _inserted_paragraph(like: etree._Element, text: str, revision: _Revision) -> etree._Element:
    """A paragraph that looks like `like`, its text and its paragraph mark
    both tracked as inserted."""
    paragraph = etree.Element(W + "p")
    properties = _paragraph_properties(like)
    if properties is not None:
        paragraph.append(properties)
    else:
        properties = etree.SubElement(paragraph, W + "pPr")
    mark = properties.find(W + "rPr")
    if mark is None:
        mark = etree.SubElement(properties, W + "rPr")
    mark.insert(0, revision.element("ins"))  # the paragraph mark: rejecting removes the paragraph
    inserted = revision.element("ins")
    inserted.append(_run(_run_properties(_text_runs(like)[:1]), text))
    paragraph.append(inserted)
    return paragraph


def _paragraph_properties(like: etree._Element) -> Optional[etree._Element]:
    """A copy of `like`'s paragraph properties, without what belongs to that
    paragraph alone: a section break, an earlier revision mark."""
    properties = like.find(W + "pPr")
    if properties is None:
        return None
    properties = copy.deepcopy(properties)
    for tag in ("sectPr", "pPrChange"):
        for el in properties.findall(W + tag):
            properties.remove(el)
    mark = properties.find(W + "rPr")
    if mark is not None:
        for tag in ("ins", "del", "moveFrom", "moveTo", "rPrChange"):
            for el in mark.findall(W + tag):
                mark.remove(el)
    return properties


def _numbered_by_word(paragraph: etree._Element, styles: Optional[etree._Element]) -> bool:
    """True when the paragraph's number comes from Word's list numbering
    (on the paragraph or its style, following basedOn), not from its text.
    The nearest numId decides: numId 0 means numbering is switched off."""
    numbered = _numbering(paragraph.find(W + "pPr"))
    if numbered is not None:
        return numbered
    style = paragraph.find(f"{W}pPr/{W}pStyle")
    style_id = style.get(W + "val") if style is not None else None
    definitions = {s.get(W + "styleId"): s for s in styles.iter(W + "style")} if styles is not None else {}
    seen = set()
    while style_id in definitions and style_id not in seen:
        seen.add(style_id)
        definition = definitions[style_id]
        numbered = _numbering(definition.find(W + "pPr"))
        if numbered is not None:
            return numbered
        based_on = definition.find(W + "basedOn")
        style_id = based_on.get(W + "val") if based_on is not None else None
    return False


def _numbering(properties: Optional[etree._Element]) -> Optional[bool]:
    """True/False when these paragraph properties name a list (numId 0: none),
    None when they leave it to the style."""
    num_id = properties.find(f"{W}numPr/{W}numId") if properties is not None else None
    if num_id is None:
        return None
    return num_id.get(W + "val") != "0"


# ---------------------------------------------------------------------------
# A sentence added, or replaced
# ---------------------------------------------------------------------------

def _insert_sentence(body, change: InsertSentence, revision: _Revision) -> str:
    paragraph = _find_paragraph(body, change.paragraph, change)
    text = change.text.strip()
    if not text:
        raise ChangeNotApplied(change, "no text to add")
    if _paragraph_text(paragraph) and not _paragraph_text(paragraph)[-1].isspace():
        text = " " + text
    inserted = revision.element("ins")
    inserted.append(_run(_run_properties(_text_runs(paragraph)[-1:]), text))
    paragraph.append(inserted)
    return f"sentence added to {change.paragraph!r}"


def _replace_sentence(body, change: ReplaceSentence, revision: _Revision) -> str:
    paragraph = _find_paragraph(body, change.paragraph, change)
    if not change.old:
        raise ChangeNotApplied(change, "no sentence to replace")
    runs = _runs_covering(paragraph, change)
    deleted = revision.element("del")
    runs[0].addprevious(deleted)
    for run in runs:
        deleted.append(run)
        for t in run.iter(W + "t"):
            t.tag = W + "delText"
            t.set(XML_SPACE, "preserve")
        for instruction in run.iter(W + "instrText"):
            instruction.tag = W + "delInstrText"
    if change.new.strip():
        inserted = revision.element("ins")
        inserted.append(_run(_run_properties(runs[:1]), change.new))
        deleted.addnext(inserted)
    return f"sentence replaced in {change.paragraph!r}"


def _runs_covering(paragraph: etree._Element, change: ReplaceSentence) -> List[etree._Element]:
    """The paragraph's own runs that hold exactly `change.old`, split at its
    edges where a run holds more."""
    start, end = _locate(paragraph, change)
    for offset in (start, end):
        _split_at(paragraph, offset, change)
    return [run for run, (a, b) in _segments(paragraph) if run is not None and start <= a and b <= end and b > a]


def _locate(paragraph: etree._Element, change: ReplaceSentence) -> Tuple[int, int]:
    text = "".join(piece for _, piece in _pieces(paragraph))
    found = [m.start() for m in re.finditer(re.escape(change.old), text)]
    if not found:
        reason = "the sentence is not in the paragraph"
        if change.old in _paragraph_text(paragraph):
            reason = "the sentence spans a link, a field or an earlier revision"
        raise ChangeNotApplied(change, reason)
    if len(found) > 1:
        raise ChangeNotApplied(change, f"the sentence is in the paragraph {len(found)} times")
    return found[0], found[0] + len(change.old)


def _split_at(paragraph: etree._Element, offset: int, change: ReplaceSentence) -> None:
    for run, (a, b) in _segments(paragraph):
        if a < offset < b:
            if run is None or not _plain(run):
                raise ChangeNotApplied(change, "the sentence starts or ends inside a field or a tab")
            text = _run_text(run)
            right = copy.deepcopy(run)
            _set_run_text(run, text[: offset - a])
            _set_run_text(right, text[offset - a:])
            for hint in right.findall(W + "lastRenderedPageBreak"):
                right.remove(hint)
            run.addnext(right)
            return


def _pieces(paragraph: etree._Element):
    """(run or None, text) for each child of the paragraph: a run's text, or
    a barrier for anything else that holds text."""
    for child in paragraph:
        if child.tag == W + "r":
            yield child, _run_text(child)
        elif child.tag != W + "pPr" and _text_inside(child):
            yield None, _BARRIER


def _segments(paragraph: etree._Element):
    position = 0
    for run, text in _pieces(paragraph):
        yield run, (position, position + len(text))
        position += len(text)


# ---------------------------------------------------------------------------
# Paragraphs, runs, text
# ---------------------------------------------------------------------------

def _find_paragraph(body: etree._Element, needle: str, change: Change) -> etree._Element:
    """The one paragraph whose text contains `needle` (spaces and case
    ignored). When several do, the one whose whole text is the needle (a
    heading, not its line in a table of contents)."""
    wanted = _normal(needle)
    if not wanted:
        raise ChangeNotApplied(change, "no paragraph named")
    found = [p for p in body.iter(W + "p") if wanted in _normal(_paragraph_text(p))]
    if len(found) > 1:
        exact = [p for p in found if _normal(_paragraph_text(p)) == wanted]
        found = exact or found
    if not found:
        raise ChangeNotApplied(change, f"no paragraph contains {needle!r}")
    if len(found) > 1:
        raise ChangeNotApplied(change, f"{len(found)} paragraphs contain {needle!r}")
    return found[0]


def _paragraph_text(paragraph: etree._Element) -> str:
    """What the paragraph reads now: deleted text left out."""
    return "".join(_text_of(el) for el in paragraph.iter() if el.tag in _TEXT_OF)


def _text_inside(el: etree._Element) -> str:
    return "".join(_text_of(e) for e in el.iter() if e.tag in _TEXT_OF)


def _text_of(el: etree._Element) -> str:
    fixed = _TEXT_OF.get(el.tag)
    return fixed if fixed is not None else (el.text or "")


def _normal(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _run_text(run: etree._Element) -> str:
    return _text_inside(run)


def _plain(run: etree._Element) -> bool:
    return all(child.tag in _PLAIN_RUN_CHILDREN for child in run)


def _text_runs(paragraph: etree._Element) -> List[etree._Element]:
    return [r for r in paragraph.iter(W + "r") if r.find(W + "t") is not None]


def _run_properties(runs: Sequence[etree._Element]) -> Optional[etree._Element]:
    """A copy of the first run's formatting (font, size, bold...), without
    an earlier formatting revision."""
    properties = runs[0].find(W + "rPr") if runs else None
    if properties is None:
        return None
    properties = copy.deepcopy(properties)
    for el in properties.findall(W + "rPrChange"):
        properties.remove(el)
    return properties


def _run(properties: Optional[etree._Element], text: str) -> etree._Element:
    run = etree.Element(W + "r")
    if properties is not None:
        run.append(properties)
    _set_run_text(run, text)
    return run


def _set_run_text(run: etree._Element, text: str) -> None:
    for t in run.findall(W + "t"):
        run.remove(t)
    t = etree.SubElement(run, W + "t")
    t.text = text
    t.set(XML_SPACE, "preserve")
