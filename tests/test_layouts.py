"""Regression tests for layout problems seen on real arXiv papers."""

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.ingestion import chunk_document, parse_pdf

BODY, BOLD = "Helvetica", "Helvetica-Bold"


def _text(c, x, y, s, font=BODY, size=10):
    c.setFont(font, size)
    c.drawString(x, y, s)


def make_arxiv_like_pdf(path):
    c = canvas.Canvas(str(path), pagesize=letter, pageCompression=0)

    # Page 1: rotated arXiv stamp in the left margin, then a normal first page
    c.saveState()
    c.translate(24, 250)
    c.rotate(90)
    c.setFont(BODY, 20)
    c.drawString(0, 0, "arXiv:2104.08663v4 [cs.IR] 21 Oct 2021")
    c.restoreState()
    _text(c, 72, 700, "Hybrid Retrieval Done Right", BOLD, 14.4)
    _text(c, 72, 672, "Jane Doe and John Roe", BODY, 12)
    _text(c, 72, 640, "Abstract", BOLD, 11)
    _text(c, 72, 624, "We study retrieval over scientific papers and report clear gains.")
    _text(c, 72, 610, "The method fuses dense and sparse signals with a reranker.")
    _text(c, 72, 575, "1 Introduction", BOLD, 12)
    _text(c, 72, 558, "Scientific literature grows quickly, which makes manual review slow.")
    _text(c, 72, 545, "Retrieval systems combine lexical and semantic evidence in long papers.")
    c.showPage()

    # Page 2: a section, then a big table of bold cells (like BEIR's dataset table)
    _text(c, 72, 700, "2 Related Work", BOLD, 12)
    _text(c, 72, 683, "Prior work studies dense retrieval, sparse retrieval and reranking.")
    rows = [["Dataset", "Domain", "Task", "Size"]] + [
        [f"Data{i}", ["Wiki", "Quora", "Scientific", "News"][i % 4], "Fact Checking", f"{i}.4M"]
        for i in range(12)
    ]
    y = 640
    for row in rows:
        for col, cell in enumerate(row):
            # staggered baselines make PyMuPDF keep every cell as its own block, as in real tables
            _text(c, 72 + col * 130, y - col * 12, cell, BOLD, 10)
        y -= 40
    _text(c, 72, 60, "The table above lists the evaluation datasets used in the study.")
    c.showPage()

    # Page 3: a small table (header cell 'Method' looks like a canonical heading)
    _text(c, 72, 700, "3 Results", BOLD, 12)
    _text(c, 72, 683, "Hybrid search beats dense search on every benchmark we tried.")
    for col, cell in enumerate(["Method", "Recall@10", "nDCG@10", "Latency"]):
        _text(c, 72 + col * 130, 640, cell, BOLD, 10)
    for col, cell in enumerate(["Dense", "0.61", "0.52", "9 ms"]):
        _text(c, 72 + col * 130, 610, cell, BODY, 10)
    _text(c, 72, 570, "4 Conclusion", BOLD, 12)
    _text(c, 72, 553, "Hybrid retrieval with reranking improves evidence recall.")
    c.showPage()
    c.save()
    return path


def test_rotated_stamp_is_not_the_title(tmp_path):
    doc = parse_pdf(make_arxiv_like_pdf(tmp_path / "p.pdf"))
    assert doc.detected_title == "Hybrid Retrieval Done Right"
    assert all("arXiv" not in page.text for page in doc.pages)


def test_table_cells_do_not_become_sections(tmp_path):
    doc = parse_pdf(make_arxiv_like_pdf(tmp_path / "p.pdf"))
    assert [s.title for s in doc.sections] == [
        "Abstract", "1 Introduction", "2 Related Work", "3 Results", "4 Conclusion",
    ]


def test_chunks_carry_the_real_title_and_sections(tmp_path):
    chunks = chunk_document(parse_pdf(make_arxiv_like_pdf(tmp_path / "p.pdf")))
    assert {c.document_title for c in chunks} == {"Hybrid Retrieval Done Right"}
    assert [c.section for c in chunks] == [
        "Abstract", "1 Introduction", "2 Related Work", "3 Results", "4 Conclusion",
    ]


# ---- the same-row rule, tested directly on hand-made blocks ------------------------------

from app.ingestion.models import TextBlock
from app.ingestion.sections import _demote_table_cells


def _block(text, x0, y0, x1, y1, kind="heading"):
    return TextBlock(text=text, kind=kind, bbox=(x0, y0, x1, y1), font_size=10, is_bold=True)


def test_heading_beside_short_cells_is_demoted():
    method = _block("Method", 72, 100, 110, 112)
    cell = _block("BM25", 150, 100, 180, 112, kind="body")
    _demote_table_cells([(1, [method, cell])])
    assert method.kind == "body"


def test_heading_beside_a_long_paragraph_is_kept():
    # two-column page: the other column's paragraph sits on the same line but is long
    heading = _block("Limitations", 72, 100, 140, 112)
    paragraph = _block("x" * 200, 320, 100, 540, 180, kind="body")
    _demote_table_cells([(1, [heading, paragraph])])
    assert heading.kind == "heading"


def test_numbered_headings_are_never_demoted():
    heading = _block("3 Results", 72, 100, 140, 112)
    neighbour = _block("Table", 150, 100, 180, 112, kind="body")
    _demote_table_cells([(1, [heading, neighbour])])
    assert heading.kind == "heading"


def test_page_full_of_unnumbered_headings_is_a_table():
    cells = [_block(f"Cell{i}", 72, 100 + i * 30, 120, 112 + i * 30) for i in range(12)]
    real = _block("2 Methods", 72, 20, 140, 32)
    _demote_table_cells([(1, cells + [real])])
    assert all(c.kind == "body" for c in cells) and real.kind == "heading"


# ---- headings that sit tightly above their paragraph (ICLR/ACL styles) --------------------


def make_tight_headings_pdf(path):
    c = canvas.Canvas(str(path), pagesize=letter, pageCompression=0)

    def paragraph(y, tag):
        c.setFont(BODY, 10)
        for i in range(4):
            c.drawString(72, y - i * 11.5, f"{tag} line {i} of body text that is long enough for a paragraph.")
        return y - 4 * 11.5

    for page, headings in enumerate([
        ["1 Introduction", "3 Key-Value Retrieval"],
        ["4 Why Do Models Struggle", "5 Results and Analysis"],
    ]):
        y = 700
        for heading in headings:
            c.setFont(BOLD, 10)  # same size as the body: only the bold weight marks it
            c.drawString(72, y, heading)
            y = paragraph(y - 12, f"p{page}") - 8
        c.showPage()
    c.save()
    return path


def test_headings_tight_above_their_paragraph_are_found(tmp_path):
    doc = parse_pdf(make_tight_headings_pdf(tmp_path / "t.pdf"))
    assert [s.title for s in doc.sections] == [
        "1 Introduction", "3 Key-Value Retrieval", "4 Why Do Models Struggle", "5 Results and Analysis",
    ]
    assert [(s.page_start, s.page_end) for s in doc.sections] == [(1, 1), (1, 1), (2, 2), (2, 2)]
    # the heading text must not be glued into the paragraph below it
    assert all(not b.text.startswith("p0 line") or "Key-Value" not in b.text
               for page in doc.pages for b in page.blocks)


def test_canonical_names_for_common_variants():
    from app.ingestion.sections import canonical_name

    assert canonical_name("5 Results and Analysis") == "results"
    assert canonical_name("2 Related Work and Background") == "related_work"
    assert canonical_name("4 EXPERIMENTAL SETUP") == "experiments"


# ---- ICLR small caps, long headings, and PDF bookmarks -------------------------------------

from collections import Counter

from app.ingestion.parser import _Line, _same_row
from app.ingestion.sections import looks_like_heading

TIMES = "Times-Roman"


def _small_caps(c, x, y, text, big=12.0, small=9.6):
    """Draw text the way ICLR headings are typeset: capitals large, the rest smaller caps."""
    for word in text.split(" "):
        c.setFont(TIMES, big)
        c.drawString(x, y, word[0])
        x += c.stringWidth(word[0], TIMES, big)
        if len(word) > 1:
            c.setFont(TIMES, small)
            c.drawString(x, y, word[1:])
            x += c.stringWidth(word[1:], TIMES, small)
        x += c.stringWidth(" ", TIMES, small)


def _body(c, y, n=5):
    c.setFont(TIMES, 10)
    for i in range(n):
        c.drawString(72, y - i * 12, f"Body line {i} of an ordinary paragraph in the regular text face.")
    return y - n * 12


def make_iclr_like_pdf(path, outline=False):
    c = canvas.Canvas(str(path), pagesize=letter, pageCompression=0)
    y = 700
    for number, title in [
        ("1", "INTRODUCTION"), ("2", "RELATED WORK"), ("3", "SELF-RAG: LEARNING TO RETRIEVE AND CRITIQUE"),
    ]:
        c.setFont(TIMES, 12)
        c.drawString(72, y, number)  # the number is drawn apart from the title, as in real ICLR PDFs
        _small_caps(c, 90, y, title)
        y = _body(c, y - 20) - 18
    # a heading no font rule can find: regular weight, body size, not capitalised
    c.setFont(TIMES, 10)
    c.drawString(72, y, "4 Ablation Studies")
    if outline:
        c.bookmarkPage("s4")
        c.addOutlineEntry("4 Ablation Studies", "s4", level=0)
    _body(c, y - 34)
    c.showPage()
    c.save()
    return path


def test_small_caps_headings_with_the_number_drawn_apart(tmp_path):
    doc = parse_pdf(make_iclr_like_pdf(tmp_path / "iclr.pdf"))
    assert [s.title for s in doc.sections] == [
        "1 INTRODUCTION", "2 RELATED WORK", "3 SELF-RAG: LEARNING TO RETRIEVE AND CRITIQUE",
    ]


def test_bookmarks_confirm_headings_that_style_cannot_find(tmp_path):
    with_outline = parse_pdf(make_iclr_like_pdf(tmp_path / "with.pdf", outline=True))
    assert "4 Ablation Studies" in [s.title for s in with_outline.sections]
    # control: the same page without bookmarks must NOT find it, so the bookmark did the work
    without = parse_pdf(make_iclr_like_pdf(tmp_path / "without.pdf", outline=False))
    assert "4 Ablation Studies" not in [s.title for s in without.sections]


def test_long_numbered_headings_are_headings_but_long_plain_lines_are_not():
    long_numbered = "4 Why Are Language Models Not Robust to Changes in the Position of Relevant Information?"
    assert looks_like_heading(long_numbered, 2, 12.0, True, 11.0)
    assert not looks_like_heading(long_numbered[2:] + " and Other Things Too", 2, 12.0, True, 11.0)


def _line(y0, y1, size=10.0):
    return _Line(text="x", size=size, bold=False, bbox=(72.0, y0, 80.0, y1),
                 sizes=Counter(), bold_chars=0, total_chars=1)


def test_same_row_detects_a_number_beside_its_title():
    assert _same_row(_line(100, 114, 12.0), _line(102, 113, 9.6))
    assert not _same_row(_line(100, 112), _line(125, 137))


def make_wrapped_heading_pdf(path):
    """Section number on its own line, title wrapped over two lines (long TACL/ACL headings)."""
    c = canvas.Canvas(str(path), pagesize=letter, pageCompression=0)
    y = 700
    for number, line1, line2 in [
        ("3", "How Well Can Language Models Retrieve From", "Input Contexts?"),
        ("4", "Why Are Language Models Not Robust to Changes", "in the Position of Relevant Information?"),
    ]:
        c.setFont("Times-Bold", 12)
        c.drawString(72, y, number)
        c.drawString(90, y, line1)
        c.drawString(90, y - 14, line2)
        y = _body(c, y - 36) - 20
    c.showPage()
    c.save()
    return path


def test_headings_that_wrap_with_a_separate_number_are_found(tmp_path):
    doc = parse_pdf(make_wrapped_heading_pdf(tmp_path / "w.pdf"))
    assert [s.title for s in doc.sections] == [
        "3 How Well Can Language Models Retrieve From Input Contexts?",
        "4 Why Are Language Models Not Robust to Changes in the Position of Relevant Information?",
    ]