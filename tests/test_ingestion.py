from datetime import timezone

import pytest

from app.ingestion import (
    EncryptedPDFError, InvalidPDFError, parse_pdf,
)
from app.ingestion.cleaning import join_lines, normalize_text
from app.ingestion.parser import parse_pdf_date
from app.ingestion.sections import canonical_name, heading_level
from tests.make_sample_pdf import make_sample_pdf


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return make_sample_pdf(tmp_path_factory.mktemp("pdf") / "paper.pdf")


@pytest.fixture(scope="module")
def doc(sample):
    return parse_pdf(sample)


def test_basic_shape(doc):
    assert doc.total_pages == 4
    assert len(doc.document_id) == 64
    assert [p.page_number for p in doc.pages] == [1, 2, 3, 4]
    assert doc.statistics.extraction_coverage == 1.0
    assert doc.statistics.pages_needing_ocr == 0


def test_same_file_same_id(sample):
    assert parse_pdf(sample).document_id == parse_pdf(sample).document_id


def test_headers_and_footers_removed(doc):
    for page in doc.pages:
        assert "Preprint - Research Intelligence Demo" not in page.text
        assert f"Page {page.page_number}" not in page.text
    assert doc.statistics.margin_blocks_removed == 8


def test_dehyphenation(doc):
    assert "retrieval systems combine" in doc.pages[0].text
    assert "retrie-" not in doc.pages[0].text


def test_title_and_sections(doc):
    assert doc.detected_title == "Hybrid Retrieval for Scientific Papers"
    names = [s.canonical for s in doc.sections]
    assert names == ["abstract", "introduction", "methods", None,
                     "results", "limitations", "conclusion", "references"]
    sub = next(s for s in doc.sections if s.title.startswith("2.1"))
    assert sub.level == 2 and sub.page_start == 2
    # front matter (authors) must not become a section
    assert not any("Jane Doe" in s.title for s in doc.sections)


def test_two_column_reading_order(sample):
    text = parse_pdf(sample).pages[2].text
    assert text.index("LEFT-PARA-1") < text.index("LEFT-PARA-2") < text.index("RIGHT-PARA-1")
    # sorting blocks interleaves columns, which is why it is off by default
    sorted_text = parse_pdf(sample, sort_blocks=True).pages[2].text
    assert sorted_text.index("RIGHT-PARA-1") < sorted_text.index("LEFT-PARA-2")


def test_validation_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_pdf(tmp_path / "missing.pdf")
    txt = tmp_path / "a.txt"; txt.write_text("hi")
    with pytest.raises(InvalidPDFError):
        parse_pdf(txt)
    fake = tmp_path / "fake.pdf"; fake.write_text("not a pdf")
    with pytest.raises(InvalidPDFError):
        parse_pdf(fake)
    empty = tmp_path / "empty.pdf"; empty.write_bytes(b"")
    with pytest.raises(InvalidPDFError):
        parse_pdf(empty)


def test_encrypted_pdf(tmp_path):
    import pymupdf
    src = make_sample_pdf(tmp_path / "plain.pdf")
    locked = tmp_path / "locked.pdf"
    pymupdf.open(src).save(
        str(locked), encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret", owner_pw="owner",
    )
    with pytest.raises(EncryptedPDFError):
        parse_pdf(locked)
    assert parse_pdf(locked, password="secret").total_pages == 4


def test_scanned_page_flagged(tmp_path):
    import pymupdf
    pdf = pymupdf.open()
    page = pdf.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    pix.clear_with(200)
    page.insert_image(page.rect, pixmap=pix)
    out = tmp_path / "scan.pdf"; pdf.save(str(out))
    d = parse_pdf(out)
    assert d.pages[0].needs_ocr and d.pages[0].is_empty
    assert d.statistics.pages_needing_ocr == 1
    assert any("scan" in w or "OCR" in w for w in d.warnings)


def test_pdf_date_parsing():
    dt = parse_pdf_date("D:20240115103000+05'30'")
    assert (dt.year, dt.month, dt.day, dt.hour) == (2024, 1, 15, 10)
    assert dt.utcoffset().total_seconds() == 5.5 * 3600
    assert parse_pdf_date("D:20240115Z").tzinfo == timezone.utc
    assert parse_pdf_date("garbage") is None and parse_pdf_date(None) is None


def test_text_helpers():
    assert join_lines(["retrie-", "val systems"]) == "retrieval systems"
    assert join_lines(["well-", "Known"]) == "well- Known"
    assert normalize_text("\ufb01nd e\ufb03cient x\u00b2") == "find efficient x\u00b2"
    assert canonical_name("3.1 Experimental Setup") == "experiments"
    assert canonical_name("A Study of Things") is None
    assert heading_level("3.1.2 Foo") == 3 and heading_level("IV. Foo") == 1