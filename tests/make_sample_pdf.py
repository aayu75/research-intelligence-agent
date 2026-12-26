"""Generate a small synthetic research paper for testing the parser."""
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

BODY = "Helvetica"
BOLD = "Helvetica-Bold"


def _chrome(c, n):
    c.setFont(BODY, 8)
    c.drawString(72, 770, "Preprint - Research Intelligence Demo")
    c.drawString(290, 25, f"Page {n}")


def _lines(c, x, y, lines, size=10, lead=13):
    c.setFont(BODY, size)
    for line in lines:
        c.drawString(x, y, line)
        y -= lead
    return y


def make_sample_pdf(path: Path, *, encrypt: bool = False) -> Path:
    c = canvas.Canvas(str(path), pagesize=letter, pageCompression=0)
    c.setTitle("Demo Paper")
    if encrypt:
        from reportlab.lib.pdfencrypt import StandardEncryption
        c._doc.encrypt = StandardEncryption("", ownerPassword="owner")

    # Page 1
    _chrome(c, 1)
    c.setFont(BOLD, 20)
    c.drawString(72, 700, "Hybrid Retrieval for Scientific Papers")
    _lines(c, 72, 670, ["Jane Doe, John Roe"], size=12)
    c.setFont(BOLD, 11)
    c.drawString(72, 630, "Abstract")
    y = _lines(c, 72, 612, [
        "We study hybrid dense and sparse retrieval for scientific question answering",
        "and report consistent gains over dense-only baselines on five benchmarks.",
    ])
    c.setFont(BOLD, 13)
    c.drawString(72, y - 20, "1 Introduction")
    _lines(c, 72, y - 40, [
        "Scientific literature grows quickly, which makes manual review slow. Modern retrie-",
        "val systems combine lexical and semantic signals to find evidence in long papers.",
    ])
    c.showPage()

    # Page 2
    _chrome(c, 2)
    c.setFont(BOLD, 13)
    c.drawString(72, 700, "2 Methods")
    y = _lines(c, 72, 680, [
        "Our pipeline indexes every page and fuses dense and BM25 rankings with reciprocal",
        "rank fusion before reranking the top candidates with a cross-encoder.",
    ])
    c.setFont(BOLD, 11)
    c.drawString(72, y - 16, "2.1 Dense Retrieval")
    _lines(c, 72, y - 34, [
        "Passages are embedded with a sentence encoder and stored in a vector database.",
    ])
    c.showPage()

    # Page 3: two columns, two paragraphs per column
    _chrome(c, 3)
    c.setFont(BOLD, 13)
    c.drawString(72, 700, "3 Results")
    _lines(c, 72, 675, ["LEFT-PARA-1 line one of the first left paragraph.",
                        "LEFT-PARA-1 line two of the first left paragraph."])
    _lines(c, 72, 625, ["LEFT-PARA-2 line one of the second left paragraph.",
                        "LEFT-PARA-2 line two of the second left paragraph."])
    _lines(c, 320, 675, ["RIGHT-PARA-1 line one of the first right paragraph.",
                         "RIGHT-PARA-1 line two of the first right paragraph."])
    _lines(c, 320, 625, ["RIGHT-PARA-2 line one of the second right paragraph.",
                         "RIGHT-PARA-2 line two of the second right paragraph."])
    _lines(c, 72, 560, ["Table 1: Recall at 10 for each retriever."], size=9)
    c.showPage()

    # Page 4
    _chrome(c, 4)
    c.setFont(BOLD, 13)
    c.drawString(72, 700, "4 Limitations")
    y = _lines(c, 72, 680, ["We only evaluate English papers and a small set of domains."])
    c.setFont(BOLD, 13)
    c.drawString(72, y - 20, "5 Conclusion")
    y = _lines(c, 72, y - 40, ["Hybrid retrieval with reranking improves evidence recall."])
    c.setFont(BOLD, 13)
    c.drawString(72, y - 20, "References")
    _lines(c, 72, y - 40, ["[1] Doe, J. Dense retrieval at scale. 2024."])
    c.showPage()

    c.save()
    return path


if __name__ == "__main__":
    print(make_sample_pdf(Path("sample_paper.pdf")))