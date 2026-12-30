"""Debug: why is a heading detected or not?

Usage:  python debug_blocks.py FILE.pdf FIRST_PAGE [LAST_PAGE]
Example: python debug_blocks.py data\raw\lost_in_middle_2023.pdf 6 7
"""
import re
import sys
from collections import Counter

import pymupdf

from app.ingestion.parser import _extract_page
from app.ingestion.sections import canonical_name, is_numbered, looks_like_heading

path = sys.argv[1]
first = int(sys.argv[2])
last = int(sys.argv[3]) if len(sys.argv) > 3 else first

pdf = pymupdf.open(path)
size_counter = Counter()
pages = [_extract_page(pdf[i], False, 0.08, size_counter)[0] for i in range(len(pdf))]
body = size_counter.most_common(1)[0][0]
print(f"body size: {body} | bookmarks in PDF: {len(pdf.get_toc())}")

for number in range(first, last + 1):
    for b in pages[number - 1]:
        if len(b.text) <= 150 and (is_numbered(b.text) or b.is_bold or b.text.isupper()):
            verdict = looks_like_heading(b.text, b.n_lines, b.font_size, b.is_bold, body)
            print(
                f"p{number} heading={int(verdict)} lines={b.n_lines} size={b.font_size} bold={int(b.is_bold)} "
                f"numbered={int(is_numbered(b.text))} canon={canonical_name(b.text)} | {b.text[:70]!r}"
            )