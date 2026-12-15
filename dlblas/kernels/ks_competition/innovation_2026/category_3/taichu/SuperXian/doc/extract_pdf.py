# -*- coding: utf-8 -*-
from pypdf import PdfReader
import os

os.chdir("/root/teco-ops-SuperXian/doc")
files = [
    "SDAA C零基础入门_v1.1.0.pdf",
    "性能优化手册-算子篇_v1.1.0.pdf",
    "性能优化手册-SDAA C篇_v2.0.2.pdf",
]
for f in files:
    try:
        r = PdfReader(f)
        n = len(r.pages)
        print("=== %s: %d pages ===" % (f, n))
        out = f.replace(".pdf", ".txt")
        with open(out, "w", encoding="utf-8") as fh:
            for i, pg in enumerate(r.pages):
                t = pg.extract_text() or ""
                fh.write("\n--- PAGE %d ---\n%s" % (i + 1, t))
        print("  -> %s (%d bytes)" % (out, os.path.getsize(out)))
    except Exception as e:
        print("  ERROR %s: %s" % (f, e))
