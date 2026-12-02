# -*- coding: utf-8 -*-
"""分段提取 671 页编程指南，断点续跑：已提取的页跳过。"""
from pypdf import PdfReader
import os

os.chdir("/root/teco-ops-SuperXian/doc")
f = "SDAA C编程指南_v3.2.0.pdf"
out = f.replace(".pdf", ".txt")
r = PdfReader(f)
n = len(r.pages)

# 读取已有内容，确定已处理的页数
done_pages = 0
if os.path.exists(out):
    with open(out, encoding="utf-8") as fh:
        text = fh.read()
    # 数 PAGE 标记
    import re
    marks = re.findall(r"^--- PAGE (\d+) ---$", text, re.M)
    if marks:
        done_pages = max(int(m) for m in marks)
    mode = "a"
else:
    text = ""
    mode = "w"

fh = open(out, mode, encoding="utf-8")
try:
    for i in range(done_pages, n):
        t = r.pages[i].extract_text() or ""
        fh.write("\n--- PAGE %d ---\n%s" % (i + 1, t))
        if (i + 1) % 25 == 0:
            fh.flush()
            print("page %d/%d done" % (i + 1, n), flush=True)
finally:
    fh.close()
print("ALL DONE: %d pages, %d bytes" % (n, os.path.getsize(out)))
