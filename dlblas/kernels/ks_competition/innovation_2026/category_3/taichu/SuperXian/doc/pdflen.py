# -*- coding: utf-8 -*-
from pypdf import PdfReader
import os
os.chdir("/root/teco-ops-SuperXian/doc")
r = PdfReader("SDAA C编程指南_v3.2.0.pdf")
print("pages:", len(r.pages))
print("size bytes:", os.path.getsize("SDAA C编程指南_v3.2.0.pdf"))
