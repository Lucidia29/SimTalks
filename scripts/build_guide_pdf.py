"""Reproducible builder: docs/GUIDE.md -> docs/GUIDE_zh.pdf (Chinese).

markdown -> styled HTML (CJK fonts) -> Edge headless --print-to-pdf.
No heavy deps: only the pure-python `markdown` lib + the system Edge browser
(renders CJK via Microsoft YaHei).  Run from the repo root:

    .venv\\Scripts\\python.exe scripts\\build_guide_pdf.py
"""
import os
import subprocess
import tempfile

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "docs", "GUIDE.md")
HTML = os.path.join(ROOT, "docs", "_guide.html")
PDF = os.path.join(ROOT, "docs", "GUIDE_zh.pdf")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 18mm 15mm; }
body { font-family:"Microsoft YaHei","Segoe UI",sans-serif; font-size:13px;
       line-height:1.7; color:#1a1a1a; }
h1 { font-size:22px; }
h2 { font-size:17px; border-bottom:1px solid #ccc; padding-bottom:4px; margin-top:24px; }
h3 { font-size:14px; }
a { color:#1565C0; text-decoration:none; }
blockquote { border-left:3px solid #ccc; margin:0 0 12px; padding:2px 12px; color:#555; }
table { border-collapse:collapse; width:100%; font-size:11.5px; margin:10px 0; }
th, td { border:1px solid #bbb; padding:5px 8px; text-align:left;
         vertical-align:top; word-break:break-word; }
th { background:#f0f0f0; }
table, tr, td, th { page-break-inside:avoid; }
pre { font-family:"Cascadia Code","Consolas",monospace; font-size:11px;
      line-height:1.45; background:#f6f6f6; border:1px solid #ddd; border-radius:4px;
      padding:10px; white-space:pre-wrap; word-break:break-word; overflow-wrap:anywhere; }
code { font-family:"Cascadia Code","Consolas",monospace; background:#f0f0f0;
       padding:1px 4px; border-radius:3px; font-size:11.5px; }
pre code { background:none; padding:0; }
"""


def main():
    text = open(SRC, encoding="utf-8").read()
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"])
    html = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    with open(HTML, "w", encoding="utf-8") as fh:
        fh.write(html)
    tmp = os.path.join(tempfile.gettempdir(), "edge_pdf_build")
    url = "file:///" + HTML.replace("\\", "/")
    # subprocess.run blocks until Edge exits (avoids the PowerShell `&`
    # non-blocking gotcha); benign task-manager stderr noise is discarded.
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={tmp}", f"--print-to-pdf={PDF}", url],
                   timeout=180, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    size_kb = os.path.getsize(PDF) / 1024
    print(f"wrote {PDF}  ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
