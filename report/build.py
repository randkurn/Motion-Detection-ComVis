"""laporan.md -> laporan.pdf, dan slide.html -> presentasi.pdf.

Butuh paket `markdown` dan browser Chromium (Edge/Chrome) untuk cetak PDF.
    python report/build.py
"""
import os
import shutil
import subprocess
import sys

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    shutil.which("chromium") or "", shutil.which("google-chrome") or "",
]


def browser():
    for b in BROWSERS:
        if b and os.path.exists(b):
            return b
    sys.exit("Edge/Chrome tidak ditemukan; buka file .html lalu cetak ke PDF manual.")


def to_pdf(html_path, pdf_path):
    url = "file:///" + html_path.replace("\\", "/")
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={pdf_path}", url],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("->", pdf_path)


def build_report():
    with open(os.path.join(HERE, "laporan.md"), encoding="utf-8") as fh:
        body = markdown.markdown(fh.read(), extensions=["tables", "fenced_code", "attr_list", "md_in_html", "sane_lists"])
    html = f"""<!doctype html><html lang="id"><head><meta charset="utf-8">
<title>Laporan P02</title><link rel="stylesheet" href="style.css"></head>
<body>{body}</body></html>"""
    out = os.path.join(HERE, "laporan.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    to_pdf(out, os.path.join(HERE, "laporan.pdf"))
    os.remove(out)


def build_slides():
    src = os.path.join(ROOT, "presentation", "slide.html")
    to_pdf(src, os.path.join(ROOT, "presentation", "presentasi.pdf"))


if __name__ == "__main__":
    what = sys.argv[1:] or ["laporan", "slide"]
    if "laporan" in what:
        build_report()
    if "slide" in what:
        build_slides()
