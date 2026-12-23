"""Join part1-4.html with the results table and print report/report.pdf with headless Chrome. Usage: python report/build.py"""
import shutil
import subprocess
import sys
from pathlib import Path

from mktable import table, table_long

here = Path(__file__).resolve().parent
html = "".join((here / f"part{i}.html").read_text() for i in range(1, 5)).replace("<!--TABLE2-->", table())
if "<!--TABLE4-->" in html:
    html = html.replace("<!--TABLE4-->", table_long())
(here / "report.html").write_text(html)
chrome = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                           shutil.which("google-chrome"), shutil.which("chromium")) if c and Path(c).exists()), None)
if chrome is None:
    sys.exit("Chrome or Chromium is needed to build the PDF")
subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={here / 'report.pdf'}",
                (here / "report.html").as_uri()], check=True, stderr=subprocess.DEVNULL)
print(here / "report.pdf")
