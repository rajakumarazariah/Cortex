#!/usr/bin/env python3
"""Usage: python apply_theme.py your_file.html [output.html]

Replaces the contents of the first <style>...</style> block in your HTML with
claude-theme.css (kept in the same folder as this script). Everything else
(markup and JavaScript) is left byte-for-byte unchanged.
"""
import re
import sys
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit(__doc__)

src = Path(sys.argv[1])
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + ".claude.html")
css = (Path(__file__).parent / "claude-theme.css").read_text(encoding="utf-8")

html = src.read_text(encoding="utf-8")
pattern = re.compile(r"(<style[^>]*>).*?(</style>)", re.DOTALL | re.IGNORECASE)
if not pattern.search(html):
    sys.exit("No <style> block found in " + str(src))

new_html = pattern.sub(lambda m: m.group(1) + "\n" + css + "\n" + m.group(2), html, count=1)
dst.write_text(new_html, encoding="utf-8")
print("Wrote", dst)