#!/usr/bin/env python3
"""Check docs/ for broken internal links, missing files, and unrendered math.

Usage: python3 scripts/check_site.py [--external]
With --external, also request every outside link and print its status.
"""
import posixpath
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links, self.ids, self.text, self.formulas, self.hidden = [], set(), [], 0, 0
        self.feed(path.read_text())

    def handle_starttag(self, tag, attributes):
        a = dict(attributes)
        self.links += [a[k] for k in ("href", "src") if a.get(k)]
        if a.get("id"):
            self.ids.add(a["id"])
        self.formulas += a.get("class") == "katex"
        self.hidden += tag == "annotation"

    def handle_endtag(self, tag):
        self.hidden -= tag == "annotation"

    def handle_data(self, data):
        if not self.hidden:
            self.text.append(data)


def status(url):
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except OSError as error:
        return str(error)


pages = {p.relative_to(DOCS).as_posix(): Page(p) for p in sorted(DOCS.rglob("*.html"))}
problems, outside, inside = [], set(), 0
for name, page in pages.items():
    text = "".join(page.text)
    if "$" in text:
        at = text.index("$")
        problems.append(f"{name}: unrendered math near {text[max(0, at - 30):at + 30]!r}")
    if "parse error" in text.lower():
        problems.append(f"{name}: math parse error")
    for link in page.links:
        if link.startswith("http"):
            outside.add(link.split("#")[0])
            continue
        inside += 1
        target, _, anchor = link.partition("#")
        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), target)) if target else name
        if (DOCS / target).is_dir():
            target = posixpath.normpath(posixpath.join(target, "index.html"))
        if not (DOCS / target).is_file():
            problems.append(f"{name}: missing {link}")
        elif anchor and anchor not in pages[target].ids:
            problems.append(f"{name}: missing anchor {link}")
print(f"{len(pages)} pages, {sum(p.formulas for p in pages.values())} formulas, "
      f"{inside} internal links, {len(outside)} external links")
if "--external" in sys.argv:
    with ThreadPoolExecutor(8) as pool:
        for url, code in zip(sorted(outside), pool.map(status, sorted(outside))):
            if code != 200:
                print(f"{code}  {url}")
print("\n".join(problems) or "No problems found.")
sys.exit(bool(problems))
