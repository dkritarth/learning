#!/usr/bin/env python3
"""Fetch the PDFs and clones listed in notes/*/manifest.json into papers/ and code/.

Usage: python3 scripts/fetch.py [--only papers|code]
Existing files and clones are left alone. Needs Python 3.8+ and git.
"""
import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT = "Mozilla/5.0 (X11; Linux x86_64)"


def fetch_paper(paper):
    if not paper["pdf"]:
        print(f"SKIP  {paper['title']} ({paper['year']}): no free copy. See {paper['page']}")
        return True
    target = ROOT / "papers" / paper["file"]
    if target.exists():
        print(f"HAVE  {target.name}")
        return True
    try:
        request = urllib.request.Request(paper["pdf"], headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    except OSError as error:
        print(f"FAIL  {target.name}: {error}")
        return False
    if not data.startswith(b"%PDF"):
        print(f"FAIL  {target.name}: the server did not return a PDF. See {paper['page']}")
        return False
    partial = target.with_suffix(".part")
    partial.write_bytes(data)
    partial.rename(target)
    print(f"OK    {target.name} ({len(data) // 1024} KB)")
    return True


def fetch_repo(repo):
    target = ROOT / "code" / repo["name"]
    if target.exists():
        print(f"HAVE  {repo['name']}")
        return True

    def git(*args):
        subprocess.run(["git", "-C", str(target), *args], check=True)

    target.mkdir(parents=True)
    try:
        git("init", "-q")
        git("remote", "add", "origin", repo["url"])
        git("fetch", "-q", "--depth", "1", "origin", repo["commit"])
        git("-c", "core.hooksPath=/dev/null", "-c", "advice.detachedHead=false",
            "checkout", "-q", repo["commit"])
    except subprocess.CalledProcessError as error:
        print(f"FAIL  {repo['name']}: {error}. Delete {target} before you retry.")
        return False
    print(f"OK    {repo['name']} at {repo['commit'][:7]}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["papers", "code"])
    only = parser.parse_args().only
    manifests = [json.loads(p.read_text()) for p in sorted(ROOT.glob("notes/*/manifest.json"))]
    results = []
    if only != "code":
        (ROOT / "papers").mkdir(exist_ok=True)
        results += [fetch_paper(p) for m in manifests for p in m.get("papers", [])]
    if only != "papers":
        (ROOT / "code").mkdir(exist_ok=True)
        results += [fetch_repo(r) for m in manifests for r in m.get("repos", [])]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
