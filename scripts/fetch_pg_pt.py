#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""fetch_pg_pt.py -- harvest every Project Gutenberg Portuguese book as text.

The recorded composition pool came from ~/.cache/autoresearch/prose_pg/cache/epub plus the MEC
Machado corpus. The cache is gone and no script in the repository built it.
This tool rebuilds the cache from the public Gutenberg catalog, so the pool is
reproducible again.

The layout is the one prepare_prose.py expects:
    OUT/cache/epub/<id>/pg<id>.txt

The catalog is the pinned feed pg_catalog.csv. Every file's url, sha256 and byte
size goes into manifest.tsv, so the corpus stays auditable. A second file,
pg_pt_meta.tsv, carries the id,tag,author,title columns that prepare_prose.py
reads, derived from the catalog.

Politeness: one request at a time with a small delay, a browser User-Agent, and
a skip for files that already exist.

Usage: fetch_pg_pt.py [--out DIR] [--catalog FILE]
        defaults: ~/.cache/autoresearch/prose_pg and ~/.cache/autoresearch/pg_catalog.csv
"""
import argparse
import csv
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request

UA = "autoresearch-prose/0.1 (training corpus research; contact: local user)"
MIRRORS = [
    "https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt",
    "https://www.gutenberg.org/cache/epub/{i}/pg{i}-0.txt",
    "https://www.gutenberg.org/files/{i}/{i}-0.txt",
]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/autoresearch/prose_pg"))
    ap.add_argument("--catalog", default=os.path.expanduser("~/.cache/autoresearch/pg_catalog.csv"))
    ap.add_argument("--delay", type=float, default=0.25)
    a = ap.parse_args()
    if not os.path.exists(a.catalog):
        print(f"catalog missing: {a.catalog}", file=sys.stderr)
        return 2
    rows = list(csv.DictReader(open(a.catalog, encoding="utf-8")))
    catalog = {}
    for r in rows:
        txt = (r.get("Text#") or "").strip()
        lang = (r.get("Language") or "")
        if txt.isdigit() and "pt" in lang.split(";"):
            catalog[txt] = {"title": r.get("Title", "").strip(),
                            "authors": r.get("Authors", "").strip(),
                            "language": lang.split(";")[0].strip()}
    ids = sorted(catalog, key=int)
    print(f"catalog: {len(ids)} portuguese books", flush=True)

    os.makedirs(a.out, exist_ok=True)
    ok = skip = fail = 0
    for i in ids:
        d = os.path.join(a.out, "cache", "epub", i)
        p = os.path.join(d, f"pg{i}.txt")
        if os.path.exists(p) and os.path.getsize(p) > 1000:
            skip += 1
            continue
        os.makedirs(d, exist_ok=True)
        for tpl in MIRRORS:
            url = tpl.format(i=i)
            try:
                raw = get(url)
            except (urllib.error.HTTPError, urllib.error.URLError, OSError):
                continue
            if len(raw) < 1000:
                continue
            open(p, "wb").write(raw)
            ok += 1
            break
        else:
            fail += 1
            if fail <= 10:
                print(f"  failed {i}", flush=True)
        time.sleep(a.delay)
        if (ok + fail) % 100 == 0:
            print(f"  {ok} ok, {skip} skip, {fail} fail", flush=True)

    # Rebuild both files from disk, not from the loop counters: a resume must
    # not lose the skipped files. manifest.tsv is provenance (id,url,bytes,sha);
    # pg_pt_meta.tsv is the id,tag,author,title table prepare_prose.py reads.
    man_p = os.path.join(a.out, "manifest.tsv")
    meta_p = os.path.join(a.out, "pg_pt_meta.tsv")
    def slug(s):
        return "".join(c for c in s if c.isalnum() or c in "-_. ")
    manifest_rows = []
    meta_rows = []
    for i in ids:
        d = os.path.join(a.out, "cache", "epub", i)
        p = os.path.join(d, f"pg{i}.txt")
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            continue
        raw = open(p, "rb").read()
        url = MIRRORS[0].format(i=i)
        manifest_rows.append((i, url, len(raw), hashlib.sha256(raw).hexdigest()))
        meta = catalog.get(i, {})
        t = slug(meta.get("title", "")).replace("\t", " ").replace("\n", " ")
        a_ = meta.get("authors", "").replace("\t", " ").replace("\n", " ")
        lang = meta.get("language", "pt")
        meta_rows.append((i, lang, a_, t))
    with open(man_p, "w", encoding="utf-8") as man:
        man.write("id\turl\tbytes\tsha256\n")
        for i, url, n, sha in manifest_rows:
            man.write(f"{i}\t{url}\t{n}\t{sha}\n")
    with open(meta_p, "w", encoding="utf-8") as meta:
        meta.write("id\ttag\tauthor\ttitle\n")
        for i, lang, authors, title in meta_rows:
            meta.write(f"{i}\t{lang}\t{authors}\t{title}\n")
    print(f"done: {len(manifest_rows)} files -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
