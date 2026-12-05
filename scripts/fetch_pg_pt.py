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
size goes into manifest.tsv, so the corpus stays auditable.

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
    ids = [r["Text#"] for r in rows
           if "pt" in (r.get("Language") or "").split(";") and r.get("Text#")]
    ids = sorted({i for i in ids if i.isdigit()}, key=int)
    print(f"catalog: {len(ids)} portuguese books", flush=True)

    os.makedirs(a.out, exist_ok=True)
    man = open(os.path.join(a.out, "manifest.tsv"), "w", encoding="utf-8")
    man.write("id\turl\tbytes\tsha256\n")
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
            man.write(f"{i}\t{url}\t{len(raw)}\t"
                      f"{hashlib.sha256(raw).hexdigest()}\n")
            man.flush()
            ok += 1
            break
        else:
            fail += 1
            if fail <= 10:
                print(f"  failed {i}", flush=True)
        time.sleep(a.delay)
        if (ok + fail) % 100 == 0:
            print(f"  {ok} ok, {skip} skip, {fail} fail", flush=True)
    man.close()
    print(f"done: {ok} ok, {skip} skip, {fail} fail -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
