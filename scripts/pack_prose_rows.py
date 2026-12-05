#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""pack_prose_rows.py -- the missing packer between prepare_prose and the BPE pass.

The composition records depend on this file, and the original was never in the
repository. The contract comes from bin/train_phase5_prose.sh:

    ~/.cache/autoresearch/prose/prose_all.txt = 59,385 shuffled train rows (seed 20260910)
    followed by 4,950 val rows from books that are never trained on.

The row contract matches the byte-level corpus of phases 1 to 4:
  * one row is 2049 ids, which is T+1 with T=2048.
  * the first id of a row is BOS (8188).
  * an ASCII byte b keeps the id b. A non-ASCII UTF-8 byte b gets the id 256+b.
  * the train rows are shuffled with the seed. The val rows keep their order
    after the train rows, so the train/val boundary survives the packer.

Why this file and not a rewrite of prepare_prose: prepare_prose emits one JSON
object per book, and the packer is what turns books into fixed-width rows. The
two concerns are separate, and the recorded numbers depend on the boundary.

Usage:
  python3 scripts/pack_prose_rows.py --train ~/.cache/autoresearch/prose/prose_train.jsonl \
      --val ~/.cache/autoresearch/prose/prose_val.jsonl \
      --out ~/.cache/autoresearch/prose/prose_all.txt
"""
import argparse
import json
import os
import random
import sys

BOS = 8188
T = 2048
SEED = 20260910


def byte_ids(text):
    """The byte-level id stream of one document."""
    return [(b if b < 128 else 256 + b) for b in text.encode("utf-8")]


def rows_of(text):
    """Cut one document into rows of T+1. A short final row is dropped."""
    ids = byte_ids(text)
    out = []
    for i in range(0, len(ids) - T + 1, T):
        out.append([BOS] + ids[i:i + T])
    return out


def read_jsonl(path):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                docs.append(json.loads(line)["text"])
            except (json.JSONDecodeError, KeyError):
                continue
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.expanduser("~/.cache/autoresearch/prose/prose_train.jsonl"))
    ap.add_argument("--val", default=os.path.expanduser("~/.cache/autoresearch/prose/prose_val.jsonl"))
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/autoresearch/prose/prose_all.txt"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-shuffle", action="store_true",
                    help="keep the book order, to inspect the packer")
    a = ap.parse_args()

    if not os.path.exists(a.train):
        sys.exit(f"missing {a.train}; run prepare_prose.py first")

    train_rows = []
    for text in read_jsonl(a.train):
        train_rows.extend(rows_of(text))
    val_rows = []
    if os.path.exists(a.val):
        for text in read_jsonl(a.val):
            val_rows.extend(rows_of(text))

    if not a.no_shuffle:
        random.Random(a.seed).shuffle(train_rows)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(" ".join(map(str, row)) + "\n")
        for row in val_rows:
            f.write(" ".join(map(str, row)) + "\n")

    print(f"{a.out}: train_rows={len(train_rows)} val_rows={len(val_rows)} "
          f"total={len(train_rows) + len(val_rows)} seed={a.seed} "
          f"shuffle={not a.no_shuffle}")
    if not a.no_shuffle:
        print("  the next row is read by tokenize_prose_bpe.py, whose N_TRAIN "
              "must equal the train count above")
    return 0


if __name__ == "__main__":
    sys.exit(main())
