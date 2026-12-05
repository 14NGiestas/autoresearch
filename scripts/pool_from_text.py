# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.2"]
# ///
"""pool_from_text.py -- build a BPE rows pool from plain text.

The recorded composition runs used a rows .npy file that is gone.
This tool builds a replacement pool from text that is on disk or fetchable,
with the same row contract.

Contract, and why each part exists:
  * every row has exactly T+1 ids, so train_run can take a row as one sample.
  * every row starts with BOS (8188), the convention of prepare_prose.py.
  * the file is (N, T+1) int32 in Fortran order, the format of rows_to_npy.py.
  * the last --holdout rows are reserved and never trained on.
  * the encoder is the repository BPE tokenizer, so the ids match the model.

Usage:
  .venv-numpy/bin/python3 scripts/pool_from_text.py \
      --jsonl ~/.cache/autoresearch/prose/prose_train.jsonl \
      --out ~/.cache/autoresearch/l1p/rows.npy \
      --holdout-out ~/.cache/autoresearch/l1p/rows_holdout.npy --holdout 100 --T 1024
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_driver import load_enc  # noqa: E402

BOS = 8188


def texts_from_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)["text"]
            except (json.JSONDecodeError, KeyError):
                continue


def texts_from_txt(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        yield f.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", action="append", default=[],
                    help="jsonl file with a text field, one book per line")
    ap.add_argument("--txt", action="append", default=[],
                    help="plain text file, taken as one document")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout-out", default=None)
    ap.add_argument("--holdout", type=int, default=100)
    ap.add_argument("--T", type=int, default=1024)
    a = ap.parse_args()

    enc = load_enc()
    print(f"encoder n_vocab={enc.n_vocab}", flush=True)

    srcs = [(p, texts_from_jsonl) for p in a.jsonl] + \
           [(p, texts_from_txt) for p in a.txt]
    if not srcs:
        sys.exit("no input: give --jsonl or --txt")

    rows = []
    buf = [BOS]
    ntok = nbytes = ndocs = 0
    for path, reader in srcs:
        for text in reader(path):
            ndocs += 1
            nbytes += len(text.encode("utf-8"))
            for i in enc.encode_ordinary(text):
                buf.append(i)
                ntok += 1
                if len(buf) == a.T + 1:
                    rows.append(buf)
                    buf = [BOS]
    if len(buf) > a.T // 2:          # keep a half-full tail row
        buf += [BOS] * (a.T + 1 - len(buf))
        rows.append(buf)
    n_tail = 1 if rows and rows[-1][-1] == BOS else 0
    print(f"docs={ndocs} tokens={ntok} text_MB={nbytes/1e6:.1f} "
          f"rows={len(rows)} (tail_padded={n_tail})", flush=True)

    arr = np.asfortranarray(np.asarray(rows, dtype=np.int32))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # the holdout must be outside every training window. The trainer reads
    # rows [start_row, start_row+ntrain), so the body is rows[:-holdout] and
    # the holdout is the reserved suffix. A slice of an F-order array is not
    # F-contiguous, and a C-order file makes the Fortran loader read it
    # transposed. Re-apply the order after the slice.
    body = np.asfortranarray(arr[:len(arr) - a.holdout])
    hold = np.asfortranarray(arr[len(arr) - a.holdout:])
    np.save(a.out, body)
    print(f"{a.out}: shape={body.shape} dtype={body.dtype}", flush=True)
    if a.holdout_out:
        np.save(a.holdout_out, hold)
        print(f"{a.holdout_out}: shape={hold.shape}", flush=True)


if __name__ == "__main__":
    main()
