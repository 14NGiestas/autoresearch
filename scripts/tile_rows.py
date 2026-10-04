#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.2"]
# ///
"""Repete o pool N vezes, para que um run longo nunca fique sem dados.

Por que um script e nao um comando uv: `uv run --with numpy python` usa o Python do
sistema, que aqui e' 3.10, e o numpy 2.5.2 exige 3.12. Um script com cabecalho PEP
723 pede o interpretador certo ao uv. A regra da casa e' a mesma: `uv run
<script>` e' seguro, `uv run <comando>` nao e'.

Uso: uv run scripts/tile_rows.py --in SRC --out DST --times N
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="src")
ap.add_argument("--out", dest="dst")
ap.add_argument("--times", type=int)
ap.add_argument("--count-only", help="imprime so' o numero de linhas e sai")
a = ap.parse_args()

if a.count_only:
    # Le o numero de linhas do ficheiro. E' assim que o job descobre o NFULL real,
    # em vez de confiar numa constante escrita a mao ao lado.
    print(np.load(a.count_only, mmap_mode="r").shape[0])
    raise SystemExit(0)
if not a.src or not a.dst:
    raise SystemExit("--in e --out sao obrigatorios, ou entao usa --count-only")

if a.times < 1:
    raise SystemExit("--times tem de ser pelo menos 1")

orig = np.load(a.src, mmap_mode="r")
if a.times == 1:
    out = np.asarray(orig)
else:
    out = np.repeat(np.asarray(orig), a.times, axis=0)
np.save(a.dst, out)
tok = out.shape[0] * (out.shape[1] - 1)
print(f"tiled {a.times}x: {orig.shape} -> {out.shape}, {tok/1e6:.1f}M tokens")
print(f"  {a.dst}")
