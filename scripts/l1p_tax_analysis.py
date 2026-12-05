# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.2"]
# ///
"""l1p_tax_analysis.py -- the composition tax and the path to a speedup.

Two numbers are computed for each arm.

  tax      bpb(arm) - bpb(single machine, same outer optimizer, same
           wall-clock). A negative tax means the composition is better.

  speedup  the single machine with the same outer needs D_eq tokens to reach
           the quality of the arm. The arm reaches it in S tokens of wall-clock.
           speedup = D_eq / S.

The scale law is the one the repository measured on a single machine, with no
outer optimizer, at d96:

    L(D) = 1.760 + 530.7 * D^-0.458        (rmse 0.0022, D in tokens)

Two limits are stated, because they are honest limits.
  * the law is measured on plain single-machine runs, so D_eq for an arm with
    the outer optimizer is an extrapolation of that law, not a measurement.
  * D_eq is undefined when bpb <= Linf, because the model cannot pass 1.760 on
    this curve. The tool prints "beyond" in that case.

Usage:
  .venv-numpy/bin/python3 scripts/l1p_tax_analysis.py                 # records
  .venv-numpy/bin/python3 scripts/l1p_tax_analysis.py --glob '~/.cache/autoresearch/l1p/curve/*/history.json'
"""
import argparse
import glob
import json
import math

LINF, A, ALPHA = 1.760, 530.7, 0.458
T = 1024        # tokens per training step


def d_eq(bpb):
    """Tokens the single machine needs to reach this bpb, or None."""
    if bpb <= LINF:
        return None
    return (A / (bpb - LINF)) ** (1.0 / ALPHA)


def row(name, bpb, s_wall, k, tau, r):
    de = d_eq(bpb)
    print(f"  {name:<16} {bpb:8.5f}  K={k:<2} tau={tau:<4} R={r:<3} "
          f"steps/w={s_wall:<6} compute={k * s_wall:<6} "
          f"D_eq={('%.3e' % de) if de else 'beyond':>10}")


def recorded():
    print("RECORDED ARMS (d96, pool f0, holdout 100 rows, byte-weighted bpb)")
    print("  the fair baseline is K=1 with the same outer, same wall-clock")
    base = 2.49638
    print(f"  baseline  K=1 tau=122 R=16 steps/w=1952 outer=0.7 -> {base:.5f}")
    rows = [
        ("k4_t488", 2.55000, 1952, 4, 488, 4),
        ("k4_t244", 2.34745, 1952, 4, 244, 8),
        ("k4_t122", 2.33183, 1952, 4, 122, 16),
        ("k4_t61", 2.32519, 1952, 4, 61, 32),
        ("k8_t122", 2.32762, 1952, 8, 122, 16),
    ]
    print()
    print("  tax(K,tau) against the K=1 same-outer baseline, and the speedup")
    print(f"  {'arm':<10} {'bpb':>8} {'tax':>9} {'D_eq':>11} {'speedup':>8}")
    for nm, b, s, k, tau, r in rows:
        de = d_eq(b)
        # the arm wall-clock is s steps: the same on every machine
        sp = de / (s * T) if de else float('nan')
        print(f"  {nm:<10} {b:8.5f} {b - base:+9.5f} "
              f"{('%.3e' % de) if de else 'beyond':>11} {sp:8.3f}")
    # the same-outer baseline itself, for reading the speedup
    de_b = d_eq(base)
    print(f"  {'baseline':<10} {base:8.5f} {0.0:+9.5f} {de_b:.3e} "
          f"{de_b / (1952 * T):8.3f}")
    print()
    print("  reference: a plain single machine at the same wall-clock is")
    print("  2.44475, and at K times the compute it is 2.12000 for K=4.")


def from_glob(pat, base_file=None, base_bpb=None):
    arms = []
    for p in sorted(glob.glob(pat)):
        h = json.load(open(p))
        c = h["config"]
        if not h.get("history"):
            continue
        arms.append((p, c, h["history"][-1]["bpb"]))
    if not arms:
        print(f"no history.json under {pat}")
        return
    base = base_bpb
    if base is None:
        for p, c, b in arms:
            if c["k"] == 1 and c["tau"] == 122 and c["rounds"] == 16:
                base = b
    if base is None:
        print("no K=1 tau=122 R=16 baseline in the glob; pass --base-bpb")
        return
    print(f"  baseline (K=1 tau=122 R=16) = {base:.5f}")
    print(f"  {'arm':<26} {'bpb':>8} {'tax':>9} {'D_eq':>11} {'speedup':>8}")
    for p, c, b in arms:
        de = d_eq(b)
        sp = de / (c["rounds"] * c["tau"] * T) if de else float('nan')
        tag = p.split("/")[-2]
        print(f"  {tag:<26} {b:8.5f} {b - base:+9.5f} "
              f"{('%.3e' % de) if de else 'beyond':>11} {sp:8.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=None)
    ap.add_argument("--base-bpb", type=float, default=None)
    a = ap.parse_args()
    if a.glob:
        from_glob(a.glob, base_bpb=a.base_bpb)
    else:
        recorded()


if __name__ == "__main__":
    main()
