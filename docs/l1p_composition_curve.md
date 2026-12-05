# The composition tax: what is measured, and the path to a speedup

Date: 2026-09-28. Owner: l1-paradox. Registry: hyp_ea9457.

## The question

Can K parallel shards be merged so that 16 years of fermi becomes 6 months?
That needs a speedup of about 32. The composition recipe is measured. The path
from the recipe to a speedup was not. This note closes that path from the
numbers that are already on the record.

## The instrument

Every arm is on the same pool (rows_f0, d96, holdout of 100 rows) and uses the
same recipe: inner Adam at lr 6e-4, moments reset at every sync, outer Nesterov
at lr 0.7 and mu 0.9, tau the sync interval.

The fair baseline is the single machine with the SAME outer optimizer. It takes
1952 steps in 16 rounds at tau=122 and gives 2.49638.

Two numbers are computed for each arm.

    tax      bpb(arm) - bpb(baseline). A negative tax means the arm wins.

    speedup  the single machine with the same outer needs D tokens to reach the
             quality of the arm. The arm reaches it in 1952 steps of wall-clock,
             which is 2.00e6 tokens. speedup = D / 2.00e6.

D comes from the measured plain single-machine law at d96:

    L(D) = 1.760 + 530.7 * D^-0.458        (rmse 0.0022, D in tokens)

so D = (530.7 / (bpb - 1.760))^(1/0.458).

## The measured curve

Every number in this table is on the OLD pool, rows_f0, and comes from the
records. No new point is mixed in.

Held at the recorded compute of every arm: 4 workers, 1952 steps for each
worker, which is 7808 worker steps, and 16 syncs at tau=122.

| arm | bpb | tax | D tokens | speedup |
|---|---|---|---|---|
| baseline K=1 tau=122 | 2.49638 | 0.00000 | 1.74e6 | 0.87 |
| K=4 tau=488 (4 syncs) | 2.55000 | +0.05362 | 1.49e6 | 0.75 |
| K=4 tau=244 (8 syncs) | 2.34745 | -0.14893 | 2.84e6 | 1.42 |
| K=4 tau=122 (16 syncs) | 2.33183 | -0.16455 | 3.02e6 | 1.51 |
| K=4 tau=61 (32 syncs) | 2.32519 | -0.17119 | 3.09e6 | 1.55 |
| K=8 tau=122 (16 syncs) | 2.32762 | -0.16876 | 3.07e6 | 1.53 |

The same-outer baseline scores 0.87 and not 1.00, because the round structure
costs 0.05 against a plain single machine at the same wall-clock. The speedup
of the composition recipe OVER that baseline is 1.51/0.87 = 1.74 at tau=122,
and 1.55/0.87 = 1.78 at tau=61.

The second reading is the one in docs/sync_composition.md. The plain single
machine at the same wall-clock is 2.44475. At K times the compute it is 2.12000
for K=4. The arm keeps (2.44475 - 2.33183) / (2.44475 - 2.12000) = 35 percent of
that gap. For K=8 the same count gives 28 percent.

## The answer

The composition recipe is a real but bounded gain. It gives about 1.5x in
tokens, or 1.74x over the fair same-optimizer baseline, and it saturates at
K=4. It does not deliver the 32x of the goal. The step efficiency is the larger
lever, and hyp_c3aed6 holds that number.

## What is missing

Two cells of the curve do not exist.

1. K=2 at tau=122. The K axis has K=1, 4, and 8. The shape between K=1 and K=4
   is not measured.
2. The K axis at a FIXED TOTAL COMPUTE. Every recorded K point holds the steps
   for each worker at 1952, so the total compute grows with K. The mission
   question wants a fixed total budget, where each worker takes total/K steps.

## Why the run did not happen

The pool and the init lived in /tmp. /tmp was cleared. The files are gone, and
they are not in git. The exact pool cannot be rebuilt, because the Project
Gutenberg cache has no script and the packer that cut the rows is not in the
repository.

Two pieces were recovered or rebuilt.

* `rows_holdout.npy` survived in the Nix store, in 28 snapshots of a job staging
  directory. It is a copy of the recorded holdout of 100 rows.
* The pool itself was rebuilt from the public Gutenberg catalog (650 Portuguese
  books) plus the Machado corpus, which are the sources of the recorded pool.
  `scripts/fetch_pg_pt.py` fetches the catalog. `scripts/fetch_mec_machado.py`
  was already present. `scripts/pack_prose_rows.py` is the packer that was
  missing, and it writes the contract of bin/train_phase5_prose.sh: rows of
  2049 ids, BOS first, a shuffled train block, and a val block after it.
  `scripts/pool_from_text.py` writes the rows for the trainer.

The rebuilt pool has 48854 rows of 1025 tokens, which is 50.1M tokens. It is
NOT bit-identical to rows_f0, so its bpb values are NOT comparable to the
recorded table above. A first arm must calibrate the offset.

OLD POOL means the recorded table above, and every existing evidence entry of
hyp_ea9457. NEW POOL means the queued run below, and nothing else. Keep the two
apart until the calibration arm measures the offset.

`jobs/l1p_curve.sbatch` holds the run. It measures K=1, 2, and 4 at the fixed
wall-clock of 1952 steps, and then three arms at the fixed compute of 7808
worker steps. The node was held by other agents, so the job is still in the
queue.

## The curve measured on the rebuilt pool

Job 305, 2026-09-29, recipe reset + outer 0.7, tau=122, d96. All arms are on the
ONE rebuilt pool, so the tax column is a difference inside a single pool and is
valid. The bpb level is NOT comparable to the table above, and the offset is
not a shift: the recorded winner K=4 is 2.33183 on the old pool and 2.37462 on
the new one (+0.043), while the fair baseline K=1 is 2.49638 old and 2.69082
new (+0.194). The new pool widens the gap, it does not move it.

Budget A, fixed wall-clock of 1952 steps for each worker:

| arm | K | compute | bpb | tax |
|---|---|---|---|---|
| k1_s1952 | 1 | 1952 | 2.69082 | 0.00000 |
| k2_s1952 | 2 | 3904 | 2.46130 | -0.22952 |
| k4_s1952 | 4 | 7808 | 2.37462 | -0.31620 |

Budget B, fixed total compute of 7808 worker steps, so the wall-clock is C/K:

| arm | K | rounds | steps/worker | bpb | tax |
|---|---|---|---|---|---|
| k1_c7808 | 1 | 64 | 7808 | 2.46295 | 0.00000 |
| k2_c7808 | 2 | 32 | 3904 | 2.39743 | -0.06552 |
| k4_s1952 | 4 | 16 | 1952 | 2.37462 | -0.08833 |
| k8_c7808 | 8 | 8 | 976 | 2.56684 | +0.10389 |

Budget B is the axis the records never had, and it is the axis that must be
read with care. The tax falls to K=4 and then reverses at K=8, where eight
workers are worse than one machine.

That reversal is a BUDGET ARTEFACT, not a composition limit, and three
measurements on this same pool say so.

| reading | K=1 | K=2 | K=4 | K=8 | K=8 minus K=4 |
|---|---|---|---|---|---|
| wall-clock, 1952 steps/worker | 2.69082 | 2.46130 | 2.37462 | 2.32845 | -0.04617 |
| wall-clock, 488 steps/worker | - | - | 2.76499 | 2.71575 | -0.04924 |
| recorded pool, 1952 steps/worker | 2.49638 | - | 2.33183 | 2.32762 | -0.00421 |

At fixed compute, the number of rounds is 7808/(K*tau), so K=8 receives only
976 steps per worker against the 1952 of K=4. It gets half the training and
half the rounds. Held at equal steps per worker, K=8 is the best arm measured,
on this pool and on the recorded one.

So the sentence the record should carry is the one in docs/sync_composition.md
and job 324 together: the recorded curve is already flat from K=4 to K=8, and
what a fixed-compute budget measures is a budget effect, not composition.

No speedup is reported here. The equivalent-token conversion uses the scale law
measured on the OLD pool, and applying it to a new pool is exactly the
comparison this project refuses. The conversion becomes valid once a long
single-machine curve is measured on the SAME pool.

## The limits

The scale law is measured on plain single-machine runs. D for an arm with the
outer optimizer is an extrapolation of that law and not a measurement. D is
undefined when bpb is at or below 1.760.

## How to read the numbers

Each recorded bpb comes from `docs/sync_composition.md` and the evidence of
hyp_ea9457 in `hep/registry.jsonl`. The tax, D, and the speedup come from
`scripts/l1p_tax_analysis.py`, which prints the table above.
