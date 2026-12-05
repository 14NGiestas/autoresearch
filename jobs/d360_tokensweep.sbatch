#!/bin/bash
#SBATCH -J d360tok
#SBATCH -p debug
#SBATCH -c 8
#SBATCH -t 24:00:00
#SBATCH -o /home/pauli/autoresearch/logs/d360tok_%j.log
#
# d360 token sweep, one budget per job. Usage: sbatch d360_tokensweep.sbatch <epochs>
#
# Arch: d360 h10 kv2 (head_dim 36), the point that measured 2.18698 at 1 epoch.
# Recipe: k=4 tau=122 federated, reset-moments, outer nesterov lr 0.7, lr 6e-4.
# Data: rows_f0_tile8.npy and rows_holdout.npy, copied from halfbeast.
#   The 7812-row pool rows_f0[:7812] is 1 epoch. The federated driver advances
#   start_row every round, so N epochs need the pool tiled N times. Epoch 1 of
#   the tiled file is byte identical to rows_f0[:7812].
#
# Disk: a background cleaner keeps the last two rounds of every budget dir.
# The driver writes 4 worker checkpoints plus one common per round, so without
# the cleaner an 8-epoch run would need far more than /tmp has.
set -u
cd /home/pauli/autoresearch
E=${1:?usage: sbatch d360_tokensweep.sbatch <epochs>}
R=$((16 * E))
D=/tmp/d360_sweep
OUT=$D/sweep/e$E
PY=.venv-numpy/bin/python3
BYS=$HOME/.cache/autoresearch/tok_tables/token_bytes.txt
bin/disk_preflight "$D" || exit 3
mkdir -p "$OUT"

echo "d360 tokensweep epochs=$E rounds=$R job=${SLURM_JOB_ID} host=$(hostname) $(date '+%F %H:%M:%S')"
echo "arch: d360 h10 kv2 l12 (head_dim 36); init init_d360h10; lr 6e-4 federated"
echo "data: rows_f0_tile8.npy (epoch 1 == rows_f0[:7812]); holdout rows_holdout.npy"
echo "bytes: $BYS"

cleaner() {
  while true; do
    sleep 120
    for o in "$D"/sweep/e*/; do
      [ -d "$o" ] || continue
      maxc=$(ls -d "$o"round*_common 2>/dev/null | sed 's#.*round##;s#_common##' | sort -n | tail -1)
      [ -n "${maxc:-}" ] || continue
      keep=$((maxc - 1))
      for d in "$o"round*_common; do
        [ -d "$d" ] || continue
        n=$(basename "$d" | sed 's#round##;s#_common##')
        if [ "$n" -lt "$keep" ]; then rm -rf "$d"; fi
      done
      for d in "$o"r*_w[0-9]; do
        [ -d "$d" ] || continue
        n=$(basename "$d" | sed 's#^r##;s#_w[0-9]$##')
        if [ "$n" -lt "$keep" ]; then rm -rf "$d"; fi
      done
    done
  done
}
cleaner &
CLPID=$!

$PY scripts/fedavg_rounds.py --regime federated --k 4 --tau 122 --rounds "$R" \
    --init "$D/init_d360h10" \
    --rows "$D/data/rows_f0_tile8.npy" \
    --holdout "$D/data/rows_holdout.npy" \
    --reset-moments --outer nesterov --outer-lr 0.7 \
    --build-dir "$D/bd_hd36" --out "$OUT" >> "$OUT/run.log" 2>&1
RC=$?

kill "$CLPID" 2>/dev/null
wait "$CLPID" 2>/dev/null
echo "driver rc=$RC"
mt=$(grep -c "bpb (holdout)" "$OUT/run.log" 2>/dev/null || echo 0)
echo "evals written: $mt"
tail -2 "$OUT/run.log"
echo "fim epochs=$E $(date '+%F %H:%M:%S')"
