#!/bin/bash
#SBATCH -J l1p_curve
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -o /home/pauli/autoresearch/logs/l1p_curve_%j.log
# jobs/l1p_curve.sbatch -- the composition tax as a function of K and tau.
#
# Two budgets, both against the single machine WITH the same outer optimizer.
#
# axis C (fixed total compute): every arm spends C = 7808 worker steps, so the
#   wall-clock is C/K. The single machine of the same compute is the K=1 arm.
# axis S (fixed wall-clock): every worker takes 1952 steps, so the compute is
#   K times 1952. The single machine of the same wall-clock is the K=1 arm.
#
# The recipe is the recorded winner: moments reset at every sync, outer
# Nesterov at lr 0.7, mu 0.9, tau 122. One arm is K=4/tau=122/S=1952, which is
# the recorded calibration point (recorded 2.33183).
set -euo pipefail
cd /home/pauli/autoresearch
PY=.venv-numpy/bin/python3
W=/tmp/l1p
OUT=$W/curve
mkdir -p "$OUT"
N=$( $PY -c "import numpy as np; print(np.load('$W/rows.npy').shape[0])" )
# the trainer reads [start_row, start_row+ntrain). The widest arm needs
# (R-1)*tau = 3782 rows of headroom beyond nfull.
NF=$(( N - 3900 ))
if [ "$NF" -gt 7812 ]; then NF=7812; fi
echo "pool rows=$N  nfull=$NF  start $(date '+%F %H:%M:%S')"

arm () {  # arm K R tag
  local K=$1 R=$2 tag=$3
  echo "=== arm $tag: K=$K R=$R tau=122  $(date '+%H:%M:%S')"
  $PY scripts/fedavg_rounds.py --k "$K" --tau 122 --rounds "$R" \
    --out "$OUT/$tag" --init "$W/init" --rows "$W/rows.npy" \
    --holdout "$W/rows_holdout.npy" --nfull "$NF" \
    --reset-moments --outer nesterov --outer-lr 0.7 --outer-mom 0.9 \
    > "$OUT/$tag.log" 2>&1
  echo "  arm $tag done $(date '+%H:%M:%S')"
  grep -E "bpb \(holdout\)" "$OUT/$tag.log" | tail -1
}

# calibration first: the recorded winner, to measure the offset of the new pool
arm 4 16 k4_s1952
# wall-clock axis
arm 2 16 k2_s1952
arm 1 16 k1_s1952
# fixed-compute axis
arm 2 32 k2_c7808
arm 1 64 k1_c7808
arm 8 8  k8_c7808

echo "=== summary $(date '+%F %H:%M:%S') ==="
for t in k4_s1952 k2_s1952 k1_s1952 k2_c7808 k1_c7808 k8_c7808; do
  printf "%-10s %s\n" "$t" "$(grep -E 'bpb \(holdout\)' "$OUT/$t.log" | tail -1)"
done
