#!/bin/bash
#SBATCH -J nanmat
#SBATCH -c 8
#SBATCH -t 00:40:00
#SBATCH -o /home/pauli/autoresearch/logs/nanmat_%j.log
# Hunt matrix: thread count and memory pressure against the non-finite.
#
# Each run is one step_gpu process with GPU_BWD_DIAG=1, so the output records
# which step and which phase first goes non-finite, and whether a second read
# of the same buffer differs from the first.
set -u
cd /home/pauli/autoresearch
log() { echo "[$(date '+%F %H:%M:%S')] $*"; }

run_cfg() {
  local label=$1 gib=$2 omp=$3 reps=$4 hog=0 pass=0 fail=0 i e
  if [ "$gib" -gt 0 ]; then
    gpu/bin/memhog "$gib" 1200 &
    hog=$!
    sleep 3
  fi
  for i in $(seq 1 "$reps"); do
    OMP_NUM_THREADS="$omp" GPU_BWD_DIAG=1 nix develop .#rocm --command bash -c \
      "cd /home/pauli/autoresearch && gpu/bin/step_gpu 12 1024 1 1" \
      > "logs/nanmat_${SLURM_JOB_ID}_${label}_${i}.out" 2>&1
    e=$?
    if [ "$e" -eq 0 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); fi
    echo "  [$label] run $i exit=$e firstbad=$(grep -m1 'nonfinite [1-9]' \
      "logs/nanmat_${SLURM_JOB_ID}_${label}_${i}.out" | tr -s ' ' | cut -c1-70) unstable=$(grep -c 'DIAG unstable' \
      "logs/nanmat_${SLURM_JOB_ID}_${label}_${i}.out")"
    grep -E "DIAG unstable|FAIL [a-z]|OK: the GPU" \
      "logs/nanmat_${SLURM_JOB_ID}_${label}_${i}.out" | head -4
  done
  if [ "$hog" -ne 0 ]; then kill "$hog" 2>/dev/null; wait "$hog" 2>/dev/null; fi
  echo "[$label] pass=$pass fail=$fail"
}

log "job ${SLURM_JOB_ID} node $(hostname)"
free -m | head -2
nix develop .#rocm --command bash -c "cd /home/pauli/autoresearch && gpu/build.sh step_gpu.f90" || exit 2
gcc -O2 -o gpu/bin/memhog gpu/memhog.cpp || exit 2
run_cfg omp8nohog 0 8 4
run_cfg omp1nohog 0 1 4
run_cfg omp1hog9 9 1 4
log done
