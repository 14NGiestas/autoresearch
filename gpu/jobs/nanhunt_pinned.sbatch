#!/bin/bash
#SBATCH -J nanpin
#SBATCH -c 8
#SBATCH -t 00:40:00
#SBATCH -o /home/pauli/autoresearch/logs/nanpin_%j.log
# Test whether pinned host memory removes the non-finite.
#
# hipMalloc memory can be evicted and restored by the amdgpu SVM worker.
# hipHostMalloc memory is page-locked, so the worker cannot move it.
set -u
cd /home/pauli/autoresearch
log() { echo "[$(date '+%F %H:%M:%S')] $*"; }

run_cfg() {
  local label=$1 pin=$2 reps=$3 pass=0 fail=0 i e
  for i in $(seq 1 "$reps"); do
    OMP_NUM_THREADS=8 GPU_BWD_DIAG=1 GPU_BWD_PINNED="$pin" nix develop .#rocm \
      --command bash -c "cd /home/pauli/autoresearch && gpu/bin/step_gpu 12 1024 1 1" \
      > "logs/nanpin_${SLURM_JOB_ID}_${label}_${i}.out" 2>&1
    e=$?
    if [ "$e" -eq 0 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); fi
    echo "  [$label] run $i exit=$e $(grep -m1 'FAIL [a-z]' \
      "logs/nanpin_${SLURM_JOB_ID}_${label}_${i}.out")"
  done
  echo "[$label] pass=$pass fail=$fail"
}

log "job ${SLURM_JOB_ID} node $(hostname)"
free -m | head -2
nix develop .#rocm --command bash -c "cd /home/pauli/autoresearch && gpu/build.sh step_gpu.f90" || exit 2
run_cfg malloc 0 6
run_cfg pinned 1 6
log done
