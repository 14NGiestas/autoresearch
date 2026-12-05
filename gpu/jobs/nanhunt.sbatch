#!/bin/bash
#SBATCH -J nanhunt
#SBATCH -c 8
#SBATCH -t 00:30:00
#SBATCH -o /home/pauli/autoresearch/logs/nanhunt_%j.log
# Hunt the intermittent non-finite of step_gpu.
#
# Usage: sbatch gpu/jobs/nanhunt.sbatch [hog_gib] [reps] [omp_threads]
#
# One GPU job runs at a time. A host memory hog holds RAM beside it, so the
# amdgpu SVM worker must evict and restore the hipMalloc buffers. GIB = 0 runs
# the control with no hog. Each run prints the non-finite counts, the GTT and
# the available RAM while the step runs.
set -u
cd /home/pauli/autoresearch
GIB=${1:-9}
REPS=${2:-4}
OMPT=${3:-8}
GTT=/sys/class/drm/card1/device/mem_info_gtt_used
log() { echo "[$(date '+%F %H:%M:%S')] $*"; }
avail() { free -m | awk 'NR==2{print $7}'; }
svm() { dmesg 2>/dev/null | grep -c "svm_range_restore_work"; }
amdg() { dmesg 2>/dev/null | grep -iE "amdgpu|svm" | tail -3; }

log "node $(hostname) job ${SLURM_JOB_ID:-none} hog=${GIB}GiB reps=$REPS omp=$OMPT"
echo "svm lines before: $(svm)  available MiB: $(avail)"

nix develop .#rocm --command bash -c "cd /home/pauli/autoresearch && gpu/build.sh step_gpu.f90" || exit 2
gcc -O2 -o gpu/bin/memhog gpu/memhog.cpp || exit 2

HOG=0
if [ "$GIB" -gt 0 ]; then
  gpu/bin/memhog "$GIB" 900 &
  HOG=$!
  sleep 3
fi
echo "available MiB before the runs: $(avail)"

for i in $(seq 1 "$REPS"); do
  log "run $i of $REPS, hog=${GIB} GiB, omp=$OMPT"
  OMP_NUM_THREADS="$OMPT" nix develop .#rocm --command bash -c \
    "cd /home/pauli/autoresearch && gpu/bin/step_gpu 12 1024 1 1" \
    > "logs/nanhunt_run_${SLURM_JOB_ID}_${i}.out" 2>&1 &
  RUN=$!
  gttmax=0
  while kill -0 "$RUN" 2>/dev/null; do
    g=$(cat "$GTT" 2>/dev/null || echo 0)
    [ "$g" -gt "$gttmax" ] && gttmax=$g
    sleep 0.5
  done
  wait "$RUN"
  e=$?
  grep -E "full step|non-finite|OK: the GPU|FAIL|loss difference" \
    "logs/nanhunt_run_${SLURM_JOB_ID}_${i}.out" | head -20
  echo "  exit=$e  gtt_peak_MiB=$((gttmax/1048576))  available_MiB=$(avail)  svm=$(svm)"
  amdg | sed 's/^/  amdgpu: /'
done

if [ "$HOG" -ne 0 ]; then
  kill "$HOG" 2>/dev/null
  wait "$HOG" 2>/dev/null
fi
echo "svm lines after: $(svm)  available MiB: $(avail)"
log "done"
