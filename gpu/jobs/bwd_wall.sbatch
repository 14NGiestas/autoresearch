#!/bin/bash
#SBATCH -J gpubwd
#SBATCH -c 8
#SBATCH -t 00:30:00
#SBATCH -o /home/pauli/autoresearch/logs/gpubwd_%j.log
# Build and run one or more gpu/ programs on the GPU node.
#
# Usage: sbatch gpu/jobs/bwd_wall.sbatch "prog.f90 [args]" [...]
# Each program runs alone and to completion before the next one starts.
# Quote a spec that carries arguments: "layer_bwd_gpu.f90 1024".
set -u
cd /home/pauli/autoresearch
[ "$#" -ge 1 ] || { echo "usage: sbatch gpu/jobs/bwd_wall.sbatch \"prog.f90 [args]\" [...]"; exit 2; }
log() { echo "[$(date '+%F %H:%M:%S')] $*"; }
log "node $(hostname) job ${SLURM_JOB_ID:-none}"
rc=0
for SPEC in "$@"; do
  P=${SPEC%% *}
  ARGS=""
  [ "$SPEC" = "$P" ] || ARGS=${SPEC#* }
  nix develop .#rocm --command bash -c "cd /home/pauli/autoresearch && gpu/build.sh $P" || { rc=2; continue; }
  BIN="/home/pauli/autoresearch/gpu/bin/$(basename "$P" .f90)"
  log "run $BIN $ARGS"
  OMP_NUM_THREADS=8 nix develop .#rocm --command bash -c "cd /home/pauli/autoresearch && $BIN $ARGS"
  e=$?
  echo "[exit=$e] $SPEC"
  [ "$e" -eq 0 ] || rc=$e
done
log "fim rc=$rc"
