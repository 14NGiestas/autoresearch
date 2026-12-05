#!/usr/bin/env bash
#SBATCH -p debug
#SBATCH -c 8
#SBATCH -J gate_full_copy
#SBATCH -o /home/pauli/autoresearch/gpu/gate_full_copy.slurm.log
# gpu/gate_full_copy.sbatch -- fresh full test suite in a scratch copy.
#
# The real src/app/repl.f90 does not compile: the repl split into src/lib/repl
# left two definitions of sp. That file belongs to another agent. This job
# copies src to scratch, drops app/ from the copy, and runs the whole test
# suite there. The library and every test are the real sources. The build dir
# is scratch, so src/build stays untouched.
set -u
cd /home/pauli/autoresearch
rm -rf gpu/fpm_copy
mkdir -p gpu/fpm_copy
cp -r src gpu/fpm_copy/src
rm -rf gpu/fpm_copy/src/app
ln -sfn /home/pauli/autoresearch/energy-fortran gpu/fpm_copy/energy-fortran
# test_st_ckpt calls ../.venv-numpy and scripts/st_read.py. Both live at the
# real repo root, so point the copy at them. Missing files are only skips.
ln -sfn /home/pauli/autoresearch/.venv-numpy gpu/fpm_copy/.venv-numpy
ln -sfn /home/pauli/autoresearch/.venv-numpy gpu/fpm_copy/src/.venv-numpy
ln -sfn /home/pauli/autoresearch/scripts gpu/fpm_copy/scripts
ln -sfn /home/pauli/autoresearch/scripts gpu/fpm_copy/src/scripts
nix develop .#cpu-only --command bash -c \
  'cd gpu/fpm_copy/src && fortran-fpm test --build-dir /home/pauli/autoresearch/gpu/fpm_copy/build' \
  > gpu/gate_full_copy.log 2>&1
echo "full copy suite exit=$?"
echo "--- failures ---"
grep -nE "FAIL|===0 failures ===|failures ===" gpu/gate_full_copy.log | tail -20
echo "--- L1 gate number ---"
grep -nE "bwd blas - bwd naive|cross-check saltado|=== test_attn_bwd" gpu/gate_full_copy.log
echo "--- last lines ---"
tail -3 gpu/gate_full_copy.log
