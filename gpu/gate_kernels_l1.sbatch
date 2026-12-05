#!/usr/bin/env bash
#SBATCH -p debug
#SBATCH -c 8
#SBATCH -J gate_kernels_l1
#SBATCH -o /home/pauli/autoresearch/gpu/gate_kernels_l1.slurm.log
# gpu/gate_kernels_l1.sbatch -- run only the kernel gate test.
#
# The full suite needs app/repl.f90 to compile. Another agent is refactoring the
# repl into src/lib/repl, and that app does not build right now. This job builds
# only the test_kernels target, which holds the L1 cross-check. The library is
# unaffected by the repl split. The build dir is scratch, so src/build stays.
set -u
cd /home/pauli/autoresearch
nix develop .#cpu-only --command bash -c \
  'cd src && fortran-fpm test --target test_kernels --build-dir /home/pauli/autoresearch/gpu/build_fpm_kernels' \
  > gpu/gate_kernels_l1.log 2>&1
echo "test_kernels exit=$?"
echo "--- L1 lines ---"
grep -nE "bwd blas - bwd naive|cross-check saltado|=== test_attn_bwd" gpu/gate_kernels_l1.log
echo "--- last lines ---"
tail -3 gpu/gate_kernels_l1.log
