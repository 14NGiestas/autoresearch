#!/usr/bin/env bash
#SBATCH -p debug
#SBATCH -c 8
#SBATCH -J fpm_test_l1ref
#SBATCH -o /home/pauli/autoresearch/gpu/fpm_test.slurm.log
# gpu/fpm_test.sbatch -- run the repository gate, the same way docs recommend.
# The build dir is scratch owned by this task, so src/build stays untouched.
set -u
cd /home/pauli/autoresearch
nix develop .#cpu-only --command bash -c 'cd src && fortran-fpm test --build-dir /home/pauli/autoresearch/gpu/build_fpm_test' > gpu/fpm_test.log 2>&1
echo "fpm test exit=$?"
tail -3 gpu/fpm_test.log
