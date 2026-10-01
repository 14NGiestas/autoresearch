#!/usr/bin/env bash
#SBATCH -p debug
#SBATCH -c 8
#SBATCH -J attn_l1_ds_ref
#SBATCH -o /home/pauli/autoresearch/gpu/attn_l1_ds_ref.slurm.log
# gpu/attn_l1_ds_ref.sbatch -- submit the double precision dS reference.
# The default build matches fpm test. The second build matches training.
set -eu
cd /home/pauli/autoresearch
nix develop .#rocm --command bash -c '
  set -eu
  bash gpu/run_attn_l1_ds_ref.sh
  EXTRA_FLAGS="-march=native -ffast-math" LOG_SUFFIX=_fastmath \
    bash gpu/run_attn_l1_ds_ref.sh
'
