#!/bin/bash
#SBATCH -J muon01
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH -o /home/pauli/autoresearch/logs/muon01_%j.log
# Muon estreia em campo: mesmos rows/init/steps/LR-Adam do f0, --opt muon.
# Compara direto vs f0 (Adam puro). Hibrido canonico: Muon nas 2D, Adam no resto.
set -u
cd /home/pauli/autoresearch
# Disk gate: a checkpoint run needs room. Stop early when the disk is full.
bin/disk_preflight / || exit 3
BIN=$(ls -t src/build/arch_d96_h6_kv2_l12_v8192_c1024/*/app/train_run | head -1)
echo "muon01 rows=f0 job=${SLURM_JOB_ID} host=$(hostname) $(date '+%F %H:%M:%S')"
echo "bin=$BIN"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 OMP_DYNAMIC=FALSE "$BIN" \
  --weights /tmp/mix/init3m --rows /tmp/mix/rows_f0.npy --out /tmp/mix/w_f_muon \
  --nsteps 7812 --lr 0.0006 --opt muon --muon-lr 0.02 --ntrain 7812 --nval 5 \
  --val_every 1000 --save_every 4000 --keep_last 2 --trn_probe 200 --attn blas \
  --bytes "$HOME/.cache/autoresearch/tok_tables/token_bytes.txt"
echo "fim muon01 $(date '+%H:%M:%S')"
