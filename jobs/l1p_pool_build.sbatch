#!/bin/bash
#SBATCH -J l1p_pool
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -o /home/pauli/autoresearch/logs/l1p_pool_%j.log
# jobs/l1p_pool_build.sbatch -- rebuild a prose pool and a d96 init.
#
# The recorded composition pool (/tmp/mix/rows_f0.npy) and its init are gone
# from /tmp. The Machado corpus is fetchable and scripted, so this job builds a
# fresh pool in the same contract. Every step is chained with &&.
#
#   1. fetch the 71 Machado books and convert them with pdftotext
#   2. clean the text with the repository cleaner
#   3. tokenize with the repository BPE encoder into (N, 1025) rows
#   4. build the d96 init, seed 7, the same arch as the recorded runs
#   5. smoke: 30 steps, to time one step and to show the loss falls
set -euo pipefail
cd /home/pauli/autoresearch
PY=.venv-numpy/bin/python3
W=/tmp/l1p
mkdir -p "$W"
echo "start $(date '+%F %H:%M:%S')"

# 1. fetch + pdftotext (the script writes manifest.tsv with sha256 per book)
if [ ! -d /tmp/mec_machado/txt ] || [ -z "$(ls -A /tmp/mec_machado/txt 2>/dev/null)" ]; then
  $PY scripts/fetch_mec_machado.py /tmp/mec_machado
fi
ls /tmp/mec_machado/txt | wc -l

# 2. clean (PG is absent, so the cleaner runs on MEC alone)
$PY scripts/prepare_prose.py /tmp/prose > "$W/prepare.log" 2>&1
tail -5 "$W/prepare.log"

# 3. pool: BPE rows, train body + reserved holdout
$PY scripts/pool_from_text.py \
  --jsonl /tmp/prose/prose_train.jsonl \
  --out "$W/rows.npy" --holdout-out "$W/rows_holdout.npy" \
  --holdout 100 --T 1024

# 4. init
$PY scripts/make_init.py --out "$W/init" --d 96 --heads 6 --kv 2 --layers 12 \
  --vocab 8192 --ctx 1024 --seed 7 \
  --template-file /home/pauli/autoresearch/dev/st/smoke/template.txt

# 5. smoke: 30 steps on the new pool
TRAIN=src/build/arch_d96_h6_kv2_l12_v8192_c1024/gfortran_9C1290404010ADEE/app/train_run
/usr/bin/time -f "smoke wall_s=%e" $TRAIN --weights "$W/init" --rows "$W/rows.npy" \
  --out "$W/smoke" --nsteps 30 --lr 6e-4 --ntrain 7812 --start_row 0 \
  --nval 1 --val_every 9999999 --trn_probe 1 --save_every 30 --attn blas \
  --bytes "$HOME/.cache/autoresearch/tok_tables/token_bytes.txt" \
  > "$W/smoke.log" 2>&1
tail -8 "$W/smoke.log"
echo "done $(date '+%F %H:%M:%S')"
