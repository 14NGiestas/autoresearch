#!/bin/bash
#SBATCH -J l1p_k8
#SBATCH -c 8
#SBATCH -t 08:00:00
#SBATCH -o /home/pauli/autoresearch/logs/l1p_k8_%j.log
# jobs/l1p_k8_wc.sbatch -- o K=8 perde por composicao, ou por orcamento?
#
# A PERGUNTA DO PAULI. O job 305 mediu K=8 no compute fixo de 7808 passos de
# worker, o que da 976 passos por worker ao K=8 contra os 1952 do K=4. Isso e'
# uma propriedade do ORCAMENTO: no mesmo wall-clock o K=8 treina metade e tem
# metade das rodadas. Se a inversao do imposto for so' isso, a curva tem de ser
# lida por PASSOS POR WORKER e nao por compute.
#
# O teste e' manter os passos por worker iguais aos do K=4 e mudar so' o K.
#
#   braco 1 e 2, o par barato: 488 passos por worker (4 rodadas de 122). Mesmo
#           wall-clock, o K=8 com o dobro do compute. Custa 5856 passos e decide
#           a questao estrutural cedo.
#   braco 3, o par caro: 1952 passos por worker (16 rodadas), o mesmo ponto do
#           K=4 medido no job 305. Custa 15616 passos e da' o numero no ponto de
#           operate que a curva usa.
#
# O preflight le o numero de linhas do ficheiro e sai no topo se a janela nao
# couber no pool. Nao e' preciso tilar: o pool reconstruido tem 48854 linhas e a
# janela maior pede 9638.
set -euo pipefail
cd /home/pauli/autoresearch
PY=.venv-numpy/bin/python3
W=/tmp/l1p
mkdir -p "$W/curve"

arm () {   # arm K R tag
  local K=$1 R=$2 tag=$3
  local O=$W/curve/$tag
  echo "=== braco $tag: K=$K R=$R tau=122, $((R*122)) passos por worker  $(date '+%H:%M:%S')"
  $PY scripts/fedavg_rounds.py --k "$K" --tau 122 --rounds "$R" \
      --init "$W/init" --rows "$W/rows.npy" --holdout "$W/rows_holdout.npy" \
      --nfull 7812 --preflight-only --out "$O"
  $PY scripts/fedavg_rounds.py --k "$K" --tau 122 --rounds "$R" \
      --init "$W/init" --rows "$W/rows.npy" --holdout "$W/rows_holdout.npy" \
      --nfull 7812 --reset-moments --outer nesterov --outer-lr 0.7 \
      --outer-mom 0.9 --out "$O" > "$O.log" 2>&1
  echo "  $tag feito $(date '+%H:%M:%S'): $(grep -E 'bpb \(holdout\)' "$O.log" | tail -1)"
}

# o par barato primeiro, para a resposta chegar antes do job longo
arm 4 4 k4_s488
arm 8 4 k8_s488
# o par caro, no ponto de operate do job 305
arm 8 16 k8_s1952

echo "=== parede de wall-clock, 488 passos por worker (mesmo pool, mesma corrida)"
for K in 4 8; do
  T=$W/curve/k${K}_s488
  printf "  K=%-3s %s\n" "$K" "$(grep -E 'bpb \(holdout\)' "$T.log" | tail -1)"
done
echo "=== parede de wall-clock, 1952 passos por worker (mesmo pool, mesma corrida)"
for K in 1 2 4 8; do
  T=$W/curve/k${K}_s1952
  printf "  K=%-3s %s\n" "$K" "$(grep -E 'bpb \(holdout\)' "$T.log" 2>/dev/null | tail -1)"
done
echo "fim $(date '+%F %H:%M:%S')"