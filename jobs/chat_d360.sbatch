#!/bin/bash
#SBATCH -J chat
#SBATCH -c 8
#SBATCH -t 00:20:00
#SBATCH -o /home/pauli/autoresearch/logs/chat_%j.log
# O primeiro chatbot: o d360 hd36 com um template de sistema.
#
# Nao e' para impressionar. E' para ver o que o modelo sabe dizer com 1,80 bits
# por byte, em vez de supor a partir do numero. Um bpb diz a perplexidade media;
# nao diz se o modelo responde a uma pergunta.
set -u
cd /home/pauli/autoresearch || exit 1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 OMP_DYNAMIC=FALSE
D=/tmp/chat_d360
BD="$D/bd/arch_d360_h6_kv2_l12_v8192_c1024"
mkdir -p "$D"
bin/job_env 360 6 2 12 8192 1024 "$BD" "repl:src/app/repl.f90" || exit 2
. "$BD/job_env.sh"
echo "binario: $APP_repl  fonte: $SRC_HASH"
echo " pesos: /tmp/w_m25b/best"
# O --template e' o formato com {prompt}, e o prompt entra pelo STDIN, linha a
# linha. Na primeira tentativa mandei o prompt dentro do proprio template, o
# {prompt} ficou vazio e o repl leu nada e saiu com 'bye'. O erro foi meu e o
# sintoma engana: parece que o modelo nao sabe, quando o modelo nunca recebeu nada.

# O repl le do STDIN com read(*,'(A)') e uma linha vazia acaba a sessao. Duas
# tentativas falharam por isto: o sbatch nao da stdin, e o here-document dentro do
# job tambem nao chegou. Fora do Slurm, com echo prompt | repl, funciona. Logo o
# caminho e' um pipe, e nao um here-document.
printf 'utilizador: {prompt}\nassistente:' > "$D/tmpl.txt"
falar () {
  local TEMP=$1 TOPP=$2 N=$3
  echo "=== temp $TEMP, topp $TOPP, $N tokens"
  echo 'utilizador: Escreve um paragrafo curto sobre o mar.' | \
  "$APP_repl" --tables /home/pauli/.cache/autoresearch/tok_tables \
    --weights /tmp/w_m25b/best --n "$N" --temp "$TEMP" --topp "$TOPP" --seed 1 \
    --template "$D/tmpl.txt" --stream T 2>&1 | tail -22
}
falar 0.7 0.9 120
falar 0.0 1.0 100
echo "fim $(date '+%F %H:%M:%S')"
