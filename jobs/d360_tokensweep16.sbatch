#!/bin/bash
#SBATCH -J d360tok16
#SBATCH -c 8
#SBATCH -t 10:00:00
#SBATCH -o /home/pauli/autoresearch/logs/d360tok16_%j.log
# d360 hd36, MESMA quantidade de tokens que o sweep anterior, sem repeticao.
#
# O sweep anterior deu 1,98375 com 8 epocas de um pool tiled 8x, ou seja 64,3M
# tokens vistos mas so' 8,0M distintos. Este run ve' os mesmos 64,3M tokens com
# muito mais corpus distinto: o pool reconstruido tem 48854 linhas e 6,3 epocas
# cabem nelas, mas o driver comeca em start_row e avanca 122 por rodada, por isso
# 8 epocas de 7812 linhas e' o que cabe sem passar do fim.
#
# A comparacao e' de igual para igual em tokens:
#   A) tiled 8x    -> 64,3M tokens,  8,0M distintos -> 1,98375 (medido, 8 epocas)
#   B) pool limpo  -> 48,0M tokens, 48,0M distintos -> este run (6 epocas)
# Se (B) der 1,98 ou melhor, o ganho das epocas era learning. Se der pior, era
# repeticao, e o limite da bancada sao os DADOS, nao o compute.
set -u
D=/tmp/d360_sweep16
cd /home/pauli/autoresearch || exit 1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 OMP_DYNAMIC=FALSE
mkdir -p "$D"

FREE=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
echo "disco: ${FREE}G livres (minimo 40)"
[ "$FREE" -ge 40 ] || { echo "PREFLIGHT FALHOU: so' ${FREE}G e o run grava perto de 100 GB"; exit 3; }

# O --nfull e' a REGIAO LOGICA de treino, e o que mantem a comparacao com os runs
# registados: 7812. O POOL e' que tem de cobrir a janela federated, que com K=4 e
# R=96 rodadas da 60442 linhas. Encher o --nfull com o tamanho do pool engole o
# slice e faz a janela sair do fim: e' o que o preflight do driver dizia, e eu li-o
# mal. Por isso usa-se o tile8, que tem 62496 linhas e ja' cobre a janela.
SRC=/tmp/d360_sweep/data/rows_f0_tile8.npy
NFULL_LOGICO=7812
HLD=/tmp/l1p/rows_holdout.npy
for F in "$SRC" "$HLD"; do
  [ -f "$F" ] || { echo "PREFLIGHT FALHOU: falta $F"; exit 3; }
done

# O nfull le-se do ficheiro. Um valor escrito a mao ao lado custou sete jobs hoje.
NFULL=$(uv run scripts/tile_rows.py --count-only "$SRC" 2>/dev/null || echo 0)
[ "$NFULL" -gt 0 ] || { echo "PREFLIGHT FALHOU: nao consegui ler o numero de linhas"; exit 3; }
ROUNDS=96                       # 6 epocas x 16 rodadas
R_ROUNDS=$ROUNDS
NEED=$((6 * 7812))            # a regiao logica: 6 epocas
JANELA=$((R_ROUNDS * 122))    # o que a janela federated precisa do pool
[ "$NFULL" -ge "$JANELA" ] || {
  echo "PREFLIGHT FALHOU: a janela precisa de $JANELA linhas e o pool da $NFULL"
  echo "tila o pool com tile_rows.py ate cobrir $JANELA"
  exit 3; }
echo "pool: $NFULL linhas, janela federated precisa de $JANELA, nfull logico $NFULL_LOGICO"
[ "$NFULL" -ge "$NEED" ] || {
  echo "PREFLIGHT FALHOU: o pool tem $NFULL linhas e 8 epocas precisam de $NEED."
  echo "com $NFULL linhas cabem $((NFULL / 7812)) epocas. Baixa o --rounds de 128."
  exit 3; }
echo "pool: $NFULL linhas ($((NFULL * 1024 / 1000000))M tokens), 8 epocas = $NEED linhas"

BD="$D/bd/arch_d360_h10_kv2_l12_v8192_c1024"
bin/job_env 360 10 2 12 8192 1024 "$BD" "pick:scripts/fedavg_rounds.py" || exit 2
. "$BD/job_env.sh"
echo "binario: $TRAIN_RUN  fonte: $SRC_HASH"
echo "inicio $(date '+%F %H:%M:%S')"

# 96 rodadas = 16 rodadas por epoca x 6 epocas. Com o pool limpo o start_row
# avanca 4 x 122 por rodada, e a fatia mais alta comeca em 124992, que cabe.
uv run scripts/fedavg_rounds.py \
    --regime federated --k 4 --tau 122 --rounds "$ROUNDS" \
    --init /tmp/d360_sweep/init_d360h10 --rows "$SRC" --holdout "$HLD" \
    --nfull "$NFULL_LOGICO" \
    --reset-moments --outer nesterov --outer-lr 0.7 \
    --build-dir "$D/bd" --out "$D/out" \
    || { echo "FALHOU o driver (rc=$?)"; exit 4; }

echo "=== a curva de 8 epocas, sem tiling:"
uv run --no-project python - "$D/out/history.json" <<'PY'
import json, sys
h = json.load(open(sys.argv[1]))["history"]
prev = None
for p in h:
    r = p["round"]
    if (r + 1) % 16 == 0:
        e = (r + 1) // 16
        d = "" if prev is None else "  %+.5f" % (p["bpb"] - prev)
        print("  epoca %2d  %6.1fM tokens  bpb %.5f%s" % (e, e * 7812 * 1024 / 1e6, p["bpb"], d))
        prev = p["bpb"]
print()
print("  comparar com o sweep tiled: 8 epocas, 64,3M tokens, bpb 1,98375")
PY
echo "fim $(date '+%F %H:%M:%S')"
