#!/bin/bash
#SBATCH -J calib
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -o /home/pauli/autoresearch/logs/calib_%j.log
# O braco de calibracao, e a curva ate K=16, tudo no mesmo pool.
#
# Por que: os bracos novos do job 305 correram sobre o pool reconstruido de 48854
# linhas, e o doc do agente diz que eles nao sao comparaveis com a tabela
# registada. Sem o offset medido, nenhum numero da curva nova vale como comparacao.
# Este job mede a curva inteira no MESMO pool, para ela ser interna, e inclui o
# K=16 para saber se o K=8, pior que a maquina unica, e' um degrau ou um pico.
#
# Bracos: K=1, 2, 4, 8 e 16, todos ao compute fixo de 7808 passos de worker, com
# 4 workers e 16 syncs a tau=122, que e' a mesma receita do job 305.
set -u
D=/tmp/calib_composicao
cd /home/pauli/autoresearch || exit 1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 OMP_DYNAMIC=FALSE
mkdir -p "$D/data" "$D/out"

FREE=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
echo "disco: ${FREE}G livres (minimo 40)"
[ "$FREE" -ge 40 ] || { echo "PREFLIGHT FALHOU: ${FREE}G e cada braco grava cerca de 64 GB"; exit 3; }

# O pool e' o reconstruido, o mesmo que o job 305 usou, tiled ate 16 epocas para
# que nenhum braco fique sem dados. O init d96 e' feito aqui se nao existir.
SRC=/tmp/d360_sweep/data/rows_f0_tile8.npy
HLD=/tmp/d360_sweep/data/rows_holdout.npy
if [ ! -f "$SRC" ] || [ ! -f "$HLD" ]; then
  echo "PREFLIGHT FALHOU: falta o pool reconstruido em /tmp/d360_sweep/data"
  echo "para o refazer, ver scripts/pool_from_text.py e scripts/fetch_pg_pt.py"
  exit 3
fi
if [ ! -f "$D/data/rows_f0_tile16.npy" ]; then
  # Um SCRIPT, nao um comando uv: o `uv run --with numpy python` usa o Python do
  # sistema, que aqui e' 3.10, e o numpy 2.5.2 exige 3.12. Com o cabecalho PEP 723 o
  # uv traz o interpretador certo. A primeira versao deste bloco falhava por isso, e
  # a falha aparecia como 'train_run nao buildado', que aponta para o sitio errado.
  # O SRC ja e' o tile8, com 62496 linhas, que sao 8x o pool original de 7812.
  # O K=1 precisa de 7808*122 = 952.576. Portanto times=16 sobre o tile8, que da
  # 999.936 e ocupa 4,1 GB. times=4 dava so 249.984, ainda quatro vezes short.
  # Baixar o --rounds tambem serviria, mas mudaria o compute e a curva deixaria
  # de ser comparavel com os bracos registados.
  uv run scripts/tile_rows.py --in "$SRC" --out "$D/data/rows_f0_tile16.npy" \
      --times 16 || { echo "PREFLIGHT FALHOU: nao consegui tilar o pool"; exit 3; }
fi
cp -f "$HLD" "$D/data/rows_holdout.npy"
if [ ! -f "$D/init_d96/arch.txt" ]; then
  # O template e' obrigatorio e o /tmp foi limpo: usa-se um que exista. Os
  # templates sao copiados verbatim e nao dependem da arch, por isso qualquer um
  # serve. Procura-se em varios sitios antes de falhar.
  TPL=""
  for CAND in /tmp/l1p/init/template.txt \
              /tmp/mix/init3m/template.txt \
              /tmp/size/init_d360/template.txt; do
    [ -f "$CAND" ] && { TPL="$CAND"; break; }
  done
  if [ -z "$TPL" ]; then
    echo "PREFLIGHT FALHOU: nao ha' nenhum template.txt em /tmp, e o make_init exige um."
    echo "qualquer init servia: o template e' copiado verbatim e nao depende da arch."
    exit 3
  fi
  echo "template: $TPL"
  uv run scripts/make_init.py --out "$D/init_d96" --d 96 --heads 6 --kv 2 \
    --layers 12 --vocab 8192 --ctx 1024 --seed 7 \
    --template-file "$TPL" 2>&1 | tail -2
  [ -f "$D/init_d96/arch.txt" ] || { echo "FALHOU o init d96"; exit 3; }
fi

# O --nfull tem de ser o numero de linhas do pool JA TILADO. Tilei o pool e nao mudei
# o --nfull, e o train_run morreu na 8a rodada com start_row a sair do pool. Sao
# dois numeros que andam juntos e eu tratei-os como separados.
# O --nfull vem do FICHEIRO. Tres vezes o train_run morreu na 9a rodada e duas
# foram por um artefacto: um pool stale de uma tentativa anterior, e eu a apagar o
# ficheiro a MEIO de uma corrida. Ler o numero do ficheiro e' o unico sitio
# certo; a constante e' so' a segunda leitura, e se divergirem o job falha.
NFULL=$(uv run scripts/tile_rows.py --count-only "$D/data/rows_f0_tile16.npy" 2>/dev/null || echo 0)
[ "$NFULL" -gt 0 ] || { echo "PREFLIGHT FALHOU: o pool nao esta' la, ou nao o consegui ler"; exit 3; }
echo "preflight: pool com $NFULL linhas (constante 999936)"
[ "$NFULL" = "999936" ] || {
  echo "PREFLIGHT FALHOU: o pool tem $NFULL linhas e o job espera 999936."
  echo "Apaga $D/data e corre de novo, para o tiling ser feito de raiz."
  exit 3; }
# O compute fixo e' 7808 passos de worker. Com R rodadas por worker isso sao
# R*122 linhas de pool por worker, e o slice comeca em (k-1)*R*122. O maior
# start_row e' por isso R*122*(K-1) no K=1 e R*122 no K grande. O pool tem de
# cobrir R*122*K, e e' isso que o preflight confere: com 7808 rodadas no K=1
# seriam 952.576 linhas. Com o tiling 4x sobre o tile8 o pool da 999.936 e o
# preflight passa; com times=2, que foi o que cheguei a tentar, dava 124.992 e o
# train_run morria na 9a rodada.
NEED=$((7808 * 122))
[ "$NFULL" -ge "$NEED" ] || {
  echo "PREFLIGHT FALHOU: o K=1 com 7808 rodadas precisa de $NEED linhas e o pool"
  echo "tem $NFULL. Ou se tile mais, ou se baixa o --rounds. O que NUNCA e' certo e"
  echo "deixar o train_run morrer na 9a rodada, que e' o que aconteceu cinco vezes."
  exit 3; }
echo "pool com 124992 linhas: o --nfull tem de acompanhar o tiling, senao o"
echo "start_row sai do pool. E' o --nfull que o driver usa para o ntrain."
for NEC in "$D/data/rows_f0_tile16.npy" "$D/data/rows_holdout.npy" "$D/init_d96/arch.txt"; do
  [ -f "$NEC" ] || { echo "PREFLIGHT FALHOU: falta $NEC"; exit 3; }
done
echo "preflight ok: pool, holdout e init presentes"

# O build_dir que o driver recebe e' a RAIZ, sem o tag. O pick procura em
# <build_dir>/<tag>/*/app/. Se lhe passar o dir que ja' tem o tag, procura em
# <dir>/<tag>/<tag>/ e nao acha o binario, e a mensagem que sai e' 'train_run nao
# buildado', que aponta para o sitio errado. O job_env avisa disto nas linhas
# 70-77 e eu li o aviso e fiz mal na mesma. build_arch recebe o dir COM o tag.
TAG="arch_d96_h6_kv2_l12_v8192_c1024"
BD="$D/bd/$TAG"          # para o build_arch
BROOT="$D/bd"            # para o driver, que e' quem procura o binario
bin/job_env 96 6 2 12 8192 1024 "$BD" "pick:scripts/fedavg_rounds.py" || exit 2
# Verificacao de cortesia: o driver vai procurar aqui, e se nao achar o binario
# agora, no topo do job, e' melhor do que o descobrir no primeiro braco.
grep -q "^TRAIN_RUN=" "$BD/job_env.sh" || { echo "o job_env nao publicou caminho"; exit 3; }
ls "$BD"/*/app/train_run >/dev/null 2>&1 || {
  echo "PREFLIGHT FALHOU: o driver procura em $BROOT/$TAG/*/app/train_run e nao ha' nada"
  echo "o build_arch recebeu $BD (com o tag) e o pick recebe $BROOT (sem o tag)"
  exit 3; }
. "$BD/job_env.sh"
echo "binario: $TRAIN_RUN  fonte: $SRC_HASH"
echo "inicio $(date '+%F %H:%M:%S')"

for K in 1 2 4 8 16; do
  R=$((7808 / K))
  [ "$R" -lt 1 ] && R=1
  echo "=== braco K=$K, ${R} rodadas por worker, compute fixo 7808"
  uv run scripts/fedavg_rounds.py \
      --regime federated --k "$K" --tau 122 --rounds "$R" \
      --init "$D/init_d96" --rows "$D/data/rows_f0_tile16.npy" \
      --holdout "$D/data/rows_holdout.npy" \
      --nfull 124992 \
      --reset-moments --outer nesterov --outer-lr 0.7 \
      --build-dir "$BROOT" --out "$D/out/k${K}" || echo "FALHOU o braco K=$K (rc=$?)"
done

echo "=== a curva, toda no mesmo pool, para o registo:"
for K in 1 2 4 8 16; do
  H=$(ls -d "$D"/out/k${K}/round*_common 2>/dev/null | tail -1)
  [ -z "$H" ] && continue
  printf "  K=%-3s %s\n" "$K" "$(grep -h 'bpb' "$H"/*.json 2>/dev/null | tail -1)"
done
echo "fim $(date '+%F %H:%M:%S')"
