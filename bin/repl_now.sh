#!/usr/bin/env bash
# bin/repl_now.sh — Interactive REPL on the newest complete training checkpoint.
set -euo pipefail

# --- CHECKPOINT ---
# OUT e' obrigatorio: diretorio de checkpoint (com step_* ou best, ou arch.txt,
# ou model.safetensors) ou um arquivo .safetensors direto. O default ficou em
# /tmp ate' 2026-10, quando /tmp passou a ser tratado como ephemeral.
[ $# -ge 1 ] || { echo "uso: bin/repl_now.sh <OUT> [...]" >&2; exit 2; }
OUT="$1"
shift # Remove o OUT dos argumentos se ele foi passado

# Hiperparâmetros de Amostragem Padrão (Suaves, para evitar loops sem quebrar a sintaxe)
REPL_N="${REPL_N:-128}"
REPL_TEMP="${REPL_TEMP:-0.7}"
REPL_REP="${REPL_REP:-1.05}"     # Penalidade leve para descolar de loops de repetição
REPL_PRES="${REPL_PRES:-0.0}"    # Zerado por padrão para não punir gramática básica
REPL_FREQ="${REPL_FREQ:-0.0}"    # Zerado por padrão
REPL_PWIN="${REPL_PWIN:-64}"
REPL_PLEN="${REPL_PLEN:-0.5}"
REPL_NBLOCK="${REPL_NBLOCK:-0}"  # Desativado por padrão (mude para 3 se quiser testar)

# Configurações de Threads (Recupera dos cores físicos se não definido)
REPL_OMP="${REPL_OMP:-4}"

# --- BUSCA E VALIDAÇÃO DO CHECKPOINT ---
CKPT=""
CLEANUP_DIR=""
trap 'err=$?; [ -n "$CLEANUP_DIR" ] && rm -rf "$CLEANUP_DIR"; exit $err' EXIT

# Caso 1: Recebeu um arquivo .safetensors direto
if [ -f "$OUT" ] && [[ "$OUT" == *.safetensors ]]; then
    CLEANUP_DIR=$(mktemp -d -t repl_st_XXXXXX)
    ln -s "$(realpath "$OUT")" "$CLEANUP_DIR/model.safetensors"
    CKPT="$CLEANUP_DIR"
fi

# Caso 2: Buscar o step mais recente e completo dentro do diretório
if [ -z "$CKPT" ] && [ -d "$OUT" ]; then
    # Procura em subdiretórios ordenados numericamente (step_*) e no diretório raiz
    while read -r d; do
        [ -d "$d" ] || continue
        tot=$(ls "$d"/*.npy 2>/dev/null | wc -l || true)
        nz=$(find "$d" -maxdepth 1 -name '*.npy' -size +0c 2>/dev/null | wc -l || true)
        has_st=$(find "$d" -maxdepth 1 -name 'model.safetensors' -size +0c 2>/dev/null | wc -l || true)
        
        if ([ "$tot" -gt 0 ] && [ "$nz" -eq "$tot" ]) || [ "$has_st" -gt 0 ]; then
            CKPT="$d" # Substitui até achar o mais novo válido (V-sort)
        fi
    done < <(ls -1d "$OUT"/step_* "$OUT"/best "$OUT" 2>/dev/null | sort -t_ -k2 -V || true)
fi

if [ -z "$CKPT" ] || [ ! -d "$CKPT" ]; then
    echo "[-] Erro: Nenhum checkpoint completo ou válido encontrado em: $OUT" >&2
    exit 1
fi

# --- INFERÊNCIA DA ARQUITETURA ---
d="" h="" kv="" l="" v="" c=""
if [ -f "$CKPT/arch.txt" ]; then
    eval "$(sed -E 's/ *//g' "$CKPT/arch.txt" | grep -E '^[a-z_]+=[0-9]+' | sed 's/d_model/d/; s/n_head/h/; s/n_kv/kv/; s/n_layer/l/; s/vocab/v/; s/ctx/c/')"
elif [ -f "$CKPT/model.safetensors" ]; then
    eval "$(python3 -c "
import struct, json, sys
try:
    with open('$CKPT/model.safetensors', 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        meta = json.loads(f.read(hlen).decode('utf-8')).get('__metadata__', {})
    for k, short in [('d_model','d'), ('n_head','h'), ('n_kv','kv'), ('n_layer','l'), ('vocab','v'), ('ctx','c')]:
        v = meta.get('arch.' + k)
        if v: print(f'{short}={v}')
except Exception:
    sys.exit(0)
" 2>/dev/null || true)"
fi

# Escolha do binário baseado na arquitetura inferida
BIN=""
SPACE_FLAG="--space bpe" # Padrão seguro

if [ -n "${d:-}" ] && [ -n "${h:-}" ]; then
    ARCH_DIR="arch_d${d}_h${h}_kv${kv:-0}_l${l:-0}_v${v:-0}_c${c:-0}"
    BIN=$(ls -t "src/build/$ARCH_DIR"/*/app/repl 2>/dev/null | head -1 || true)
    [ "${v:-0}" -eq 8192 ] && SPACE_FLAG="--space bpe"
    [ "${v:-0}" -ne 8192 ] && [ -n "${v:-}" ] && SPACE_FLAG="--space byte"
fi

if [ -z "$BIN" ]; then
    BIN=$(ls -t src/build/live/*/app/repl 2>/dev/null | head -1 || true)
fi

if [ -z "$BIN" ] || [ ! -x "$BIN" ]; then
    echo "[-] Erro: Executável 'repl' não encontrado para o checkpoint $CKPT" >&2
    exit 1
fi

# --- EXECUÇÃO DO REPL ---
export OMP_NUM_THREADS="$REPL_OMP"
export OPENBLAS_NUM_THREADS="$REPL_OMP"
export OMP_DYNAMIC=FALSE

echo "[+] Executando REPL..." >&2
echo "    Checkpoint:  $CKPT" >&2
echo "    Binário:     $BIN" >&2
echo "    Config:      $SPACE_FLAG | Threads: $REPL_OMP" >&2
echo "    Amostragem:  temp=$REPL_TEMP, rep=$REPL_REP, nblock=$REPL_NBLOCK, max_tokens=$REPL_N" >&2
echo "--------------------------------------------------------" >&2

# Mescla os parâmetros padrão com quaisquer flags extras passadas por você via CLI ($@)
exec "$BIN" \
    --tables "$HOME/.cache/autoresearch/tok_tables" \
    --weights "$CKPT" \
    $SPACE_FLAG \
    --n "$REPL_N" \
    --temp "$REPL_TEMP" \
    --pres "$REPL_PRES" \
    --freq "$REPL_FREQ" \
    --rep "$REPL_REP" \
    --pwin "$REPL_PWIN" \
    --plen "$REPL_PLEN" \
    --nblock "$REPL_NBLOCK" \
    --stream T \
    --pchunk 64 \
    --stats T \
    "$@"

