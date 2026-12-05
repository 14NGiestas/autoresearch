#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy==2.5.2",
# ]
# ///
"""fedavg_rounds.py — local SGD com tau FINITO: o experimento que decide a meta.

O grid de composicao mediu tau=infinito (uma unica media no fim): imposto de
+0.38 bpb a K=4, dos quais so +0.057 vem da media e +0.326 de cada shard ter
visto 1/K dos dados. tau=infinito e o PIOR caso da teoria de local SGD. Aqui os
workers se fundem a cada tau passos e continuam: a cada rodada cada worker herda
implicitamente o que os outros viram, que e o mecanismo pelo qual data-parallel
SGD funciona.

Orcamento (K workers, R rodadas, tau passos por rodada):
  * passos por worker  = R*tau          -> e o WALL-CLOCK do experimento
  * passos totais      = K*R*tau        -> e o COMPUTE TOTAL
  * baseline justo     = run unico com K*R*tau passos (mesmo compute, K x mais
    wall-clock). E esse o numero que a meta "16 anos -> 6 meses" quer igualar.

Imposto: C = bpb(fedavg) - bpb(run unico com K*R*tau passos).
Controle: mesmo K, tau = R*tau (uma rodada so) = tau=infinito, ja medido.

Uso:
  scripts/fedavg_rounds.py --k 4 --tau 488 --rounds 4 --lr 6e-4 \
      --init ~/.cache/autoresearch/mix/init3m --rows ~/.cache/autoresearch/mix/rows_f0.npy \
      --out ~/.cache/autoresearch/fed/p488 [--anneal] [--eval-holdout ~/.cache/autoresearch/mix/rows_holdout.npy]
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NFULL = 7812
SKIP = ("muon_",)


def sh(cmd, log, env=None):
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True,
                       env=env or dict(os.environ))


def pick(app, ref, build_dir=None):
    """binario do build cuja arch casa com o arch.txt da referencia.

    Sem build_dir, o comportamento historico fica: procura em src/build e pega o
    mais NOVO por mtime. Isso e' uma escolha, nao um lookup -- e a mesma classe do
    glob com tail -1 que quebrou o job 155. Com --build-dir (um dir dedicado),
    mais de um match e' ERRO, porque um dir dedicado tem UMA configuracao.
    """
    kv = {}
    with open(os.path.join(ref, "arch.txt")) as fh:
        for line in fh:
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip().split()[0]
    tag = "arch_d{}_h{}_kv{}_l{}_v{}_c{}".format(
        kv["d_model"], kv["n_head"], kv["n_kv"], kv["n_layer"], kv["vocab"], kv["ctx"])
    root = build_dir or os.path.join(REPO, "src", "build")
    c = sorted(glob.glob(os.path.join(root, tag, "*", "app", app)),
               key=os.path.getmtime)
    if not c:
        sys.exit(f"{app} nao buildado para {tag} em {root}")
    if build_dir and len(c) > 1:
        sys.exit("AMBIGUO: %d binarios de %s para %s em %s:\n  %s"
                 % (len(c), app, tag, root, "\n  ".join(c)))
    return c[-1]


RESET_MOMENTS = False      # --reset-moments: descarta o estado do Adam na media
CARRY_OUTER_STATE = False  # --carry-outer-state: leva o estado medio para o passo do outer
CARRY_PER_WORKER = False   # --carry-per-worker: cada worker guarda os SEUS momentos (sem mediar)


def avg_dirs(dirs, out, include_opt=True):
    """Media elemento a elemento, incluindo os momentos do Adam.

    A media dos momentos e o que permite retomar o treino sem reiniciar a
    dinamica do otimizador (sem isso cada rodada comeca com passos grandes).
    """
    os.makedirs(out, exist_ok=True)
    import ckio

    # Pesos nos dois formatos (st | npy legado) + momentos, que sao .npy em ambos.
    # `include_opt=False` mantem a semantica antiga: tira so o adam_ (muon_ entra).
    W = {f: v.astype(np.float64) for f, v in ckio.load_ckpt_dir(dirs[0]).items()}
    S = {f: v.astype(np.float64) for f, v in ckio.load_state(dirs[0]).items()}
    if not include_opt:
        S = {f: v for f, v in S.items() if not f.startswith("adam_")}
    for d in dirs[1:]:
        wd = ckio.load_ckpt_dir(d)
        sd = ckio.load_state(d)
        for f in W:
            W[f] += np.asarray(wd[f], dtype=np.float64)
        for f in S:
            S[f] += np.asarray(sd[f], dtype=np.float64)
    n = len(dirs)
    W = {f: (v / n).astype(np.float32) for f, v in W.items()}
    S = {f: (v / n).astype(np.float32) for f, v in S.items()}
    ckio.save_ckpt_dir(out, W, state=None if RESET_MOMENTS else S, like=dirs[0],
                       op="fedavg/avg_dirs",
                       extra_meta={"op": "fedavg", "K": n,
                                   "dirs": ",".join(os.path.basename(d) for d in dirs)})
    return len(W) + len(S)


def per_worker_seeds(avg_dir, workers, prefix):
    """Pesos MEDIADOS + os momentos do PROPRIO worker k (sem media).

    Isola 'mediar os momentos' (armadilha A/C) de 'carregar os momentos' (armadilha D):
    os pesos continuam sendo a media, mas o estado do Adam nunca passa pelo
    servidor. Cada rank recebe de volta o estado com que ele terminou a rodada.
    """
    import ckio
    W = {f: np.asarray(v) for f, v in ckio.load_ckpt_dir(avg_dir).items()}
    outs = []
    for k, wsrc in enumerate(workers):
        st = ckio.load_state(wsrc)
        if not st:
            sys.exit(f"carry-per-worker: {wsrc} sem estado de otimizador")
        od = f"{prefix}{k}"
        shutil.rmtree(od, ignore_errors=True)
        ckio.save_ckpt_dir(od, W, state=st, like=avg_dir, op="carry-per-worker",
                           extra_meta={"op": "per-worker-moments", "rank": k})
        outs.append(od)
    return outs


def outer_step(prev, avg, u, lr, mu):
    """Um passo do otimizador externo (Nesterov) do DiLoCo.

    prev: theta do outer antes dos passos locais; avg: media dos workers;
    u: buffer de momento (persistido entre rodadas).
    """
    out, unew = {}, {}
    for k in avg:
        g = prev[k].astype("float64") - avg[k].astype("float64")
        unew[k] = mu * u.get(k, 0.0) + g
        out[k] = (prev[k].astype("float64") - lr * (g + mu * unew[k])).astype("float32")
    return out, unew


def pool_count(path):
    """Number of rows in the rows file, read from the file itself.

    The .npy case reads the shape with a memory map, so a 4 GB tiled pool costs
    nothing. The text case counts lines. This is the only trustworthy place to
    learn how many rows the trainer will see: a hand-written constant next to
    the job goes stale and misleads. script/tile_rows.py --count-only does the
    same for a .npy.
    """
    if path.endswith(".npy"):
        return int(np.load(path, mmap_mode="r").shape[0])
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def bpb_of(evfile, rows):
    tb = np.array([int(x) for x in open(os.path.expanduser(
        "~/.cache/autoresearch/tok_tables/token_bytes.txt"))])
    nll = byt = 0.0
    i = 0
    for line in open(evfile, encoding="utf-8", errors="replace"):
        s = line.strip()
        if not s or s[0] not in "0123456789-":
            continue
        ns = np.fromstring(s, sep=" ")
        r = rows[i]
        i += 1
        L = min(len(ns), len(r) - 1)
        t = tb[r[1:L + 1]]
        m = t > 0
        nll += ns[:L][m].sum()
        byt += t[m].sum()
    return nll / byt / math.log(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tau", type=int, default=488)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--init", default=os.path.expanduser("~/.cache/autoresearch/mix/init3m"))
    ap.add_argument("--rows", default=os.path.expanduser("~/.cache/autoresearch/mix/rows_f0.npy"))
    ap.add_argument("--holdout", default=os.path.expanduser("~/.cache/autoresearch/mix/rows_holdout.npy"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--build-dir", default=None,
                    help="dir dos binarios (default src/build, o historico). Com "
                         "um dir dedicado, mais de um match e' ERRO.")
    ap.add_argument("--anneal", action="store_true")
    ap.add_argument("--reset-moments", action="store_true",
                    help="descarta o estado do Adam na media (isola warm-restart do efeito do outer)")
    ap.add_argument("--carry-outer-state", action="store_true",
                    help="no caminho --outer, leva o estado MEDIO do Adam para a proxima rodada")
    ap.add_argument("--carry-per-worker", action="store_true",
                    help="cada worker carrega os SEUS momentos (pesos mediados, estado nao)")
    ap.add_argument("--outer", default="none", choices=("none", "nesterov"),
                    help="otimizador EXTERNO sobre os parametros sincronizados (DiLoCo): "
                         "g = theta_outer_prev - theta_avg_inner; u = mu*u + g; "
                         "theta = theta_outer_prev - lr*(g + mu*u)")
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--outer-mom", type=float, default=0.9)
    ap.add_argument("--regime", default="federated",
                    choices=("federated", "parallel", "rotating"),
                    help="federated = fatias disjuntas (FL); parallel = MESMA distribuicao "
                         "com fase/ordem diferente por worker (data-parallel emulado)")
    ap.add_argument("--phase", type=int, default=39,
                    help="deslocamento de start_row entre workers no regime parallel")
    ap.add_argument("--nfull", type=int, default=7812,
                    help="linhas de treino do pool. O default 7812 e' o valor dos "
                         "runs registados; um pool novo pode precisar de outro.")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--threads", type=int, default=8,
                    help="threads de cada worker (OMP/BLAS). O default 8 e' o dos "
                         "runs registados; baixe para dividir a maquina.")
    ap.add_argument("--preflight-only", action="store_true",
                    help="confere a janela e o pool e sai, sem treinar. Serve para "
                         "descobrir o --times do tiling antes de enfileirar.")
    a = ap.parse_args()

    # Disk gate. A run of 16 rounds with 4 workers writes about 64 GB. Stop
    # before the first write when the disk is too full. A truncated checkpoint
    # looks valid and corrupts every later comparison.
    min_free = float(os.environ.get("MIN_FREE_GB", "40"))
    probe = os.path.abspath(a.out)
    while not os.path.exists(probe):
        probe = os.path.dirname(probe) or "/"
    free_g = shutil.disk_usage(probe).free / 2 ** 30
    print(f"disk: {probe} has {free_g:.1f} GB free (min {min_free:g} GB)", flush=True)
    if free_g < min_free:
        sys.exit(f"disk: only {free_g:.1f} GB free in {probe}; need {min_free:g} GB")

    global RESET_MOMENTS, CARRY_OUTER_STATE, CARRY_PER_WORKER
    RESET_MOMENTS = a.reset_moments
    CARRY_OUTER_STATE = a.carry_outer_state
    CARRY_PER_WORKER = a.carry_per_worker
    global NFULL
    NFULL = a.nfull
    train = pick("train_run", a.init, a.build_dir)
    evb = pick("eval_bpb", a.init, a.build_dir)
    hold = np.load(a.holdout, mmap_mode="r")
    os.makedirs(a.out, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads),
               OPENBLAS_NUM_THREADS=str(a.threads), OMP_DYNAMIC="FALSE")
    slice_sz = NFULL // a.k
    pool_rows = pool_count(a.rows)
    if a.regime == "parallel":
        # Data-parallel: todos veem o MESMO pool (7812 linhas, mesma distribuicao),
        # cada worker com fase diferente -> dentro de uma rodada os K lotes sao
        # partes distintas do mesmo stream, que e o que sincronizar sabe agregar.
        # start_row avanca a cada rodada (r*tau): sem isso o worker replaya as
        # MESMAS linhas em todas as rodadas, o que nao e data-parallel nem
        # federado -- e um terceiro experimento (mais epocas no mesmo subconjunto).
        nt_k, st_k = NFULL, lambda k: k * a.phase   # janelas sobrepostas (nao e
        # data-parallel de verdade: com phase pequeno os K workers veem quase as
        # MESMAS linhas, entao o sistema cobre pouco do corpus -- mede cobertura,
        # nao regime). Para o layout correto use --regime rotating.
    elif a.regime == "rotating":
        # DATA-PARALLEL de verdade: a cada rodada os K workers pegam K blocos
        # CONSECUTIVOS de tau linhas e os blocos avancam K*tau por rodada, de modo
        # que cada worker ve o pool inteiro ao longo do run (ninguem fica preso a
        # uma fatia). Dentro de uma rodada, os K lotes sao disjuntos.
        nt_k, st_k = NFULL, lambda k: k * a.tau
    else:
        nt_k, st_k = slice_sz, lambda k: k * slice_sz
    total = a.k * a.rounds * a.tau
    # PREFLIGHT da janela. O train_run le [start_row, start_row + ntrain). Com
    # regime federated o start avanca r*tau a cada rodada, entao a janela maxima e'
    # max_k(st_k(k)) + (R-1)*tau + nt_k. O pool tem de cobrir isso. Os runs
    # registados worked porque o pool e' muito maior que o nfull, mas um pool
    # TILED com nfull = pool faz a janela sair do fim, e o train_run morre a meio
    # (foi o que aconteceu no job de calibracao, na 9a rodada). Aqui falamos
    # ANTES, com os numeros, em vez de deixar o binario morrer. Ver pool_count.
    if a.regime == "federated":
        max_start = max(st_k(k) for k in range(a.k)) + (a.rounds - 1) * a.tau
        need = max_start + nt_k
        print(f"  pool tem {pool_rows} linhas; janela federated precisa de {need} "
              f"(max start_row {max_start} + ntrain {nt_k})", flush=True)
        if need > pool_rows:
            sys.exit(
                "PREFLIGHT: a janela sai do pool. start_row max = %d, ntrain = %d, "
                "precisa de %d linhas e o pool tem %d.\n"
                "  O nfull e' a regiao LOGICA de treino (use 7812 para casar com "
                "os runs registados), e o POOL tem de ser tiled ate cobrir a janela.\n"
                "  Com K=%d e R=%d rodadas, tile o ficheiro para pelo menos %d linhas "
                "(tile_rows.py --times N). Nao ponha nfull = pool: isso engole o "
                "slice e faz a janela sair do fim."
                % (max_start, nt_k, need, pool_rows, a.k, a.rounds, need))
    if a.preflight_only:
        print(f"PREFLIGHT OK: {need} <= {pool_rows}", flush=True)
        return
    print(f"K={a.k} tau={a.tau} R={a.rounds} lr={a.lr:g} anneal={a.anneal} "
          f"regime={a.regime}", flush=True)
    print(f"  passos/worker={a.rounds*a.tau} (wall-clock)  compute={total} passos", flush=True)
    print(f"  baseline justo: run unico de {total} passos", flush=True)

    common = os.path.join(a.out, "round0_common")
    if not os.path.exists(common):
        os.makedirs(common)
        for f in sorted(os.listdir(a.init)):
            # .safetensors incluido: com o default novo (st) um init st copiado
            # so em .npy/txt viraria um diretorio de checkpoint VAZIO.
            if f.endswith((".npy", ".txt", ".safetensors")):
                shutil.copy(os.path.join(a.init, f), os.path.join(common, f))
    history = []
    for r in range(a.rounds):
        ck = os.path.join(a.out, f"round{r}_common")
        workers = []
        for k in range(a.k):
            wdir = os.path.join(a.out, f"r{r}_w{k}")
            if r == 0 or not CARRY_PER_WORKER:
                wsrc = common if r == 0 else ck
            else:
                wsrc = wseed[k]
            cmd = [train, "--weights", wsrc, "--rows", a.rows,
                   "--out", wdir, "--nsteps", str(a.tau), "--lr", str(a.lr),
                   "--ntrain", str(nt_k),
                   "--start_row", str((r * a.k * a.tau + st_k(k)) % NFULL
                                      if a.regime == "rotating"
                                      else st_k(k) + r * a.tau),
                   "--nval", "1", "--val_every", "9999999", "--trn_probe", "1",
                   "--save_every", str(a.tau), "--attn", "blas",
                   "--bytes", os.path.expanduser(
                       "~/.cache/autoresearch/tok_tables/token_bytes.txt")]
            if a.anneal and r == a.rounds - 1:
                cmd += ["--anneal", "1"]
            sh(cmd, os.path.join(a.out, f"r{r}_w{k}.log"), env)
            workers.append(os.path.join(wdir, f"step_{a.tau}"))
        nxt = os.path.join(a.out, f"round{r+1}_common")
        n = avg_dirs(workers, nxt)
        if a.outer == "nesterov":
            # medi os pesos means (avg_dirs) e agora aplico o passo do outer
            import ckio as _ck
            avg_w = _ck.load_ckpt_dir(nxt)
            prev_w = _ck.load_ckpt_dir(common)
            ufile = os.path.join(a.out, "outer_u.json")
            ukeys = {}
            if os.path.exists(ufile):
                ukeys = {k: np.array(v) for k, v in json.load(open(ufile)).items()}
            new_w, ukeys = outer_step(prev_w, avg_w, ukeys, a.outer_lr, a.outer_mom)
            shutil.rmtree(nxt, ignore_errors=True)
            extra = {"outer_lr": a.outer_lr, "outer_mom": a.outer_mom}
            if CARRY_OUTER_STATE:
                # o estado medio dos momentos: media dos adam_* dos workers desta rodada
                st = {}
                for f, v in _ck.load_state(workers[0]).items():
                    acc = None
                    for wdir in workers:
                        x = _ck.load_state(wdir).get(f)
                        if x is None:
                            acc = None; break
                        acc = x.astype("float64") if acc is None else acc + x.astype("float64")
                    if acc is not None:
                        st[f] = (acc / len(workers)).astype("float32")
                extra["carried_state"] = str(len(st))
                _ck.save_ckpt_dir(nxt, new_w, state=st, like=common, op="outer_nesterov",
                                  extra_meta=extra)
            else:
                _ck.save_ckpt_dir(nxt, new_w, like=common, op="outer_nesterov",
                                  extra_meta=extra)
            json.dump({k: v.tolist() for k, v in ukeys.items()}, open(ufile, "w"))
            print(f"    outer nesterov: lr={a.outer_lr} mu={a.outer_mom}", flush=True)
        if CARRY_PER_WORKER:
            wseed = per_worker_seeds(nxt, workers, os.path.join(a.out, f"r{r+1}_wseed"))
        common = nxt
        print(f"  rodada {r+1}/{a.rounds}: {n} tensores mediados (com momentos)", flush=True)
        if not a.no_eval:
            ev = os.path.join(a.out, f"ev_round{r+1}.txt")
            sh([evb, "--weights", nxt, "--rows", a.holdout, "--attn", "blas",
                "--batch", "16"], ev, env)
            b = bpb_of(ev, hold)
            history.append({"round": r + 1, "steps_per_worker": (r + 1) * a.tau,
                            "bpb": float(b)})
            print(f"    bpb (holdout) = {b:.5f}", flush=True)
    if history:
        with open(os.path.join(a.out, "history.json"), "w") as f:
            json.dump({"config": vars(a), "history": history}, f, indent=1)
        print(f"  -> {os.path.join(a.out, 'history.json')}", flush=True)


if __name__ == "__main__":
    main()
