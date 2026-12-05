You are autonomous.
read program.md
read README.md

## REGRAS DURAS (violá-las custou jobs — não repita)

1. **`src/build/` é a árvore de build local padrão** — gitignored, reconstruível a
   qualquer momento (`cd src && fortran-fpm`, ou `fortran-fpm test`). **Não é
   dependência de jobs**: jobs não usam `src/build/`. Ela é segura de remover e
   reconstruir. Nada de `rm -rf src/build` de madrugada em pleno uso interativo;
   na dúvida, pergunta.
2. **Arquiteturas: build dedicado, nunca `src/build/`** (ver "Arquiteturas" abaixo).
   `bin/build_arch` cria o diretório em `~/.cache/autoresearch/build/<tag>/`;
   `bin/job_env` **recusa** `src/build/`. Jobs resolvem o caminho do binário no
   momento da execução pelo `arch.txt` do build dir.
3. `/tmp` é apagado periodicamente. Nada de dados, checkpoints, corpus, caches
   nem builds em `/tmp`. Aqui no repo: checkpoints em `~/.local/share/autoresearch/`,
   caches e builds em `~/.cache/autoresearch/`. O scratch local com nome único
   (ex.: `.scratch_<algo_seu>_<data>/` na raiz do repo) é apagado só depois das
   verificações.
4. Na dúvida se um diretório é seu: **pergunte antes de apagar**.
5. Sem treino longo: 1–2 passos em scratch bastam; trabalho de >1 min vai por
   `sbatch -c 8` (nunca `nohup`/`setsid`).
6. Commits são permitidos. Mantenha o repo coerente: commits pequenos, com
   mensagem clara, e o `fortran-fpm test` verde antes de commitar a parte de fonte.
7. `fortran-fpm test` tem que ficar verde inteiro no fim de qualquer tarefa.

## Arquiteturas (multi-arch)

A arch é um `#define` de compilação (`ARCH_*`), nunca um valor editado no fonte.

- `bin/build_arch D H KV L V C [DIR]` builda uma arch e grava `arch.txt` no
  build dir. O default do build dir é
  `~/.cache/autoresearch/build/build_arch_<tag>/` (persistente). Tags declaradas
  em `src/fpm.toml` usam a feature; tags não declaradas caem no fallback de
  `--flag -D...`.
- A identidade da arch é `arch.txt` + `arch_id`, gravada no build dir. O nome da
  pasta é convenção, não contrato.
- `src/build/` é a única árvore de build default (gitignored, disposable):
  a arch canônica, sem macros ARCH_*. Serve para `fortran-fpm test` e
  `bin/repl_now.sh`, **não é usada por jobs**. Se algo estiver stale ou errado,
  apague e reconstrua — é o caminho normal, não exceção.
- As pastas `src/build/arch_*` (d96/d216/d360) foram removidas em 2026-12-05:
  nenhuma task aberta nem o registro HEP as citam. Arches de hoje usam
  `bin/build_arch` com build dirs dedicados em `~/.cache/autoresearch/build/`.
- `bin/job_env --build-dir DIR` é o caminho de jobs: preflight, hash da fonte,
  build, `job_env.sh` com `TRAIN_RUN`, `EVAL_BPB`, `SRC_HASH`. Recusa `src/build/`.
- `bin/arch_check.sh` verifica a concordância Fortran vs Python da identidade.

## Escrita (ASD-STE100 / Simple English)

Escreva comentarios de codigo e documentos em Simple Technical English. Veja
`docs/writing.md`.

* Maximo de 20 palavras por instrucao. Maximo de 25 por descricao.
* Voz ativa. Tempos simples. Sem should, would, may ou might.
* Uma palavra tem um significado no documento inteiro.
* Nada de travessao. Nada de negrito de abertura.
* Diga o fato. Nao diga a importancia dele.
* Codigo novo e arquivos tocados ficam em ingles. Arquivos antigos esperam um
  passe posterior.

## Scripts em scripts/ (PEP 723)

Todo script em `scripts/` carrega um header PEP 723. Rode com `uv run`:

    uv run scripts/error_budget.py

O header nomeia as dependencias, entao o uv monta o ambiente na hora. Sem
virtualenv para ativar, sem `--with`, e as versoes ficam pinadas nas que os runs
ja' usaram.

Script sem import de terceiro tambem leva o header, com `dependencies = []`. Uma
regra igual para todo arquivo e' mais facil de conferir do que uma regra com
excecoes.

O `.venv-numpy` antigo FICA: os jobs agendados resolvem esse caminho na hora da
execucao. Nao apague. Migre job por job, de proposito.

Para conferir se algum script ficou sem header:

    grep -L "/// script" scripts/*.py

## uv: NUNCA deixe ele resolver o pyproject deste repo

O `pyproject.toml` deste repo declara `torch==2.9.1` com o index cu128. Ele vem
do fork de origem e nunca foi limpo. Um `uv run` que resolva o PROJETO puxa
torch e varios GB de CUDA.

  uv run <script.py>          SEGURO: usa o header PEP 723, ignora o projeto
  uv run <comando|python ->   PERIGOSO: resolve o projeto, baixa torch

O segundo caso tambem REMOVE e recria `.venv` na raiz, e esse venv pode ser o
ambiente de um processo de outro agente que esta' rodando. Aconteceu em
2026-09-20 05:22: matei o venv de um servidor de 4 dias de outro agente.

Regra: para qualquer coisa que nao seja um script com header PEP 723, passe
`--no-project`:

    uv run --no-project --with numpy python ...

RESOLVIDO em 2026-09-20 (ordem do usuario): o torch saiu do pyproject.toml, e
com ele o index pytorch-cu128 e o pacote `kernels` (HF, que arrasta torch e que
nenhum script nosso importa). O `uv.lock` foi refeito com `uv lock` (que NAO
toca no .venv) e caiu de 443 KB para 324 KB; torch, nvidia-* e cuda sairam do
lock inteiros.

Nota de versao: o lock do projeto resolve numpy 2.2.6 e pyarrow 23.0.1, e os
headers PEP 723 dos scripts pinam numpy 2.5.2 e pyarrow 25.0.1, que sao as
versoes que os runs registrados usaram. A divergencia e' INTENCIONAL: o header
e' o contrato de reprodutibilidade do script; o lock e' o ambiente do projeto.

Sobram pandas e rustbpe no pyproject, tambem sem uso por nenhum script. Nao sao
nocivos (nao arrastam torch, sao pequenos), entao ficaram. Se quiser tirar,
e' uma linha.
