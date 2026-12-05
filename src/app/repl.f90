! app/repl.f90 — interactive pure-Fortran chat REPL. Zero Python.
!
! Orchestrator: parses args, loads tables/weights, then drives
! a loop of read → template → encode → prefill → decode.
! Per-turn state, I/O, and the inference engine live in
! src/lib/repl/ (repl_state, repl_io, repl_engine).
!
! Usage:
!   fortran-fpm run repl -- <tables_dir> <weights_dir> [n_gen=40]
!
! Dims: D=768 NH=6 NKV=6 HD=128 NL=12 VV=8192, BOS=8188.

program repl
  use iso_c_binding
  use iso_fortran_env, only: output_unit
  use fortran_gpt_mod
  use load_weights_mod, only: load_gpt_weights
  use tokenizer_tables_mod
  use tokenizer_encode_mod
  use M_CLI2, only: set_args, set_mode, sget, rget, iget, specified
  use fortran_chat_mod, only: apply_template, default_chat_template, &
      ckpt_dialect, strip_quotes, truncate_at_stop, flag_is_true, DIALECT_NAME
  use fortran_arch_mod, only: A_D => D_MODEL, A_HEAD => N_HEAD, &
      A_KV => N_KV, A_HD => HD, A_LAYER => N_LAYER, A_VOCAB => VV, &
      A_CTX => TT, A_BOS => BOS, require_arch
  use repl_io, only: read_multiline_input
  use repl_engine, sp_eng => sp
  use repl_state, sp_st => sp
  implicit none

  integer, parameter :: sp = c_float
  integer, parameter :: BOS = 8188
  type(session_t) :: sess
  type(engine) :: eng
  character(len=512) :: tdir, wdir
  character(len=8192) :: linebuf, tmpl_raw, sys_raw, stop_raw
  character(len=8) :: space
  logical :: use_bmask, do_stats
  character(len=:), allocatable :: dia
  logical :: diafound
  integer :: n_gen, ios, i, nprompt, nlen, nbytes
  integer, allocatable :: pbytes(:), pids(:), idx(:)
  ! ptm sao os bytes do prompt JA FORMATADO pelo template, e nraw o numero de
  ! bytes do prompt CRUDO. Sao dois tamanhos diferentes e mistura-los le fora
  ! dos limites.
  integer, allocatable :: ptm(:)
  integer :: nraw, ntm
  integer :: d2, nh

  n_gen = 40
  call set_mode('response_file')
  call set_args('--tables /home/pauli/.cache/autoresearch/tok_tables --weights /tmp/w_long100/best --n 40 --temp 0.0' // &
      ' --seed 12345 --topp 1.0 --pres 0.0 --freq 0.0 --rep 1.0 --pwin 0 --plen 0.0 --nblock 0' // &
      ' --stats F --template TEMPLATE --system SYSTEM --stop STOP --stream T' // &
      ' --pchunk 1' // &
      ' --spec 0 --match 2 --spec-probe 8 --spec-min-acc 0.5 --space SPACE --keep 0' // &
      ' --attn MODE', &
      help_text=[character(len=96) :: &
      'NAME', &
      '  repl - interactive pure-Fortran chat REPL', &
      'SYNOPSIS', &
      '  repl --tables DIR --weights DIR [options]', &
      '  repl @rsp_file (response file, see chat.rsp)', &
      'OPTIONS', &
      '  --tables DIR  tokenizer tables', &
      '  --weights DIR checkpoint .npy set', &
      '  --n N         tokens per turn (empty line quits)', &
      '  --temp T --seed S --topp P --pres X --freq X --rep X --pwin W --plen X --nblock N', &
      '                sampling controls (see chat_text --help)', &
      '  --template S  chat template with {prompt} (default: chat)', &
      '  --system S    system prompt (prepended as ### SYSTEM)', &
      '  --stop S      comma-separated stop sequences', &
      '  --stream T    stream tokens as generated', &
      '  --pchunk N    prompt tokens per cached prefill pass (1 = per-token)', &
      '  --spec K      greedy speculative decode with a prompt-lookup drafter', &
      '                (0 = off; needs temp 0 and no penalties)', &
      '  --match M     lookup drafter match length in tokens (default 2)', &
      '  --spec-probe N --spec-min-acc X  adaptive guard', &
      '  --stats T     print per-turn prefill/decode ms + tok/s', &
      '  --space S     byte|bpe ids, like training (default: byte)'], &
      version_text=[character(len=80) :: 'repl 2.0'])
  tdir = trim(sget('tables'))
  wdir = trim(sget('weights'))
  n_gen = iget('n')
  eng%n_gen = n_gen
  sess%rng = int(iget('seed'), c_int64_t)
  eng%temp = rget('temp')
  eng%topp = rget('topp')
  eng%pres = rget('pres')
  eng%freq = rget('freq')
  eng%rep = rget('rep')
  eng%pwin = iget('pwin')
  eng%plen = rget('plen')
  eng%nblock = iget('nblock')
  stop_raw = "### USER,### SYSTEM"
  if (specified('stop')) stop_raw = trim(sget('stop'))
  eng%kspec = iget('spec')
  eng%nmatch = iget('match')
  eng%spec_probe = iget('spec-probe')
  eng%spec_minacc = rget('spec-min-acc')
  eng%stream = .true.
  if (specified('stream')) eng%stream = flag_is_true(sget('stream'))
  eng%pchunk = 1
  if (specified('pchunk')) eng%pchunk = iget('pchunk')
  eng%attn_qk = specified('attn') .and. trim(sget('attn')) == 'qkhop'
  do_stats = specified('stats')

  space = 'byte'
  if (specified('space')) space = trim(sget('space'))
  use_bmask = (trim(space) /= 'byte')
  eng%byte_space = (trim(space) == 'byte')
  if (eng%kspec > 0) then
    if (eng%temp /= 0.0_sp) then
      write (0, '(A)') '--spec needs greedy decoding: set --temp 0'
      call exit(2)
    end if
  end if

  if (n_gen < 1) then
    write (0, '(A)') 'require --n N>=1 (--help for all)'
    call exit(2)
  end if

  write (0, '(A)') "loading tables + weights (one-time, ~10 s) ..."
  call load_tables(trim(tdir))
  ! O init tem de vir ANTES do load_gpt_weights: e' ele que poe n_layer, d_model,
  ! n_head, n_kv, hd e vocab_size, e e' ele que aloca wte, lm, c_q, c_k, c_v,
  ! c_pr, c_fc, c_pr2, ckv e cvv. Com o load primeiro, os pesos vao para arrays
  ! nao alocados, a GEMM recebe lixo e o processo da SIGSEGV na primeira geracao.
  if (.not. allocated(sess%ckv)) then
    call sess%init(A_LAYER, A_D, A_HEAD, A_KV, A_HD, A_VOCAB, A_CTX, 0)
  end if
  call load_gpt_weights(trim(wdir), sess%n_layer, sess%d_model, sess%n_head, &
      sess%n_kv, sess%hd, sess%vocab_size, &
      sess%wte, sess%lm, sess%c_q, sess%c_k, sess%c_v, sess%c_pr, sess%c_fc, sess%c_pr2)
  call require_arch(trim(wdir))
  d2 = sess%hd / 2
  write (0, '(A)') "ready. Empty line quits."



  do
    call read_multiline_input(">>> ", linebuf, nlen, ios)
    if (ios /= 0 .and. nlen == 0) exit
    if (nlen == 0) cycle

    allocate(pbytes(nlen))
    do i = 1, nlen
      pbytes(i) = ichar(linebuf(i:i))
    end do
    nraw = nlen

    ! Templating
    if (specified('template')) then
      tmpl_raw = trim(sget('template'))
      call strip_quotes(tmpl_raw)
    else
      call ckpt_dialect(trim(wdir), dia, diafound)
      if (diafound .and. trim(dia) /= DIALECT_NAME) then
        print '(2A)', "unknown checkpoint dialect (retrain or convert): ", trim(dia)
        call exit(1)
      end if
      tmpl_raw = default_chat_template()
    end if
    if (specified('system')) then
      sys_raw = trim(sget('system'))
      call strip_quotes(sys_raw)
    else
      sys_raw = ""
    end if
    if (trim(tmpl_raw) /= "raw") then
      call apply_template(pbytes, nlen, tmpl_raw, sys_raw, ptm, ntm)
      deallocate(pbytes)
      ! Nao se desaloca pids aqui: o encode logo abaixo reatribui-o, e desalocar
      ! um array nao alocado da um erro de runtime na linha seguinte.
      nlen = ntm
    end if

    ! Encode. pbytes tem os bytes do prompt CRUDO, e nlen depois do bloco do
    ! template e' o tamanho do prompt JA FORMATADO, que e' maior. Passar nlen ao
    ! encode_bytes faz ler para alem do fim de pbytes e da SIGSEGV. Os ids do
    ! prompt formatado sao os que interessam, por isso usa-se ptmp quando ha
    ! template, e pbytes sem template.
    if (eng%byte_space) then
      if (trim(tmpl_raw) /= "raw" .and. allocated(ptm)) then
        call encode_bytes(ptm, ntm, pids)
      else
        call encode_bytes(pbytes, nraw, pids)
      end if
    else
      if (trim(tmpl_raw) /= "raw" .and. allocated(ptm)) then
        call encode(ptm, ntm, pids)
      else
        call encode(pbytes, nraw, pids)
      end if
    end if
    ! pbytes ja pode ter sido desalocado no ramo do template. Desalocar um array
    ! nao alocado da erro de runtime, por isso so se desaloca se ainda existir.
    if (allocated(pbytes)) deallocate(pbytes)
    if (allocated(ptm)) deallocate(ptm)

    ! History prepend
    if (sess%keep_hist > 0 .and. allocated(sess%hist)) then
      nh = min(size(sess%hist), sess%keep_hist, sess%max_seq_len - n_gen - size(pids) - 1)
      if (nh > 0) then
        block
          integer, allocatable :: fullp(:)
          allocate(fullp(nh + size(pids)))
          fullp(1:nh) = sess%hist(size(sess%hist) - nh + 1:)
          fullp(nh + 1:) = pids
          call move_alloc(fullp, pids)
        end block
      end if
    end if

    nprompt = size(pids) + 1
    if (nprompt + n_gen > sess%max_seq_len) then
      write (0, '(A,I0,A)') "prompt+gen ", nprompt + n_gen, &
          " exceeds max; shorten input"
      deallocate(pids)
      cycle
    end if

    ! A sessao ja foi inicializada e os pesos carregados, antes do loop.
    ! Build full id sequence
    call sess%reset_kv()
    call sess%prepare_rope(nprompt + n_gen)
    allocate(idx(nprompt + n_gen))
    idx(1) = BOS
    idx(2:nprompt) = pids
    deallocate(pids)
    call eng%run(sess, idx, nprompt, sess%wte, sess%c_q, sess%c_k, &
        sess%c_v, sess%c_pr, sess%c_fc, sess%c_pr2, sess%lm, stop_raw)

    if (sess%keep_hist > 0) then
      call sess%update_history(idx(2:nprompt + n_gen - 1))
    end if
    deallocate(idx)
    if (do_stats) then
      write (0, '(A,F10.1,A)') "stats: n_gen=", real(n_gen), " tok/s (see engine)"
    end if
    write (*, '(A)') ""
  end do

  write (0, '(A)') "bye."
  call sess%cleanup()

end program repl
