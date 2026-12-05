! repl/repl_engine.f90 — inference loop for the REPL.
!
! Keeps prefill, decode, sampling, and speculative decoding out of the
! orchestrator. The engine owns no weights; it receives a session_t
! and the stacked weight arrays.

module repl_engine
  use iso_c_binding
  use iso_fortran_env, only: output_unit
  use repl_state, only: session_t
  use fortran_kv_mod, only: gpt_step, gpt_step_multi
  use fortran_gpt_mod, only: gpt_forward
  use sample_mod, only: sample_next
  use fortran_spec_mod, only: lookup_draft
  use tokenizer_encode_mod, only: decode, decode_bytes
  use fortran_chat_mod, only: truncate_at_stop
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  implicit none
  integer, parameter :: sp = c_float
  integer, parameter :: B = 1

  type :: engine
    integer :: n_gen
    real(sp) :: temp = 0.0_sp
    real(sp) :: topp = 1.0_sp
    real(sp) :: pres = 0.0_sp
    real(sp) :: freq = 0.0_sp
    real(sp) :: rep = 1.0_sp
    real(sp) :: plen = 0.0_sp
    integer :: nblock = 0
    integer :: pwin = 0
    integer :: pchunk = 1
    integer :: kspec = 0
    integer :: nmatch = 2
    integer :: spec_probe = 8
    real(sp) :: spec_minacc = 0.5_sp
    logical :: stream = .true.
    logical :: byte_space = .true.
    logical :: attn_qk = .false.
    logical :: stats = .false.
  contains
    procedure :: run => engine_run
  end type engine

contains

  subroutine engine_run(self, sess, ids, nprompt, wte, c_q, c_k, c_v, c_pr, &
      c_fc, c_pr2, lm, stop_raw)
    class(engine), intent(inout) :: self
    type(session_t), intent(inout) :: sess
    integer, intent(inout) :: ids(:)
    integer, intent(in) :: nprompt
    real(sp), intent(in) :: wte(:), c_q(:), c_k(:), c_v(:), c_pr(:), c_fc(:), c_pr2(:), lm(:)
    character(len=*), intent(in) :: stop_raw

    integer :: ntot, d2, step, pp, keff, na, corr, j, jj
    integer :: best, mchk, cb, ca, crate, nacc, npass, nplain_left
    integer :: snbytes, nbytes
    integer, allocatable :: draft(:), targ(:), sbytes(:), obytes(:)
    real(sp), allocatable :: outspec(:)
    logical :: mode_spec, round_spec

    ntot = size(ids)
    d2 = sess%hd / 2

    ! Prefill -----------------------------------------------------
    if (self%attn_qk) then
      sess%clen = nprompt - 1
    else if (nprompt - 1 >= 1 .and. self%pchunk > 1) then
      block
        real(sp), allocatable :: outc(:)
        integer :: srow, tb
        allocate(outc(max(1, min(self%pchunk, nprompt - 1))*sess%vocab_size))
        srow = 1
        do while (srow <= nprompt - 1)
          tb = min(self%pchunk, (nprompt - 1) - srow + 1)
          call gpt_step_multi(ids(srow:srow+tb-1), sess%cos_b((srow-1)*d2+1:), &
              sess%sin_b((srow-1)*d2+1:), wte, c_q, c_k, c_v, c_pr, c_fc, c_pr2, lm, &
              sess%ckv, sess%cvv, sess%clen, sess%max_seq_len, outc, &
              B, sess%vocab_size, sess%d_model, sess%n_head, sess%n_kv, sess%hd, &
              sess%n_layer, tb, 1.0e-5_sp)
          srow = srow + tb
        end do
        deallocate(outc)
      end block
    else
      do step = 1, nprompt - 1
        call gpt_step(ids(step:step), sess%cos_b((step-1)*d2+1:), &
            sess%sin_b((step-1)*d2+1:), wte, c_q, c_k, c_v, c_pr, c_fc, c_pr2, lm, &
            sess%ckv, sess%cvv, sess%clen, sess%max_seq_len, sess%out1, &
            B, sess%vocab_size, sess%d_model, sess%n_head, sess%n_kv, sess%hd, &
            sess%n_layer, 1.0e-5_sp)
      end do
    end if

    ! Decode ------------------------------------------------------
    if (self%kspec > 0) then
      allocate(draft(self%kspec), targ(self%kspec+1), outspec((self%kspec+2)*sess%vocab_size))
      pp = nprompt
      mode_spec = .true.
      nplain_left = 0
      npass = 0
      nacc = 0
      do while (pp < ntot)
        round_spec = mode_spec
        if (round_spec) then
          call lookup_draft(ids, pp, self%nmatch, self%kspec, draft, keff)
          if (keff == 0) round_spec = .false.
        end if
        if (round_spec) then
          if (pp + keff > ntot) keff = max(0, ntot - pp)
          block
            integer :: inp(self%kspec + 1)
            inp(1) = ids(pp)
            if (keff > 0) inp(2:keff+1) = draft(1:keff)
            call gpt_step_multi(inp(1:keff+1), sess%cos_b((pp-1)*d2+1:), &
                sess%sin_b((pp-1)*d2+1:), wte, c_q, c_k, c_v, c_pr, c_fc, c_pr2, lm, &
                sess%ckv, sess%cvv, sess%clen, sess%max_seq_len, outspec, &
                B, sess%vocab_size, sess%d_model, sess%n_head, sess%n_kv, sess%hd, &
                sess%n_layer, keff + 1, 1.0e-5_sp)
          end block
          mchk = maxval(outspec(1:(keff+1)*sess%vocab_size))
          if (ieee_is_nan(real(mchk, sp))) then
            write (0, '(A)') "NaN logit — abort"
            call exit(1)
          end if
          na = 0
          do jj = 1, keff + 1
            targ(jj) = sample_next(outspec((jj-1)*sess%vocab_size+1:jj*sess%vocab_size), &
                sess%vocab_size, self%temp, self%topp, self%pres, self%freq, &
                self%rep, self%pwin, self%plen, ids(nprompt+1:), &
                pp + jj - 1 - nprompt, self%nblock, sess%rng, &
                byte_space=self%byte_space) - 1
            if (jj <= keff) then
              if (draft(jj) /= targ(jj)) exit
              na = na + 1
              ids(pp + jj) = draft(jj)
            end if
          end do
          corr = targ(na + 1)
          if (pp + na + 1 > ntot) then
            na = ntot - pp - 1
            corr = targ(na + 1)
          end if
          if (na > 0) ids(pp+1:pp+na) = draft(1:na)
          ids(pp + na + 1) = corr
          if (self%stream) then
            if (self%byte_space) then
              call decode_bytes(ids(pp+1:pp+na+1), na + 1, sbytes, snbytes)
            else
              call decode(ids(pp+1:pp+na+1), na + 1, sbytes, snbytes)
            end if
            do j = 1, snbytes
              write (*, '(A)', advance='no') char(sbytes(j))
            end do
            flush(output_unit)
            deallocate(sbytes)
          end if
          pp = pp + na + 1
          sess%clen = pp - 1
          npass = npass + 1
          nacc = nacc + na
          if (mode_spec) then
            if (npass >= self%spec_probe) then
              if (real(nacc, sp) < self%spec_minacc*real(npass, sp)) then
                write (0, '(A,F5.2,A,F5.2,A)') "spec: window mean_accept=", &
                    real(nacc, sp)/real(npass, sp), " < ", self%spec_minacc, &
                    " — pausing spec for one probe window"
                mode_spec = .false.
                nplain_left = self%spec_probe
              end if
              npass = 0
              nacc = 0
            end if
          else
            nplain_left = nplain_left - 1
            if (nplain_left <= 0) then
              mode_spec = .true.
              npass = 0
              nacc = 0
            end if
          end if
        else
          call gpt_step(ids(pp:pp), sess%cos_b((pp-1)*d2+1:), &
              sess%sin_b((pp-1)*d2+1:), wte, c_q, c_k, c_v, c_pr, c_fc, c_pr2, lm, &
              sess%ckv, sess%cvv, sess%clen, sess%max_seq_len, sess%out1, &
              B, sess%vocab_size, sess%d_model, sess%n_head, sess%n_kv, sess%hd, &
              sess%n_layer, 1.0e-5_sp)
          mchk = maxval(sess%out1)
          if (ieee_is_nan(real(mchk, sp))) then
            write (0, '(A)') "NaN logit — abort"
            call exit(1)
          end if
          best = sample_next(sess%out1, sess%vocab_size, self%temp, self%topp, &
              self%pres, self%freq, self%rep, self%pwin, self%plen, &
              ids(nprompt+1:), pp - nprompt, self%nblock, sess%rng, &
              byte_space=self%byte_space)
          ids(pp + 1) = best - 1
          if (self%stream) then
            if (self%byte_space) then
              call decode_bytes(ids(pp+1:pp+1), 1, sbytes, snbytes)
            else
              call decode(ids(pp+1:pp+1), 1, sbytes, snbytes)
            end if
            do j = 1, snbytes
              write (*, '(A)', advance='no') char(sbytes(j))
            end do
            flush(output_unit)
            deallocate(sbytes)
          end if
          pp = pp + 1
          sess%clen = pp - 1
        end if
      end do
      deallocate(draft, targ, outspec)
    else
      do step = nprompt, ntot - 1
        if (self%attn_qk) then
          call gpt_forward(ids(1:step), sess%cos_b, sess%sin_b, &
              wte, c_q, c_k, c_v, c_pr, c_fc, c_pr2, lm, &
              sess%outfull(1:step*sess%vocab_size), 1, step, sess%vocab_size, &
              sess%d_model, sess%n_head, sess%n_kv, sess%hd, sess%n_layer, &
              1.0e-5_sp, attn_qk=.true.)
          sess%out1 = sess%outfull((step-1)*sess%vocab_size+1:step*sess%vocab_size)
        else
          call gpt_step(ids(step:step), sess%cos_b((step-1)*d2+1:), &
              sess%sin_b((step-1)*d2+1:), wte, c_q, c_k, c_v, c_pr, c_fc, c_pr2, lm, &
              sess%ckv, sess%cvv, sess%clen, sess%max_seq_len, sess%out1, &
              B, sess%vocab_size, sess%d_model, sess%n_head, sess%n_kv, sess%hd, &
              sess%n_layer, 1.0e-5_sp)
        end if
        mchk = maxval(sess%out1)
        if (ieee_is_nan(real(mchk, sp))) then
          write (0, '(A)') "NaN logit — abort"
          call exit(1)
        end if
        best = sample_next(sess%out1, sess%vocab_size, self%temp, self%topp, &
            self%pres, self%freq, self%rep, self%pwin, self%plen, &
            ids(nprompt+1:), step - nprompt, self%nblock, sess%rng, &
            byte_space=self%byte_space)
        ids(step + 1) = best - 1
        if (self%stream) then
          if (self%byte_space) then
            call decode_bytes(ids(step+1:step+1), 1, sbytes, snbytes)
          else
            call decode(ids(step+1:step+1), 1, sbytes, snbytes)
          end if
          do j = 1, snbytes
            write (*, '(A)', advance='no') char(sbytes(j))
          end do
          flush(output_unit)
          deallocate(sbytes)
        end if
      end do
    end if

    ! Non-streaming output ----------------------------------------
    if (.not. self%stream) then
      allocate(obytes(ntot))
      if (self%byte_space) then
        call decode_bytes(ids(nprompt+1:), self%n_gen, obytes, nbytes)
      else
        call decode(ids(nprompt+1:), self%n_gen, obytes, nbytes)
      end if
      if (len_trim(stop_raw) > 0) call truncate_at_stop(obytes, nbytes, stop_raw)
      block
        integer :: u
        open (newunit=u, file="/dev/stdout", access="stream", form="unformatted")
        do j = 1, nbytes
          write (u) char(obytes(j))
        end do
        write (u) char(10)
        close (u)
      end block
      deallocate(obytes)
    end if
  end subroutine engine_run

end module repl_engine
