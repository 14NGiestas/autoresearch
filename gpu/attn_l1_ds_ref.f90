! gpu/attn_l1_ds_ref.f90 -- a third path for the L1 attention backward.
!
! The two single precision backwards disagree in L1 mode. Each one passes its
! own finite difference test, and the finite difference floor in single
! precision is about 2e-3. That floor cannot decide the question. This program
! builds a reference that the single precision paths cannot build themselves.
!
!   1. The program replays the causal forward in double precision, row by row.
!   2. It computes dS by hand in double precision from that P and that dP.
!   3. Two halves check each other: the hand formula, and central differences
!      of the double precision forward.
!
! Then the program calls the two real routines on the same case. It reports the
! distance from each one to the double precision reference. It also reports the
! number that the gate in src/test/test_kernels.f90 measures, which is the
! distance between the BLAS path and the naive path.
!
! Build is in gpu/run_attn_l1_ds_ref.sh. Link with gfortran, never hipcc.
program attn_l1_ds_ref
  use iso_fortran_env, only: real64
  use fortran_attn_mod, only: attn_bwd, attn_bwd_sgemm
  use fortran_kinds_mod, only: wp
  implicit none

  integer, parameter :: MAXQ = 8192, MAXK = 4096
  real(real64) :: q(MAXQ), k(MAXK), v(MAXK), dy(MAXQ)
  real(real64) :: fd_step = 1.0e-5_real64
  character(len=32) :: envv
  integer :: envl, envst

  call get_environment_variable("FD_STEP", envv, length=envl, status=envst)
  if (envst == 0 .and. envl > 0) read(envv(1:envl), *) fd_step
  print '(A)', ""
  print '(A)', "=== L1 attention backward: a double precision dS reference ==="
  print '(A)', "err is max absolute error. rel divides err by max|reference|."
  print '(A,E10.3)', "finite difference step in double precision = ", fd_step
  print '(A)', ""

  call build_case(1, 4, 1, 1, 4, .false., q, k, v, dy)
  call run_case("case1 gate shape T=4 D=4", 1, 4, 1, 1, 4, q, k, v, dy)

  call build_case(1, 4, 1, 1, 4, .true., q, k, v, dy)
  call run_case("case2 gate shape, signed mask", 1, 4, 1, 1, 4, q, k, v, dy)

  call build_case(1, 8, 2, 1, 4, .true., q, k, v, dy)
  call run_case("case3 signed mask T=8 H=2", 1, 8, 2, 1, 4, q, k, v, dy)

  call build_case(2, 32, 4, 2, 8, .true., q, k, v, dy)
  call run_case("case4 GQA T=32 H=4 KH=2 D=8", 2, 32, 4, 2, 8, q, k, v, dy)

contains

  ! Deterministic case builder. The magnitudes stay away from zero. When
  ! signed is true each token and head carries a sign, so each score is
  ! negative on part of the row and the relu mask is active. When signed is
  ! false every score is positive, which is the gate case.
  subroutine build_case(B, T, H, KH, D, signed, q, k, v, dy)
    integer, intent(in) :: B, T, H, KH, D
    logical, intent(in) :: signed
    real(real64), intent(out) :: q(*), k(*), v(*), dy(*)
    integer :: ib, it, ih, id, kb
    real(real64) :: s1, s2, lo, hi
    lo = 0.125_real64
    hi = 0.25_real64
    if (signed) then
      lo = 0.25_real64
      hi = 0.5_real64
    end if
    do ib = 1, B
      do it = 1, T
        do ih = 1, H
          s1 = 1.0_real64
          if (signed) then
            if (mod(it + ih, 2) == 1) s1 = -1.0_real64
          end if
          do id = 1, D
            q(ixq(T, H, D, ib, it, ih, id)) = &
                s1*(lo + hi*fr(ib*7919 + it*457 + ih*101 + id))
          end do
        end do
        do kb = 1, KH
          s2 = 1.0_real64
          if (signed) then
            if (mod(it + kb, 2) == 0) s2 = -1.0_real64
          end if
          do id = 1, D
            k(ixk(T, KH, D, ib, it, kb, id)) = &
                s2*(lo + hi*fr(ib*6151 + it*331 + kb*67 + id))
            v(ixk(T, KH, D, ib, it, kb, id)) = &
                hi*2.0_real64*(fr(ib*4253 + it*271 + kb*53 + id + 811) - 0.5_real64)
          end do
        end do
        do ih = 1, H
          do id = 1, D
            dy(ixq(T, H, D, ib, it, ih, id)) = &
                hi*2.0_real64*(fr(ib*3571 + it*211 + ih*43 + id + 3001) - 0.5_real64)
          end do
        end do
      end do
    end do
  end subroutine build_case

  pure function fr(i) result(x)
    integer, intent(in) :: i
    real(real64) :: x
    integer :: z
    z = mod(abs(i)*1103515245 + 12345, 2147483647)
    x = real(mod(z/65536, 32768), real64)/32768.0_real64
  end function fr

  ! Flat index of q and dy: element (ib, it, ih, id).
  pure integer function ixq(T, H, D, ib, it, ih, id)
    integer, intent(in) :: T, H, D, ib, it, ih, id
    ixq = ((ib - 1)*T + (it - 1))*H*D + (ih - 1)*D + id
  end function ixq

  ! Flat index of k, v, dk and dv: element (ib, it, kb, id).
  pure integer function ixk(T, KH, D, ib, it, kb, id)
    integer, intent(in) :: T, KH, D, ib, it, kb, id
    ixk = ((ib - 1)*T + (it - 1))*KH*D + (kb - 1)*D + id
  end function ixk

  ! -------------------------------------------------------------------------
  subroutine run_case(name, B, T, H, KH, D, q, k, v, dy)
    integer, intent(in) :: B, T, H, KH, D
    character(*), intent(in) :: name
    real(real64), intent(in) :: q(*), k(*), v(*), dy(*)

    real(real64) :: dqr(B*T*H*D), dkr(B*T*KH*D), dvr(B*T*KH*D)
    real(real64) :: dqf(B*T*H*D), dkf(B*T*KH*D), dvf(B*T*KH*D)
    real(real64) :: dSref(T*T)
    real(real64) :: minabs, efd, e1, e2, e3, crl1, crgate, rref, e
    real(wp) :: q32(B*T*H*D), k32(B*T*KH*D), v32(B*T*KH*D), dy32(B*T*H*D)
    real(wp) :: dqa(B*T*H*D), dka(B*T*KH*D), dva(B*T*KH*D)
    real(wp) :: dqb(B*T*H*D), dkb(B*T*KH*D), dvb(B*T*KH*D)
    real(wp) :: dqc(B*T*H*D), dkc(B*T*KH*D), dvc(B*T*KH*D)
    real(wp) :: SPa(T*T), dPa(T*T), dSa(T*T), dkva(2*T*KH*D)
    real(wp) :: dSmod(T*T), dqmod(B*T*H*D), dSmod2(T*T), dqmod2(B*T*H*D)
    integer :: i, nq, nk

    nq = B*T*H*D
    nk = B*T*KH*D
    print '(A)', "-------------------------------------------------------------"
    print '(A,A,A,I0,A,I0,A,I0,A,I0,A,I0)', "  ", name, "  B=", B, " T=", T, &
        " H=", H, " KH=", KH, " D=", D

    ! ---- the double precision reference ----
    call ref_grad64(q, k, v, dy, B, T, H, KH, D, dqr, dkr, dvr, dSref, minabs)
    print '(A,E10.3)', "  min |score| on the case (FD needs it >> h) = ", minabs
    rref = max(max_abs(dqr, nq), max(max_abs(dkr, nk), max_abs(dvr, nk)))
    print '(A,E10.3)', "  reference scale max|grad| = ", rref

    ! ---- the two halves of the reference check each other ----
    call fd_check64(q, k, v, dy, B, T, H, KH, D, dqf, dkf, dvf)
    print '(A,E10.3)', "  hand dS versus FD, dq component: err = ", dmaxq(dqf, dqr, nq)
    print '(A,E10.3)', "  hand dS versus FD, dk component: err = ", dmaxq(dkf, dkr, nk)
    print '(A,E10.3)', "  hand dS versus FD, dv component: err = ", dmaxq(dvf, dvr, nk)
    efd = e3d64(dqf, dkf, dvf, dqr, dkr, dvr, nq, nk)
    print '(A,E10.3,A,E10.3)', "  hand dS versus FD of the f64 forward: err = ", &
        efd, "  rel = ", efd/max(rref, 1.0e-30_real64)
    print '(A)', "  The f64 FD floor grows with the reduction length. The next line"
    print '(A)', "  accepts a relative error of 1e-6, ten times the worst floor seen."
    call check(efd < 1.0e-6_real64*max(rref, 1.0e-30_real64), &
        "the hand dS in f64 matches the f64 FD")

    ! ---- the two real single precision routines ----
    q32 = real(q(1:nq), wp)
    k32 = real(k(1:nk), wp)
    v32 = real(v(1:nk), wp)
    dy32 = real(dy(1:nq), wp)

    dqa = 0.0_wp; dka = 0.0_wp; dva = 0.0_wp
    call attn_bwd(dy32, q32, k32, v32, dqa, dka, dva, B, T, H, KH, D, &
        0.0_wp, relu_attn=.true., relu_l1=.true.)
    dqb = 0.0_wp; dkb = 0.0_wp; dvb = 0.0_wp
    call attn_bwd_sgemm(dy32, q32, k32, v32, dqb, dkb, dvb, B, T, H, KH, D, &
        SPa, dPa, dSa, dkva, 0.0_wp, relu_attn=.true., relu_l1=.true.)
    dqc = 0.0_wp; dkc = 0.0_wp; dvc = 0.0_wp
    call attn_bwd(dy32, q32, k32, v32, dqc, dkc, dvc, B, T, H, KH, D, &
        0.0_wp, relu_attn=.true.)

    e1 = e3max(dqa, dka, dva, dqr, dkr, dvr, nq, nk)
    e2 = e3max(dqb, dkb, dvb, dqr, dkr, dvr, nq, nk)
    e3 = e3max(dqc, dkc, dvc, dqr, dkr, dvr, nq, nk)
    print '(A,E10.3,A,E10.3)', "  attn_bwd         L1     vs f64 ref: err = ", e1, &
        "  rel = ", e1/rref
    print '(A,E10.3,A,E10.3)', "  attn_bwd_sgemm   L1     vs f64 ref: err = ", e2, &
        "  rel = ", e2/rref
    print '(A,E10.3,A,E10.3)', "  attn_bwd         relu/T vs f64 ref: err = ", e3, &
        "  rel = ", e3/rref
    print '(A,E10.3,A,E10.3,A,E10.3)', "  naive L1 dq,dk,dv = ", &
        dmaxw(dqa, dqr, nq), ", ", dmaxw(dka, dkr, nk), ", ", dmaxw(dva, dvr, nk)
    print '(A,E10.3,A,E10.3,A,E10.3)', "  sgemm L1 dq,dk,dv = ", &
        dmaxw(dqb, dqr, nq), ", ", dmaxw(dkb, dkr, nk), ", ", dmaxw(dvb, dvr, nk)
    print '(A,E10.3,A,E10.3,A,E10.3)', "  naive relu/T dq,dk,dv = ", &
        dmaxw(dqc, dqr, nq), ", ", dmaxw(dkc, dkr, nk), ", ", dmaxw(dvc, dvr, nk)

    crl1 = e3diff(dqb, dkb, dvb, dqa, dka, dva, nq, nk)
    crgate = e3diff(dqb, dkb, dvb, dqc, dkc, dvc, nq, nk)
    print '(A,E10.3)', "  sgemm L1  - naive L1      = ", crl1
    print '(A,E10.3)', "  sgemm L1  - naive relu/T  = ", crgate
    print '(A)', "  the gate calls attn_bwd without relu_l1. Its number is the last one."

    ! ---- dS itself, from the same P and the same dP ----
    call model_path(q32, k32, v32, dy32, B, T, H, KH, D, 1, dSmod, dqmod)
    call model_path(q32, k32, v32, dy32, B, T, H, KH, D, 2, dSmod2, dqmod2)
    e = 0.0_real64
    do i = 1, T*T
      e = max(e, abs(real(dSmod(i), real64) - dSref(i)))
    end do
    print '(A,E10.3)', "  dS naive  L1     vs f64 dS: max abs = ", e
    print '(A,E10.3)', "  dS naive  L1     vs f64 dS: max rel = ", &
        e/max(max_abs(dSref, T*T), 1.0e-30_real64)
    e = 0.0_real64
    do i = 1, T*T
      e = max(e, abs(real(dSmod2(i), real64) - dSref(i)))
    end do
    print '(A,E10.3)', "  dS naive  relu/T vs f64 dS: max abs = ", e
    print '(A,E10.3)', "  dS naive  relu/T vs f64 dS: max rel = ", &
        e/max(max_abs(dSref, T*T), 1.0e-30_real64)

    ! the model must reproduce the compiled routine, or it explains nothing
    e = 0.0_real64
    do i = 1, nq
      e = max(e, abs(real(dqmod(i), real64) - real(dqa(i), real64)))
    end do
    print '(A,E10.3)', "  model dq versus compiled naive L1 dq = ", e
    print '(A)', ""
  end subroutine run_case

  ! -------------------------------------------------------------------------
  ! The hand dS in double precision. For each query row:
  !   s_i = scale * (q . k_i)      r_i = max(s_i, 0)      S = sum r_i
  !   P_i = r_i / S                dP_i = dy . v_i
  !   dS_i = (s_i > 0) * (dP_i - sum_j P_j dP_j) / S
  !   dq = scale * sum_i dS_i k_i   dk = scale * dS_i q   dv = P_i dy
  subroutine ref_grad64(q, k, v, dy, B, T, H, KH, D, dq, dk, dv, dSrow, minabs)
    integer, intent(in) :: B, T, H, KH, D
    real(real64), intent(in) :: q(*), k(*), v(*), dy(*)
    real(real64), intent(out) :: dq(*), dk(*), dv(*)
    real(real64), intent(out) :: dSrow(T*T)
    real(real64), intent(out) :: minabs
    integer :: ib, it, ih, id, ss, kb, rep
    real(real64) :: scale, acc, s(T), r(T), P(T), dp(T), g(T), sm, ssum, msk

    scale = 1.0_real64/sqrt(real(D, real64))
    rep = H/KH
    dq(1:B*T*H*D) = 0.0_real64
    dk(1:B*T*KH*D) = 0.0_real64
    dv(1:B*T*KH*D) = 0.0_real64
    dSrow(1:T*T) = 0.0_real64
    minabs = huge(1.0_real64)
    do ib = 1, B
      do ih = 1, H
        kb = (ih - 1)/rep + 1
        do it = 1, T
          do ss = 1, it
            acc = 0.0_real64
            do id = 1, D
              acc = acc + q(ixq(T,H,D,ib,it,ih,id))*k(ixk(T,KH,D,ib,ss,kb,id))
            end do
            s(ss) = acc*scale
            if (abs(s(ss)) < minabs) minabs = abs(s(ss))
          end do
          do ss = 1, it
            r(ss) = max(s(ss), 0.0_real64)
          end do
          sm = sum(r(1:it))
          do ss = 1, it
            if (sm > 0.0_real64) then
              P(ss) = r(ss)/sm
            else
              P(ss) = 0.0_real64
            end if
          end do
          do ss = 1, it
            acc = 0.0_real64
            do id = 1, D
              acc = acc + dy(ixq(T,H,D,ib,it,ih,id))*v(ixk(T,KH,D,ib,ss,kb,id))
            end do
            dp(ss) = acc
          end do
          ssum = 0.0_real64
          do ss = 1, it
            ssum = ssum + P(ss)*dp(ss)
          end do
          do ss = 1, it
            msk = 0.0_real64
            if (s(ss) > 0.0_real64) msk = 1.0_real64
            if (sm > 0.0_real64) then
              g(ss) = msk*(dp(ss) - ssum)/sm
            else
              g(ss) = 0.0_real64
            end if
          end do
          do id = 1, D
            acc = 0.0_real64
            do ss = 1, it
              acc = acc + g(ss)*k(ixk(T,KH,D,ib,ss,kb,id))
            end do
            dq(ixq(T,H,D,ib,it,ih,id)) = acc*scale
          end do
          do ss = 1, it
            do id = 1, D
              dk(ixk(T,KH,D,ib,ss,kb,id)) = dk(ixk(T,KH,D,ib,ss,kb,id)) &
                  + g(ss)*scale*q(ixq(T,H,D,ib,it,ih,id))
              dv(ixk(T,KH,D,ib,ss,kb,id)) = dv(ixk(T,KH,D,ib,ss,kb,id)) &
                  + P(ss)*dy(ixq(T,H,D,ib,it,ih,id))
            end do
          end do
          if (ib == 1 .and. ih == 1) then
            do ss = 1, it
              dSrow((it-1)*T + ss) = g(ss)
            end do
          end if
        end do
      end do
    end do
  end subroutine ref_grad64

  ! -------------------------------------------------------------------------
  ! Central differences of the double precision forward. This validates the
  ! hand dS above. L = sum dy . y. The step comes from FD_STEP, and each case
  ! keeps every score far from step times |k|, so the relu branch never flips.
  subroutine fd_check64(q, k, v, dy, B, T, H, KH, D, dqf, dkf, dvf)
    integer, intent(in) :: B, T, H, KH, D
    real(real64), intent(in) :: q(*), k(*), v(*), dy(*)
    real(real64), intent(out) :: dqf(*), dkf(*), dvf(*)
    real(real64) :: qp(B*T*H*D), kp(B*T*KH*D), vp(B*T*KH*D)
    real(real64) :: y(B*T*H*D)
    real(real64) :: lp, lm
    integer :: i, nq, nk
    nq = B*T*H*D
    nk = B*T*KH*D
    do i = 1, nq
      qp(1:nq) = q(1:nq); qp(i) = qp(i) + fd_step
      call fwd64_y(qp, k, v, y, B, T, H, KH, D)
      lp = dotp(y, dy, nq)
      qp(i) = qp(i) - 2.0_real64*fd_step
      call fwd64_y(qp, k, v, y, B, T, H, KH, D)
      lm = dotp(y, dy, nq)
      dqf(i) = (lp - lm)/(2.0_real64*fd_step)
    end do
    do i = 1, nk
      kp(1:nk) = k(1:nk); kp(i) = kp(i) + fd_step
      call fwd64_y(q, kp, v, y, B, T, H, KH, D)
      lp = dotp(y, dy, nq)
      kp(i) = kp(i) - 2.0_real64*fd_step
      call fwd64_y(q, kp, v, y, B, T, H, KH, D)
      lm = dotp(y, dy, nq)
      dkf(i) = (lp - lm)/(2.0_real64*fd_step)
    end do
    do i = 1, nk
      vp(1:nk) = v(1:nk); vp(i) = vp(i) + fd_step
      call fwd64_y(q, k, vp, y, B, T, H, KH, D)
      lp = dotp(y, dy, nq)
      vp(i) = vp(i) - 2.0_real64*fd_step
      call fwd64_y(q, k, vp, y, B, T, H, KH, D)
      lm = dotp(y, dy, nq)
      dvf(i) = (lp - lm)/(2.0_real64*fd_step)
    end do
  end subroutine fd_check64

  subroutine fwd64_y(q, k, v, y, B, T, H, KH, D)
    integer, intent(in) :: B, T, H, KH, D
    real(real64), intent(in) :: q(*), k(*), v(*)
    real(real64), intent(out) :: y(*)
    integer :: ib, it, ih, id, ss, kb, rep
    real(real64) :: scale, acc, s(T), r(T), P(T), sm

    scale = 1.0_real64/sqrt(real(D, real64))
    rep = H/KH
    do ib = 1, B
      do ih = 1, H
        kb = (ih - 1)/rep + 1
        do it = 1, T
          do ss = 1, it
            acc = 0.0_real64
            do id = 1, D
              acc = acc + q(ixq(T,H,D,ib,it,ih,id))*k(ixk(T,KH,D,ib,ss,kb,id))
            end do
            s(ss) = acc*scale
            r(ss) = max(s(ss), 0.0_real64)
          end do
          sm = sum(r(1:it))
          do ss = 1, it
            if (sm > 0.0_real64) then
              P(ss) = r(ss)/sm
            else
              P(ss) = 0.0_real64
            end if
          end do
          do id = 1, D
            acc = 0.0_real64
            do ss = 1, it
              acc = acc + P(ss)*v(ixk(T,KH,D,ib,ss,kb,id))
            end do
            y(ixq(T,H,D,ib,it,ih,id)) = acc
          end do
        end do
      end do
    end do
  end subroutine fwd64_y

  ! -------------------------------------------------------------------------
  ! The single precision dS of each path, in the order that path uses.
  ! mode 1: attn_bwd L1.      mode 2: attn_bwd relu/T.
  ! mode 3: attn_bwd_sgemm L1, which forms the row sum in its own loop.
  ! The dS of head 1 is stored in dSmod for the printout.
  subroutine model_path(q, k, v, dy, B, T, H, KH, D, mode, dSmod, dqo)
    integer, intent(in) :: B, T, H, KH, D, mode
    real(wp), intent(in) :: q(*), k(*), v(*), dy(*)
    real(wp), intent(out) :: dSmod(T*T), dqo(*)
    integer :: ib, it, ih, id, ss, kb, rep
    real(wp) :: scale, acc, sc(T), dcv(T), dpv(T), sm, inv, ssum, ds

    scale = 1.0_wp/sqrt(real(D, wp))
    rep = H/KH
    dqo(1:B*T*H*D) = 0.0_wp
    dSmod(1:T*T) = 0.0_wp
    do ib = 1, B
      do ih = 1, H
        kb = (ih - 1)/rep + 1
        do it = 1, T
          ! signed score, and the relu derivative taken before the clamp
          do ss = 1, it
            acc = 0.0_wp
            do id = 1, D
              acc = acc + q(ixq(T,H,D,ib,it,ih,id))*k(ixk(T,KH,D,ib,ss,kb,id))
            end do
            sc(ss) = acc*scale
            dcv(ss) = 0.0_wp
            if (sc(ss) > 0.0_wp) dcv(ss) = 1.0_wp
            if (sc(ss) < 0.0_wp) sc(ss) = 0.0_wp
          end do
          ! dP, always needed
          do ss = 1, it
            acc = 0.0_wp
            do id = 1, D
              acc = acc + dy(ixq(T,H,D,ib,it,ih,id))*v(ixk(T,KH,D,ib,ss,kb,id))
            end do
            dpv(ss) = acc
          end do
          if (mode == 2) then
            ! relu over T: ds = dP * mask / T. No denominator term.
            inv = 0.0_wp
            do ss = 1, it
              sc(ss) = sc(ss)/real(T, wp)
            end do
            ssum = 0.0_wp
          else
            ! L1: S = sum of the relu, P = r/S
            sm = 0.0_wp
            do ss = 1, it
              sm = sm + sc(ss)
            end do
            inv = 0.0_wp
            if (sm > 0.0_wp) inv = 1.0_wp/sm
            if (mode == 3) then
              ! the BLAS path forms the row sum as dP * (r/S), in its own loop
              ssum = 0.0_wp
              if (sm > 0.0_wp) then
                do ss = 1, it
                  ssum = ssum + dpv(ss)*(sc(ss)/sm)
                end do
              end if
              do ss = 1, it
                sc(ss) = sc(ss)*inv
              end do
            else
              do ss = 1, it
                sc(ss) = sc(ss)*inv
              end do
              ssum = 0.0_wp
              do ss = 1, it
                ssum = ssum + dpv(ss)*sc(ss)
              end do
            end if
          end if
          do id = 1, D
            acc = 0.0_wp
            do ss = 1, it
              if (mode == 2) then
                ds = dpv(ss)*dcv(ss)/real(T, wp)
              else
                ds = (dpv(ss) - ssum)*dcv(ss)*inv
              end if
              acc = acc + ds*k(ixk(T,KH,D,ib,ss,kb,id))
              if (ib == 1 .and. ih == 1) dSmod((it-1)*T + ss) = ds
            end do
            dqo(ixq(T,H,D,ib,it,ih,id)) = acc*scale
          end do
        end do
      end do
    end do
  end subroutine model_path

  ! -------------------------------------------------------------------------
  pure real(real64) function max_abs(a, n) result(m)
    integer, intent(in) :: n
    real(real64), intent(in) :: a(*)
    integer :: i
    m = 0.0_real64
    do i = 1, n
      m = max(m, abs(a(i)))
    end do
  end function max_abs

  pure real(real64) function dmaxq(a, b, n) result(m)
    integer, intent(in) :: n
    real(real64), intent(in) :: a(*), b(*)
    integer :: i
    m = 0.0_real64
    do i = 1, n
      m = max(m, abs(a(i) - b(i)))
    end do
  end function dmaxq

  pure real(real64) function dmaxw(a, b, n) result(m)
    integer, intent(in) :: n
    real(wp), intent(in) :: a(*)
    real(real64), intent(in) :: b(*)
    integer :: i
    m = 0.0_real64
    do i = 1, n
      m = max(m, abs(real(a(i), real64) - b(i)))
    end do
  end function dmaxw

  pure real(real64) function e3d64(a1, a2, a3, b1, b2, b3, nq, nk) result(m)
    integer, intent(in) :: nq, nk
    real(real64), intent(in) :: a1(*), a2(*), a3(*), b1(*), b2(*), b3(*)
    integer :: i
    m = 0.0_real64
    do i = 1, nq
      m = max(m, abs(a1(i) - b1(i)))
    end do
    do i = 1, nk
      m = max(m, abs(a2(i) - b2(i)))
      m = max(m, abs(a3(i) - b3(i)))
    end do
  end function e3d64

  pure real(real64) function dotp(a, b, n) result(m)
    integer, intent(in) :: n
    real(real64), intent(in) :: a(*), b(*)
    integer :: i
    m = 0.0_real64
    do i = 1, n
      m = m + a(i)*b(i)
    end do
  end function dotp

  pure real(real64) function e3max(a1, a2, a3, b1, b2, b3, nq, nk) result(m)
    integer, intent(in) :: nq, nk
    real(wp), intent(in) :: a1(*), a2(*), a3(*)
    real(real64), intent(in) :: b1(*), b2(*), b3(*)
    integer :: i
    m = 0.0_real64
    do i = 1, nq
      m = max(m, abs(real(a1(i), real64) - b1(i)))
    end do
    do i = 1, nk
      m = max(m, abs(real(a2(i), real64) - b2(i)))
      m = max(m, abs(real(a3(i), real64) - b3(i)))
    end do
  end function e3max

  pure real(real64) function e3diff(a1, a2, a3, b1, b2, b3, nq, nk) result(m)
    integer, intent(in) :: nq, nk
    real(wp), intent(in) :: a1(*), a2(*), a3(*), b1(*), b2(*), b3(*)
    integer :: i
    m = 0.0_real64
    do i = 1, nq
      m = max(m, abs(real(a1(i) - b1(i), real64)))
    end do
    do i = 1, nk
      m = max(m, abs(real(a2(i) - b2(i), real64)))
      m = max(m, abs(real(a3(i) - b3(i), real64)))
    end do
  end function e3diff

  subroutine check(cond, label)
    logical, intent(in) :: cond
    character(*), intent(in) :: label
    if (.not. cond) then
      print '(A,A)', "  FAIL: ", label
    else
      print '(A,A)', "  ok: ", label
    end if
  end subroutine check

end program attn_l1_ds_ref
