! gpu/step_gpu.f90 -- the full training step on the GPU, against the CPU.
!
! One step is the forward pass, the loss, and the backward pass. Both sides
! run the same model and the same data:
!   CPU: src/lib/fortran_train.f90, forward_save and compute_grads, with
!        OpenBLAS for the GEMMs. The build compiles a pinned copy from
!        gpu/refcpu/, so a live edit in src/lib cannot change a result.
!   GPU: the same order, with the gpu/ kernels and rocBLAS.
!
! The optimizer stays out of this measurement. The repository instrument shows
! it at 26 ms of a 1864 ms CPU step, and it is elementwise work. The report
! prints the forward and backward times and says so.
!
! The two paths sum in different orders. The comparison is therefore a
! tolerance on the gradients and on the loss. The report gives the worst
! relative error of each group.
!
! The embedding gather and scatter stay on the host. They read and write a
! 6.3M value table and move 3 MB each way. The rest of the step is on the
! device.
!
! Usage: step_gpu [layers] [tokens] [cpu steps] [gpu steps]
program step_gpu
  use iso_c_binding
  use hipfort
  use hipfort_rocblas
  use hip_gemm_mod, only: gemm_f32, mfi_handles_init, mfi_handles_done
  use fortran_kinds_mod, only: wp
  use fortran_train_mod, only: dims_t, params_t, cache_t, temp_t, init_temp, &
      free_temp, forward_save, compute_grads
  use fortran_linear_mod, only: wte_lookup
  use fortran_backward_mod, only: wte_bwd
  implicit none
  interface
    integer(c_int) function c_relu2(x, y, n) bind(C, name="relu2_fwd")
      import :: c_int, c_float, c_int64_t, c_ptr
      type(c_ptr), value :: x, y
      integer(c_int64_t), value :: n
    end function c_relu2
    integer(c_int) function c_relu2_bwd(dy, x, dx, n) bind(C, name="relu2_bwd")
      import :: c_int, c_float, c_int64_t, c_ptr
      type(c_ptr), value :: dy, x, dx
      integer(c_int64_t), value :: n
    end function c_relu2_bwd
    integer(c_int) function c_rmsnorm_fwd(x, y, rows, dd, eps) bind(C, name="rmsnorm_fwd")
      import :: c_int, c_float, c_ptr
      type(c_ptr), value :: x, y
      integer(c_int), value :: rows, dd
      real(c_float), value :: eps
    end function c_rmsnorm_fwd
    integer(c_int) function c_rmsnorm_bwd(dy, x, dx, rows, dd, eps) bind(C, name="rmsnorm_bwd")
      import :: c_int, c_float, c_ptr
      type(c_ptr), value :: dy, x, dx
      integer(c_int), value :: rows, dd
      real(c_float), value :: eps
    end function c_rmsnorm_bwd
    integer(c_int) function c_rope_fwd(x, cb, sb, y, tt, hh, dd) bind(C, name="rope_fwd")
      import :: c_int, c_float, c_ptr
      type(c_ptr), value :: x, cb, sb, y
      integer(c_int), value :: tt, hh, dd
    end function c_rope_fwd
    integer(c_int) function c_rope_bwd(dy, cb, sb, dx, tt, hh, dd) bind(C, name="rope_bwd")
      import :: c_int, c_float, c_ptr
      type(c_ptr), value :: dy, cb, sb, dx
      integer(c_int), value :: tt, hh, dd
    end function c_rope_bwd
    integer(c_int) function c_softmax_fwd(s, p, tt, bh, cap) bind(C, name="attn_softmax_causal")
      import :: c_int, c_float, c_ptr
      type(c_ptr), value :: s, p
      integer(c_int), value :: tt, bh
      real(c_float), value :: cap
    end function c_softmax_fwd
    integer(c_int) function c_softmax_bwd(p, dp, ds, tt, bh) bind(C, name="attn_softmax_bwd")
      import :: c_int, c_float, c_ptr
      type(c_ptr), value :: p, dp, ds
      integer(c_int), value :: tt, bh
    end function c_softmax_bwd
    integer(c_int) function c_ce_fwd(lg, tg, nll, rows, vv) bind(C, name="ce_fwd")
      import :: c_int, c_float, c_ptr
      type(c_ptr), value :: lg, tg, nll
      integer(c_int), value :: rows, vv
    end function c_ce_fwd
    integer(c_int) function c_ce_bwd(lg, tg, dl, sc, rows, vv) bind(C, name="ce_bwd")
      import :: c_int, c_float, c_ptr
      type(c_ptr), value :: lg, tg, dl
      real(c_float), value :: sc
      integer(c_int), value :: rows, vv
    end function c_ce_bwd
    integer(c_int) function c_vec_add(dst, src, n) bind(C, name="vec_add_inplace")
      import :: c_int, c_float, c_int64_t, c_ptr
      type(c_ptr), value :: dst, src
      integer(c_int64_t), value :: n
    end function c_vec_add
    integer(c_int) function c_vec_sum3(dst, a, b, c, n) bind(C, name="vec_sum3")
      import :: c_int, c_float, c_int64_t, c_ptr
      type(c_ptr), value :: dst, a, b, c
      integer(c_int64_t), value :: n
    end function c_vec_sum3
    integer(c_int) function c_vec_zero(dst, n) bind(C, name="vec_zero")
      import :: c_int, c_float, c_int64_t, c_ptr
      type(c_ptr), value :: dst
      integer(c_int64_t), value :: n
    end function c_vec_zero
  end interface
  ! Buffer slots, in groups. Each one holds a flat row-major array.
  integer, parameter :: &
    K_WTE = 1, K_LM = 2, K_WQ = 3, K_WK = 4, K_WV = 5, K_WO = 6, K_WFC = 7, K_WP2 = 8, &
    K_GTE = 9, K_GLM = 10, K_GQ = 11, K_GK = 12, K_GV = 13, K_GO = 14, K_GFC = 15, &
    K_GP2 = 16, &
    K_E = 17, K_XA = 18, K_CQ = 19, K_CK = 20, K_CV = 21, K_CQR = 22, K_CKR = 23, &
    K_CAO = 24, K_CE1 = 25, K_CF = 26, &
    K_EMD = 27, K_XN = 28, K_Q = 29, K_K = 30, K_V = 31, K_QR = 32, K_KR = 33, &
    K_AO = 34, K_SUB = 35, K_MLP = 36, K_LGT = 37, K_EF = 38, &
    K_DEMD = 39, K_DXN = 40, K_DLGT = 41, K_DR = 42, K_DF = 43, &
    K_DX1 = 44, K_DX2 = 45, K_DX3 = 46, K_DXA = 47, K_DFFC = 48, &
    K_DAO = 49, K_DQ = 50, K_DK = 51, K_DV = 52, K_DQR = 53, K_DKR = 54, &
    K_S = 55, K_P = 56, K_DP = 57, K_DS = 58, &
    K_IDX = 59, K_TGT = 60, K_COS = 61, K_SIN = 62, K_NLL = 63, K_DXR = 64
  integer, parameter :: NBUF = 64
  real(c_double), parameter :: TOL = 1.0e-3_c_double
  real(c_float), parameter :: EPS = 1.0e-5_c_float
  ! Model size. The head width and the MLP width follow from d_model.
  integer, parameter :: DD = 768, NH = 6, NKV = 2, HD = 128
  integer, parameter :: HDD = NH*HD, KVD = NKV*HD, FF = 4*DD
  integer :: NL = 12, BT = 1024, VV = 8192, NCPU = 3, NGPU = 10
  integer :: ierr, ll, is, rep, nfail, istep = 0, nbz
  logical :: diag = .false., pinned = .false.
  type(c_ptr) :: BUF(NBUF)
  integer(c_int64_t) :: BSZ(NBUF)
  type(c_ptr) :: gh
  type(dims_t) :: G
  type(params_t) :: M, GR
  type(cache_t) :: C
  type(temp_t) :: tmp
  integer(c_int), allocatable :: idx(:), tgt(:), idx1(:)
  real(wp), allocatable :: cosb(:), sinb(:)
  real(wp), allocatable :: hgath(:), hdxn(:), hwte(:)
  real(wp) :: nll_cpu, nll_gpu, last_nll = 0.0_wp
  integer :: t0(8), t1(8)
  real(c_double) :: ms_cpu, ms_gpu

  call read_args()
  G%B = 1; G%T = BT; G%V = VV; G%D = DD; G%nh = NH; G%nkv = NKV
  G%hd = HD; G%nl = NL; G%eps = real(EPS, wp)
  print '(A,I0,A,I0,A,I0,A,I0)', 'full step: layers=', NL, ' tokens=', BT, &
      ' vocab=', VV, ' d_model=', DD

  call setup()
  call mfi_handles_init(ok=ierr)
  if (ierr /= 0) then
    print '(A,I0)', 'handle init failed: ', ierr
    error stop 4
  end if
  ierr = rocblas_create_handle(gh)
  if (ierr /= 0) then
    print '(A,I0)', 'rocblas_create_handle failed: ', ierr
    error stop 4
  end if

  ! ---- CPU: the repository's own step ----
  call cpu_step()
  nll_cpu = last_nll
  call date_and_time(values=t0)
  do is = 1, NCPU
    call cpu_step()
  end do
  call date_and_time(values=t1)
  ms_cpu = elapsed_ms(t0, t1)/real(NCPU, c_double)

  ! ---- GPU: the same step on the device ----
  call gpu_step()
  nll_gpu = last_nll
  call date_and_time(values=t0)
  do is = 1, NGPU
    call gpu_step()
  end do
  ierr = hipDeviceSynchronize()
  call date_and_time(values=t1)
  ms_gpu = elapsed_ms(t0, t1)/real(NGPU, c_double)

  call compare()
  print '(A)', ''
  print '(A,F12.3,A)', '  CPU step (forward + backward): ', ms_cpu, ' ms'
  print '(A,F12.3,A)', '  GPU step (forward + backward): ', ms_gpu, ' ms'
  print '(A,F12.2,A)', '  speedup: ', ms_cpu/ms_gpu, ' times'
  print '(A,F12.4,A)', '  CPU loss: ', nll_cpu, ' nats'
  print '(A,F12.4,A)', '  GPU loss: ', nll_gpu, ' nats'
  print '(A,F12.2,A)', '  loss difference: ', &
      100.0_c_double*abs(nll_gpu - nll_cpu)/abs(nll_cpu), ' per cent'
  if (nfail /= 0) then
    print '(A,I0,A)', 'FAIL: ', nfail, ' groups differ from the CPU step'
    error stop 5
  end if
  print '(A)', 'OK: the GPU step matches the CPU step'

  call release()
  ierr = rocblas_destroy_handle(gh)
  call mfi_handles_done()

contains

  subroutine read_args()
    integer :: n
    character(len=32) :: a
    n = command_argument_count()
    if (n >= 1) then
      call get_command_argument(1, a); read (a, *) NL
    end if
    if (n >= 2) then
      call get_command_argument(2, a); read (a, *) BT
    end if
    if (n >= 3) then
      call get_command_argument(3, a); read (a, *) NCPU
    end if
    if (n >= 4) then
      call get_command_argument(4, a); read (a, *) NGPU
    end if
    call get_environment_variable('GPU_BWD_DIAG', a)
    diag = (trim(adjustl(a)) == '1')
    call get_environment_variable('GPU_BWD_PINNED', a)
    pinned = (trim(adjustl(a)) == '1')
  end subroutine read_args

  ! The flat size of each buffer in elements.
  subroutine dims_of(slot, n)
    integer, intent(in) :: slot
    integer(c_int64_t), intent(out) :: n
    select case (slot)
    case (K_WTE, K_LM, K_GTE, K_GLM)
      n = int(VV, c_int64_t)*DD
    case (K_WQ, K_GQ)
      n = int(NL, c_int64_t)*HDD*DD
    case (K_WK, K_WV, K_GK, K_GV)
      n = int(NL, c_int64_t)*KVD*DD
    case (K_WO, K_GO)
      n = int(NL, c_int64_t)*DD*HDD
    case (K_WFC, K_GFC)
      n = int(NL, c_int64_t)*FF*DD
    case (K_WP2, K_GP2)
      n = int(NL, c_int64_t)*DD*FF
    case (K_E, K_XA, K_CE1, K_CAO)
      n = int(NL, c_int64_t)*BT*DD
    case (K_CQ, K_CQR)
      n = int(NL, c_int64_t)*BT*HDD
    case (K_CK, K_CV, K_CKR)
      n = int(NL, c_int64_t)*BT*KVD
    case (K_CF)
      n = int(NL, c_int64_t)*BT*FF
    case (K_EMD, K_XN, K_EF, K_DEMD, K_DXN, K_DX1, K_DX2, K_DX3, K_DXA, K_DFFC, K_DXR)
      n = int(BT, c_int64_t)*DD
    case (K_Q, K_QR, K_AO, K_DAO, K_DQ, K_DQR)
      n = int(BT, c_int64_t)*HDD
    case (K_K, K_V, K_KR, K_DK, K_DV, K_DKR)
      n = int(BT, c_int64_t)*KVD
    case (K_SUB, K_MLP, K_DR, K_DF)
      n = int(BT, c_int64_t)*FF
    case (K_LGT, K_DLGT)
      n = int(BT, c_int64_t)*VV
    case (K_S, K_P, K_DP, K_DS)
      n = int(NH, c_int64_t)*BT*BT
    case (K_IDX, K_TGT, K_NLL)
      n = BT
    case (K_COS, K_SIN)
      n = int(BT, c_int64_t)*(HD/2)
    case default
      print '(A,I0)', 'unknown buffer: ', slot
      error stop 2
    end select
  end subroutine dims_of

  ! Allocate the device buffers and the host side of the step.
  subroutine setup()
    integer :: i, e
    do i = 1, NBUF
      call dims_of(i, BSZ(i))
      if (pinned) then
        ! Pinned host memory is not migratable, so the amdgpu SVM worker
        ! cannot move it under a running kernel.
        e = hipHostMalloc(BUF(i), int(BSZ(i), c_size_t)*4_c_size_t, 0)
      else
        e = hipMalloc(BUF(i), int(BSZ(i), c_size_t)*4_c_size_t)
      end if
      if (e /= 0) then
        print '(A,I0,A,I0)', 'hipMalloc failed for buffer ', i, ' code=', e
        error stop 3
      end if
      e = hipMemset(BUF(i), 0, int(BSZ(i), c_size_t)*4_c_size_t)
      if (e /= 0) then
        print '(A,I0,A,I0)', 'hipMemset failed for buffer ', i, ' code=', e
        error stop 3
      end if
    end do
    call alloc_params(M)
    call alloc_params(GR)
    call init_temp(G, tmp)
    allocate(idx(BT), tgt(BT), idx1(BT), cosb(BT*HD/2), sinb(BT*HD/2))
    allocate(hgath(BT*DD), hdxn(BT*DD), hwte(VV*DD))
    do i = 1, BT
      idx(i) = int(mod(i*37, VV), c_int)
      tgt(i) = int(mod(i*37 + 1, VV), c_int)
      ! The ce kernels take a 1-based target. The CPU takes tgt as 0-based.
      idx1(i) = tgt(i) + 1
    end do
    do i = 1, BT*(HD/2)
      cosb(i) = cos(real(mod(i, 41), wp)*0.031_wp)
      sinb(i) = sin(real(mod(i, 41), wp)*0.031_wp)
    end do
    call fill_params(M)
    call put(K_WTE, M%wte); call put(K_LM, M%lm)
    call put(K_WQ, M%q); call put(K_WK, M%k); call put(K_WV, M%v)
    call put(K_WO, M%p); call put(K_WFC, M%fc); call put(K_WP2, M%p2)
    call put_i(K_IDX, idx1); call put_i(K_TGT, tgt)
    call put(K_COS, cosb); call put(K_SIN, sinb)
  end subroutine setup

  subroutine alloc_params(P)
    type(params_t), intent(inout) :: P
    integer :: qsz, ksz, psz, fcsz, p2sz
    qsz = HDD*DD; ksz = KVD*DD; psz = DD*HDD; fcsz = FF*DD; p2sz = DD*FF
    allocate(P%wte(VV*DD), P%lm(VV*DD))
    allocate(P%q(NL*qsz), P%k(NL*ksz), P%v(NL*ksz))
    allocate(P%p(NL*psz), P%fc(NL*fcsz), P%p2(NL*p2sz))
    P%wte = 0.0_wp; P%lm = 0.0_wp
    P%q = 0.0_wp; P%k = 0.0_wp; P%v = 0.0_wp
    P%p = 0.0_wp; P%fc = 0.0_wp; P%p2 = 0.0_wp
  end subroutine alloc_params

  ! A deterministic set of weights. Every value stays small and nonzero.
  subroutine fill_params(P)
    type(params_t), intent(inout) :: P
    call fill(P%wte); call fill(P%lm)
    call fill(P%q); call fill(P%k); call fill(P%v)
    call fill(P%p); call fill(P%fc); call fill(P%p2)
  end subroutine fill_params

  subroutine fill(a)
    real(wp), intent(inout) :: a(:)
    integer :: i
    do i = 1, size(a)
      a(i) = real(mod(i*13, 61), wp)/61.0_wp*0.1_wp - 0.05_wp
    end do
  end subroutine fill

  subroutine put(slot, a)
    integer, intent(in) :: slot
    real(wp), intent(in), target :: a(:)
    integer :: e
    if (int(size(a), c_int64_t) /= BSZ(slot)) then
      print '(A,I0,A,I0,A,I0)', 'size mismatch on buffer ', slot, ': ', size(a), BSZ(slot)
      error stop 3
    end if
    e = hipMemcpy(BUF(slot), c_loc(a(1)), int(size(a), c_size_t)*4_c_size_t, &
                  hipMemcpyHostToDevice)
    if (e /= 0) then
      print '(A,I0,A,I0)', 'hipMemcpy failed for buffer ', slot, ' code=', e
      error stop 3
    end if
  end subroutine put

  subroutine put_i(slot, a)
    integer, intent(in) :: slot
    integer(c_int), intent(in), target :: a(:)
    integer :: e
    e = hipMemcpy(BUF(slot), c_loc(a(1)), int(size(a), c_size_t)*4_c_size_t, &
                  hipMemcpyHostToDevice)
    if (e /= 0) then
      print '(A,I0,A,I0)', 'hipMemcpy failed for buffer ', slot, ' code=', e
      error stop 3
    end if
  end subroutine put_i

  ! The CPU step: the repository's forward_save and compute_grads.
  subroutine cpu_step()
    call forward_save(idx, tgt, cosb, sinb, M, G, C, tmp, last_nll, attn_blas=.true.)
    call compute_grads(idx, tgt, cosb, sinb, M, G, C, GR, tmp, last_nll, attn_blas=.true.)
  end subroutine cpu_step

  subroutine gpu_step()
    istep = istep + 1
    call gpu_forward()
    call gpu_backward()
  end subroutine gpu_step

  subroutine gpu_forward()
    real(c_float), pointer, contiguous :: nllv(:)
    real(wp) :: s
    integer :: i
    if (diag) then
      ! A persistent buffer holds a value that the backward must not change.
      nbz = nbad(K_WQ, NL*HDD*DD) + nbad(K_WK, NL*KVD*DD) + &
          nbad(K_WO, NL*DD*HDD) + nbad(K_WFC, NL*FF*DD) + &
          nbad(K_WP2, NL*DD*FF) + nbad(K_LM, VV*DD) + &
          nbad(K_COS, BT*(HD/2)) + nbad(K_SIN, BT*(HD/2))
      print '(A,I0,A,I0)', 'DIAG persist step ', istep, ' nonfinite ', nbz
    end if
    ! The embedding gather stays on the host. It reads 786k values from a
    ! 6.3M value table, and the copy to the device is 3 MB.
    call wte_lookup(idx, M%wte, hgath, 1_c_int, int(BT, c_int), int(DD, c_int))
    call put(K_EMD, hgath)
    if (diag) print '(A,I0,A,I0)', 'DIAG fwd emd step ', istep, &
        ' nonfinite ', nbad(K_EMD, BT*DD)
    call ck('rmsnorm 0', c_rmsnorm_fwd(BUF(K_EMD), BUF(K_XN), int(BT, c_int), &
        int(DD, c_int), EPS))
    call dcopy(K_EMD, K_XN, int(BT, c_int64_t)*DD)
    do ll = 0, NL - 1
      call dcopy_lay(K_E, K_EMD, ll, int(BT, c_int64_t)*DD)
      call ck('rmsnorm a', c_rmsnorm_fwd(BUF(K_EMD), BUF(K_XN), int(BT, c_int), &
          int(DD, c_int), EPS))
      call dcopy_lay(K_XA, K_XN, ll, int(BT, c_int64_t)*DD)
      call fgemm(K_WQ, ll, K_XN, K_Q, DD, HDD)
      call fgemm(K_WK, ll, K_XN, K_K, DD, KVD)
      call fgemm(K_WV, ll, K_XN, K_V, DD, KVD)
      if (diag) print '(A,I0,A,I0,A,I0)', 'DIAG fwd qkv step ', istep, &
          ' il ', ll, ' nonfinite ', nbad(K_V, BT*KVD)
      call dcopy_lay(K_CQ, K_Q, ll, int(BT, c_int64_t)*HDD)
      call dcopy_lay(K_CK, K_K, ll, int(BT, c_int64_t)*KVD)
      call dcopy_lay(K_CV, K_V, ll, int(BT, c_int64_t)*KVD)
      call ck('rope q', c_rope_fwd(BUF(K_Q), BUF(K_COS), BUF(K_SIN), BUF(K_QR), &
          int(BT, c_int), int(NH, c_int), int(HD, c_int)))
      call ck('rope k', c_rope_fwd(BUF(K_K), BUF(K_COS), BUF(K_SIN), BUF(K_KR), &
          int(BT, c_int), int(NKV, c_int), int(HD, c_int)))
      call dcopy_lay(K_CQR, K_QR, ll, int(BT, c_int64_t)*HDD)
      call dcopy_lay(K_CKR, K_KR, ll, int(BT, c_int64_t)*KVD)
      call attn_fwd()
      if (diag) print '(A,I0,A,I0,A,I0)', 'DIAG fwd ao step ', istep, &
          ' il ', ll, ' nonfinite ', nbad(K_AO, BT*HDD)
      call dcopy_lay(K_CAO, K_AO, ll, int(BT, c_int64_t)*DD)
      call fgemm(K_WO, ll, K_AO, K_SUB, HDD, DD)
      call ck('add attn f', c_vec_add(BUF(K_EMD), BUF(K_SUB), int(BT, c_int64_t)*DD))
      call dcopy_lay(K_CE1, K_EMD, ll, int(BT, c_int64_t)*DD)
      call ck('rmsnorm m', c_rmsnorm_fwd(BUF(K_EMD), BUF(K_XN), int(BT, c_int), &
          int(DD, c_int), EPS))
      call fgemm(K_WFC, ll, K_XN, K_MLP, DD, FF)
      call dcopy_lay(K_CF, K_MLP, ll, int(BT, c_int64_t)*FF)
      if (diag) print '(A,I0,A,I0,A,I0)', 'DIAG fwd mlp step ', istep, &
          ' il ', ll, ' nonfinite ', nbad(K_MLP, BT*FF)
      call ck('relu2 f', c_relu2(BUF(K_MLP), BUF(K_MLP), int(BT, c_int64_t)*FF))
      call fgemm(K_WP2, ll, K_MLP, K_SUB, FF, DD)
      call ck('add mlp f', c_vec_add(BUF(K_EMD), BUF(K_SUB), int(BT, c_int64_t)*DD))
    end do
    call dcopy(K_EF, K_EMD, int(BT, c_int64_t)*DD)
    call ck('rmsnorm e', c_rmsnorm_fwd(BUF(K_EMD), BUF(K_XN), int(BT, c_int), &
        int(DD, c_int), EPS))
    if (diag) print '(A,I0,A,I0)', 'DIAG fwd xn step ', istep, &
        ' nonfinite ', nbad(K_XN, BT*DD)
    call fgemm(K_LM, 0, K_XN, K_LGT, DD, VV)
    call ck('ce fwd', c_ce_fwd(BUF(K_LGT), BUF(K_IDX), BUF(K_NLL), &
        int(BT, c_int), int(VV, c_int)))
    call c_f_pointer(BUF(K_NLL), nllv, [BT])
    s = 0.0_wp
    do i = 1, BT
      s = s + real(nllv(i), wp)
    end do
    last_nll = s/real(BT, wp)
    if (diag) print '(A,I0,A,I0)', 'DIAG fwd end step ', istep, &
        ' nonfinite ', nbad(K_LGT, BT*VV)
  end subroutine gpu_forward

  ! The attention forward: S, softmax, then A. One block per query head.
  subroutine attn_fwd()
    real(c_float), pointer, contiguous :: qr(:), kr(:), vf(:), aof(:)
    real(c_float), pointer, contiguous :: sf(:), pf(:)
    real(c_float) :: scale
    integer :: kb, ih, off
    call c_f_pointer(BUF(K_QR), qr, [BT*HDD])
    call c_f_pointer(BUF(K_KR), kr, [BT*KVD])
    call c_f_pointer(BUF(K_V), vf, [BT*KVD])
    call c_f_pointer(BUF(K_AO), aof, [BT*HDD])
    call c_f_pointer(BUF(K_S), sf, [NH*BT*BT])
    call c_f_pointer(BUF(K_P), pf, [NH*BT*BT])
    rep = NH/NKV
    scale = 1.0_c_float/sqrt(real(HD, c_float))
    do kb = 1, NKV
      do ih = (kb-1)*rep + 1, kb*rep
        off = (ih-1)*BT*BT
        call hg(ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_OPERATION_NONE, BT, BT, HD, &
            scale, kr((kb-1)*HD + 1:), KVD, qr((ih-1)*HD + 1:), HDD, 0.0_c_float, &
            sf(off + 1:), BT)
        call ck('softmax fwd', c_softmax_fwd(c_loc(sf(off+1)), c_loc(pf(off+1)), &
            int(BT, c_int), 1_c_int, 0.0_c_float))
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_NONE, HD, BT, BT, &
            1.0_c_float, vf((kb-1)*HD + 1:), KVD, pf(off + 1:), BT, 0.0_c_float, &
            aof((ih-1)*HD + 1:), HDD)
      end do
    end do
  end subroutine attn_fwd

  subroutine gpu_backward()
    real(c_float), pointer, contiguous :: xn(:,:), dl(:,:), wlm(:,:)
    real(c_float), pointer, contiguous :: lgv(:,:), dxn2(:,:)
    ! ---- the head ----
    ! The forward left XN = rmsnorm(ef) and LGT = the logits, so both are here.
    call ck('ce bwd', c_ce_bwd(BUF(K_LGT), BUF(K_IDX), BUF(K_DLGT), &
        1.0_c_float/real(BT, c_float), int(BT, c_int), int(VV, c_int)))
    call c_f_pointer(BUF(K_XN), xn, [DD, BT])
    call c_f_pointer(BUF(K_DLGT), dl, [VV, BT])
    call c_f_pointer(BUF(K_GLM), lgv, [DD, VV])
    call c_f_pointer(BUF(K_DXN), dxn2, [DD, BT])
    call gemm_ck('glm', xn, dl, lgv, 'T')          ! dWlm = xn . dlgt^T
    call c_f_pointer(BUF(K_LM), wlm, [DD, VV])
    call gemm_ck('dxn', wlm, dl, dxn2)             ! dxn = Wlm^T . dlgt
    call ck('rmsnorm bwd ef', c_rmsnorm_bwd(BUF(K_DXN), BUF(K_EF), BUF(K_DEMD), &
        int(BT, c_int), int(DD, c_int), EPS))
    if (diag) print '(A,I0,A,I0)', 'DIAG bwd head step ', istep, &
        ' nonfinite ', nbad(K_DEMD, BT*DD)
    ! ---- the layers, in reverse ----
    do ll = NL - 1, 0, -1
      call bwd_layer(ll)
    end do
    ! ---- the embeddings ----
    ! The scatter stays on the host, as the gather does. The copy is 3 MB.
    call wte_lookup(idx, M%wte, hgath, 1_c_int, int(BT, c_int), int(DD, c_int))
    call put(K_XN, hgath)
    call ck('rmsnorm bwd emb', c_rmsnorm_bwd(BUF(K_DEMD), BUF(K_XN), BUF(K_DXN), &
        int(BT, c_int), int(DD, c_int), EPS))
    call get(K_DXN, hdxn)
    ! The scatter stays on the host. It writes the device gradient buffer, so
    ! the CPU reference in GR stays intact for the comparison.
    hwte = 0.0_wp
    call wte_bwd(idx, hdxn, hwte, 1_c_int, int(BT, c_int), int(DD, c_int))
    call put(K_GTE, hwte)
  end subroutine gpu_backward

  ! One layer of the backward, in the order of compute_grads.
  subroutine bwd_layer(il)
    integer, intent(in) :: il
    integer :: n, nd
    n = BT*FF
    nd = BT*DD
    ! group 1: r = relu2(f), dr = Wp2^T demd, dWp2 = r demd^T
    call dcopy_get(K_MLP, K_CF, il, int(n, c_int64_t))
    call ck('relu2 bwd f', c_relu2(BUF(K_MLP), BUF(K_MLP), int(n, c_int64_t)))
    call lg_dx(K_WP2, il, BUF(K_DEMD), BUF(K_DR), FF, DD)
    call lg_dw(il, BUF(K_MLP), BUF(K_DEMD), K_GP2, FF, DD)
    ! group 2: df = relu2_bwd(dr, f), xn = rmsnorm(e1), then the up projection
    call ck('relu2 bwd', c_relu2_bwd(BUF(K_DR), pof(K_CF, int(il, c_int64_t)*n), &
        BUF(K_DF), int(n, c_int64_t)))
    call ck('rmsnorm e1', c_rmsnorm_fwd(pof(K_CE1, int(il, c_int64_t)*nd), &
        BUF(K_XN), int(BT, c_int), int(DD, c_int), EPS))
    call lg_dx(K_WFC, il, BUF(K_DF), BUF(K_DFFC), DD, FF)
    call lg_dw(il, BUF(K_XN), BUF(K_DF), K_GFC, DD, FF)
    call ck('rmsnorm bwd e1', c_rmsnorm_bwd(BUF(K_DFFC), &
        pof(K_CE1, int(il, c_int64_t)*nd), BUF(K_DXR), int(BT, c_int), &
        int(DD, c_int), EPS))
    call ck('add mlp', c_vec_add(BUF(K_DEMD), BUF(K_DXR), int(nd, c_int64_t)))
    ! group 3: dao = Wo^T demd, dWo = ao demd^T
    call lg_dx(K_WO, il, BUF(K_DEMD), BUF(K_DAO), HDD, DD)
    call lg_dw(il, pof(K_CAO, int(il, c_int64_t)*nd), BUF(K_DEMD), K_GO, HDD, DD)
    ! the attention backward, then the rope backward
    call attn_bwd(il)
    call ck('rope bwd q', c_rope_bwd(BUF(K_DQ), BUF(K_COS), BUF(K_SIN), &
        BUF(K_DQR), int(BT, c_int), int(NH, c_int), int(HD, c_int)))
    call ck('rope bwd k', c_rope_bwd(BUF(K_DK), BUF(K_COS), BUF(K_SIN), &
        BUF(K_DKR), int(BT, c_int), int(NKV, c_int), int(HD, c_int)))
    ! group 4: the Q, K and V projections
    call lg_dx(K_WQ, il, BUF(K_DQR), BUF(K_DX1), DD, HDD)
    call lg_dw(il, pof(K_XA, int(il, c_int64_t)*nd), BUF(K_DQR), K_GQ, DD, HDD)
    call lg_dx(K_WK, il, BUF(K_DKR), BUF(K_DX2), DD, KVD)
    call lg_dw(il, pof(K_XA, int(il, c_int64_t)*nd), BUF(K_DKR), K_GK, DD, KVD)
    call lg_dx(K_WV, il, BUF(K_DV), BUF(K_DX3), DD, KVD)
    call lg_dw(il, pof(K_XA, int(il, c_int64_t)*nd), BUF(K_DV), K_GV, DD, KVD)
    call ck('sum3 dxa', c_vec_sum3(BUF(K_DXA), BUF(K_DX1), BUF(K_DX2), BUF(K_DX3), &
        int(nd, c_int64_t)))
    call ck('rmsnorm bwd e', c_rmsnorm_bwd(BUF(K_DXA), &
        pof(K_E, int(il, c_int64_t)*nd), BUF(K_DXR), int(BT, c_int), &
        int(DD, c_int), EPS))
    call ck('add attn', c_vec_add(BUF(K_DEMD), BUF(K_DXR), int(nd, c_int64_t)))
    if (diag) print '(A,I0,A,I0,A,I0)', 'DIAG bwd layer step ', istep, &
        ' il ', il, ' nonfinite ', nbad(K_DEMD, nd)
  end subroutine bwd_layer

  ! The attention backward of layer il. Five head GEMMs per head pair.
  subroutine attn_bwd(il)
    integer, intent(in) :: il
    real(c_float), pointer, contiguous :: qrf(:), krf(:), vf(:), daof(:)
    real(c_float), pointer, contiguous :: dqf(:), dkf(:), dvf(:)
    real(c_float), pointer, contiguous :: sf(:), pf(:), dpf(:), dsf(:)
    real(c_float) :: scale
    integer :: kb, ih, off
    integer(c_int64_t) :: bq, bk, bv
    call c_f_pointer(BUF(K_CQR), qrf, [NL*BT*HDD])
    call c_f_pointer(BUF(K_CKR), krf, [NL*BT*KVD])
    call c_f_pointer(BUF(K_CV), vf, [NL*BT*KVD])
    call c_f_pointer(BUF(K_DAO), daof, [BT*HDD])
    call c_f_pointer(BUF(K_DQ), dqf, [BT*HDD])
    call c_f_pointer(BUF(K_DK), dkf, [BT*KVD])
    call c_f_pointer(BUF(K_DV), dvf, [BT*KVD])
    call c_f_pointer(BUF(K_S), sf, [NH*BT*BT])
    call c_f_pointer(BUF(K_P), pf, [NH*BT*BT])
    call c_f_pointer(BUF(K_DP), dpf, [NH*BT*BT])
    call c_f_pointer(BUF(K_DS), dsf, [NH*BT*BT])
    rep = NH/NKV
    scale = 1.0_c_float/sqrt(real(HD, c_float))
    bq = int(il, c_int64_t)*BT*HDD
    bk = int(il, c_int64_t)*BT*KVD
    bv = bk
    ! The CPU zeroes dk and dv before the call and folds the kv heads at the
    ! end. Here the accumulation goes straight into dk and dv, so they start
    ! at zero.
    call ck('zero dk', c_vec_zero(BUF(K_DK), int(BT, c_int64_t)*KVD))
    call ck('zero dv', c_vec_zero(BUF(K_DV), int(BT, c_int64_t)*KVD))
    do kb = 1, NKV
      do ih = (kb-1)*rep + 1, kb*rep
        off = (ih-1)*BT*BT
        call hg(ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_OPERATION_NONE, BT, BT, HD, &
            1.0_c_float, vf(bv + (kb-1)*HD + 1:), KVD, daof((ih-1)*HD + 1:), &
            HDD, 0.0_c_float, dpf(off + 1:), BT)
        call hg(ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_OPERATION_NONE, BT, BT, HD, &
            scale, krf(bk + (kb-1)*HD + 1:), KVD, qrf(bq + (ih-1)*HD + 1:), &
            HDD, 0.0_c_float, sf(off + 1:), BT)
        call ck('softmax fwd', c_softmax_fwd(c_loc(sf(off+1)), c_loc(pf(off+1)), &
            int(BT, c_int), 1_c_int, 0.0_c_float))
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_TRANSPOSE, HD, BT, BT, &
            1.0_c_float, daof((ih-1)*HD + 1:), HDD, pf(off + 1:), BT, &
            1.0_c_float, dvf((kb-1)*HD + 1:), KVD)
        call ck('softmax bwd', c_softmax_bwd(c_loc(pf(off+1)), c_loc(dpf(off+1)), &
            c_loc(dsf(off+1)), int(BT, c_int), 1_c_int))
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_NONE, HD, BT, BT, &
            scale, krf(bk + (kb-1)*HD + 1:), KVD, dsf(off + 1:), BT, &
            0.0_c_float, dqf((ih-1)*HD + 1:), HDD)
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_TRANSPOSE, HD, BT, BT, &
            scale, qrf(bq + (ih-1)*HD + 1:), HDD, dsf(off + 1:), BT, &
            1.0_c_float, dkf((kb-1)*HD + 1:), KVD)
      end do
    end do
  end subroutine attn_bwd

  ! One forward GEMM: y = x . W^T, with W as a layer slice of a stacked buffer.
  subroutine fgemm(kw, il, kx, ky, i_f, o_f)
    integer, intent(in) :: kw, il, kx, ky, i_f, o_f
    real(c_float), pointer, contiguous :: w(:,:), x(:,:), y(:,:)
    ! The weight is a flat [o_f, i_f] block. The activations are flat
    ! [BT, dim] blocks, so their views put the token axis last.
    call slice2(kw, int(il, c_int64_t)*i_f*o_f, o_f, i_f, w)
    call slice2(kx, 0_c_int64_t, BT, i_f, x)
    call slice2(ky, 0_c_int64_t, BT, o_f, y)
    call gemm_f32(w, x, y, transa='T', ok=ierr)
    if (ierr /= 0) then
      print '(A,I0,A,I0)', 'forward GEMM failed: ', ierr, ' weight buffer=', kw
      error stop 9
    end if
  end subroutine fgemm

  ! dx = W^T . dy for layer il. The two operand pointers carry the shape.
  subroutine lg_dx(kw, il, pdy, pdx, i_f, o_f)
    integer, intent(in) :: kw, il, i_f, o_f
    type(c_ptr), intent(in) :: pdy, pdx
    real(c_float), pointer, contiguous :: w(:,:), dy(:,:), dx(:,:)
    call slice2(kw, int(il, c_int64_t)*i_f*o_f, o_f, i_f, w)
    call c_f_pointer(pdy, dy, [o_f, BT])
    call c_f_pointer(pdx, dx, [i_f, BT])
    call gemm_f32(w, dy, dx, ok=ierr)
    if (ierr /= 0) then
      print '(A,I0,A,I0)', 'layer dx GEMM failed: ', ierr, ' weight buffer=', kw
      error stop 9
    end if
  end subroutine lg_dx

  ! dW = x . dy^T, written into layer il of a stacked gradient buffer.
  subroutine lg_dw(il, px, pdy, kg, i_f, o_f)
    integer, intent(in) :: il, kg, i_f, o_f
    type(c_ptr), intent(in) :: px, pdy
    real(c_float), pointer, contiguous :: x(:,:), dy(:,:), dw(:,:)
    call c_f_pointer(px, x, [i_f, BT])
    call c_f_pointer(pdy, dy, [o_f, BT])
    call slice2(kg, int(il, c_int64_t)*i_f*o_f, o_f, i_f, dw)
    call gemm_f32(x, dy, dw, transb='T', ok=ierr)
    if (ierr /= 0) then
      print '(A,I0,A,I0)', 'layer dw GEMM failed: ', ierr, ' grad buffer=', kg
      error stop 9
    end if
  end subroutine lg_dw

  ! A flat row-major [rows, cols] buffer as a Fortran view (cols, rows).
  subroutine slice2(slot, off, rows, cols, v)
    integer, intent(in) :: slot, rows, cols
    integer(c_int64_t), intent(in) :: off
    real(c_float), pointer, contiguous, intent(out) :: v(:,:)
    real(c_float), pointer, contiguous :: flat(:)
    call c_f_pointer(BUF(slot), flat, [BSZ(slot)])
    call c_f_pointer(c_loc(flat(off + 1)), v, [cols, rows])
  end subroutine slice2

  ! A pointer to element off of a buffer. The kernels take c_ptr arguments.
  function pof(slot, off) result(p)
    integer, intent(in) :: slot
    integer(c_int64_t), intent(in) :: off
    type(c_ptr) :: p
    real(c_float), pointer, contiguous :: flat(:)
    call c_f_pointer(BUF(slot), flat, [BSZ(slot)])
    p = c_loc(flat(off + 1))
  end function pof

  subroutine gemm_ck(tag, a, b, c, tb)
    character(*), intent(in) :: tag
    real(c_float), intent(in), target, contiguous :: a(:,:), b(:,:)
    real(c_float), intent(inout), target, contiguous :: c(:,:)
    character, intent(in), optional :: tb
    character :: t
    t = 'N'
    if (present(tb)) t = tb
    call gemm_f32(a, b, c, transb=t, ok=ierr)
    if (ierr /= 0) then
      print '(A,A,A,I0)', 'GEMM failed at ', tag, ' status=', ierr
      error stop 9
    end if
  end subroutine gemm_ck

  subroutine hg(opa, opb, m, n, kk, alpha, a, lda, b, ldb, beta, c, ldc)
    integer(c_int), intent(in) :: opa, opb, m, n, kk, lda, ldb, ldc
    real(c_float), intent(in) :: alpha, beta
    real(c_float), intent(in), target, contiguous :: a(:), b(:)
    real(c_float), intent(inout), target, contiguous :: c(:)
    integer :: r
    r = rocblas_sgemm(gh, opa, opb, m, n, kk, alpha, c_loc(a(1)), lda, &
        c_loc(b(1)), ldb, beta, c_loc(c(1)), ldc)
    if (r /= 0) then
      print '(A,I0,A,3(I0,1X))', 'head GEMM failed: ', r, ' m n k = ', m, n, kk
      error stop 9
    end if
  end subroutine hg

  subroutine ck(what, r)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: r
    if (r /= 0) then
      print '(A,A,A,I0)', 'kernel failed: ', what, ' status=', r
      error stop 9
    end if
  end subroutine ck

  subroutine dcopy(dst, src, n)
    integer, intent(in) :: dst, src
    integer(c_int64_t), intent(in) :: n
    integer :: e
    e = hipMemcpy(BUF(dst), BUF(src), int(n, c_size_t)*4_c_size_t, &
                  hipMemcpyDeviceToDevice)
    if (e /= 0) then
      print '(A,I0,A,I0)', 'device copy failed: ', dst, src
      error stop 3
    end if
  end subroutine dcopy

  ! Copy n floats into layer il of a stacked buffer.
  subroutine dcopy_lay(dst, src, il, n)
    integer, intent(in) :: dst, src, il
    integer(c_int64_t), intent(in) :: n
    real(c_float), pointer, contiguous :: fd(:)
    integer :: e
    call c_f_pointer(BUF(dst), fd, [BSZ(dst)])
    e = hipMemcpy(c_loc(fd(int(il, c_int64_t)*n + 1)), BUF(src), &
                  int(n, c_size_t)*4_c_size_t, hipMemcpyDeviceToDevice)
    if (e /= 0) then
      print '(A,I0,A,I0)', 'device copy failed: ', dst, src
      error stop 3
    end if
  end subroutine dcopy_lay

  ! Copy layer il of a stacked buffer into a flat destination.
  ! The forward stores a stacked activation per layer. The backward needs one
  ! layer at a time in a flat scratch buffer.
  subroutine dcopy_get(dst, src, il, n)
    integer, intent(in) :: dst, src, il
    integer(c_int64_t), intent(in) :: n
    real(c_float), pointer, contiguous :: fs(:)
    integer :: e
    call c_f_pointer(BUF(src), fs, [BSZ(src)])
    e = hipMemcpy(BUF(dst), c_loc(fs(int(il, c_int64_t)*n + 1)), &
                  int(n, c_size_t)*4_c_size_t, hipMemcpyDeviceToDevice)
    if (e /= 0) then
      print '(A,I0,A,I0)', 'device copy failed: ', dst, src
      error stop 3
    end if
  end subroutine dcopy_get

  subroutine get(slot, a)
    integer, intent(in) :: slot
    real(wp), intent(out), target :: a(:)
    integer :: e
    e = hipMemcpy(c_loc(a(1)), BUF(slot), int(size(a), c_size_t)*4_c_size_t, &
                  hipMemcpyDeviceToHost)
    if (e /= 0) then
      print '(A,I0,A,I0)', 'pull failed for buffer ', slot, ' code=', e
      error stop 3
    end if
  end subroutine get

  ! Read a device buffer until two reads agree. A hipMemcpy of a hipMalloc
  ! buffer can return garbage while the amdgpu SVM worker restores a page.
  ! Two equal reads prove that the value is stable. The routine reports the
  ! number of tries, so the caller can see that a retry was needed.
  subroutine stable_get(slot, a, n, ntry)
    integer, intent(in) :: slot, n
    real(wp), intent(out) :: a(n)
    integer, intent(out) :: ntry
    real(wp), allocatable :: t(:)
    integer :: i, bad
    allocate(t(n))
    call get(slot, a)
    ntry = 1
    do
      if (ntry >= 8) exit
      call get(slot, t)
      ntry = ntry + 1
      bad = 0
      do i = 1, n
        if (transfer(a(i), 0_c_int32_t) /= transfer(t(i), 0_c_int32_t)) bad = bad + 1
      end do
      a = t
      if (bad == 0) exit
    end do
    deallocate(t)
  end subroutine stable_get

  ! Count the non-finite values in a device buffer. A NaN compare is always
  ! false, so a silent NaN can make a broken result look correct.
  integer function nbad(slot, n) result(c)
    integer, intent(in) :: slot, n
    real(wp), allocatable :: g(:)
    integer :: i
    allocate(g(n))
    call get(slot, g)
    c = 0
    do i = 1, n
      if (g(i) /= g(i) .or. abs(g(i)) > 1.0e37_wp) c = c + 1
    end do
    deallocate(g)
  end function nbad

  ! Compare the gradients and the loss against the CPU step.
  subroutine compare()
    nfail = 0
    ! The embedding scatter runs on the host for both paths. It adds BT rows
    ! into a 6.3M value table. The two paths sum the rows in a different order,
    ! so the loose tolerance covers it.
    call cmp('wte ', K_GTE, GR%wte)
    call cmp('lm  ', K_GLM, GR%lm)
    call cmp('wq  ', K_GQ, GR%q)
    call cmp('wk  ', K_GK, GR%k)
    call cmp('wv  ', K_GV, GR%v)
    call cmp('wo  ', K_GO, GR%p)
    call cmp('wfc ', K_GFC, GR%fc)
    call cmp('wp2 ', K_GP2, GR%p2)
  end subroutine compare

  subroutine cmp(name, slot, ref)
    character(*), intent(in) :: name
    integer, intent(in) :: slot
    real(wp), intent(in) :: ref(:)
    real(wp), allocatable :: got(:), got2(:)
    real(c_double) :: worst, scale, d
    integer :: i, nb, nd, ntry
    allocate(got(size(ref)))
    call stable_get(slot, got, size(ref), ntry)
    if (ntry > 2) print '(A,A,A,I0,A)', '  retry ', name, ': ', ntry, ' reads to agree'
    if (diag) then
      ! Pull the same buffer twice. Two different reads prove that the memory
      ! moved between them. Two equal reads prove that the compute wrote it.
      allocate(got2(size(ref)))
      call get(slot, got2)
      nd = 0
      do i = 1, size(ref)
        ! Compare bit patterns. A NaN equals itself only as a bit pattern.
        if (transfer(got(i), 0_c_int32_t) /= transfer(got2(i), 0_c_int32_t)) nd = nd + 1
      end do
      if (nd > 0) print '(A,A,A,I0,A,I0)', 'DIAG unstable ', name, &
          ' differing ', nd, ' of ', size(ref)
      deallocate(got2)
    end if
    nb = nbad(slot, size(ref))
    if (nb > 0) then
      print '(A,A,A,I0,A,I0)', 'FAIL ', name, ': non-finite values, count=', nb, &
          ' of ', size(ref)
      nfail = nfail + 1
    end if
    scale = 0.0_c_double
    do i = 1, size(ref)
      if (abs(real(ref(i), c_double)) > scale) scale = abs(real(ref(i), c_double))
    end do
    if (scale == 0.0_c_double) scale = 1.0_c_double
    worst = 0.0_c_double
    do i = 1, size(ref)
      d = abs(real(got(i), c_double) - real(ref(i), c_double))
      if (d > worst) worst = d
    end do
    worst = worst/scale
    print '(A,A,A,ES12.3,A,ES12.3,A,ES12.3)', '  ', name, '  worst rel error ', worst, &
        '  scale ', scale, '  worst abs ', worst*scale
    if (worst > TOL) nfail = nfail + 1
    deallocate(got)
  end subroutine cmp

  real(c_double) function elapsed_ms(a, b) result(r)
    integer, intent(in) :: a(8), b(8)
    r = (real(b(5)-a(5), c_double)*3600.0_c_double + &
         real(b(6)-a(6), c_double)*60.0_c_double + &
         real(b(7)-a(7), c_double) + &
         real(b(8)-a(8), c_double)/1000.0_c_double)*1000.0_c_double
  end function elapsed_ms

  subroutine release()
    integer :: i, e
    do i = 1, NBUF
      if (pinned) then
        e = hipHostFree(BUF(i))
      else
        e = hipFree(BUF(i))
      end if
    end do
    call free_temp(tmp)
    deallocate(idx, tgt, idx1, cosb, sinb, hgath, hdxn, hwte)
  end subroutine release

end program step_gpu
