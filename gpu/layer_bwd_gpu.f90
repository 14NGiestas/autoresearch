! gpu/layer_bwd_gpu.f90 -- the complete backward of one d768 layer on the GPU.
!
! This program runs the whole layer backward, not only its GEMMs:
!   the twelve GEMMs of bwd_layer_mod
!   the four backward kernels: relu2, RMSNorm, RoPE and softmax
!   the forward kernels they need: relu2, RMSNorm and causal softmax
!   the attention backward, which is five head GEMMs per head pair
!   the two vector adds and the three-way sum of the residual paths
!
! The reference is the repository's own CPU backward. The program compiles
! src/lib/fortran_backward.f90, fortran_rmsnorm.f90, fortran_rope.f90 and
! fortran_attn.f90 unchanged, and calls the same routines that
! src/lib/fortran_train.f90 calls from compute_grads:
!   linear3d_bwd, rmsnorm0, rmsnorm0_bwd, rope_4d_bwd, relu2, relu2_bwd,
!   attn_bwd_sgemm.
! src/lib/fortran_attn.f90 takes sgemm from fortran_blas_mod. gpu/naive_blas_mod.f90
! supplies that module with a plain loop, so the checker needs no OpenBLAS path.
!
! The order follows compute_grads exactly:
!   r = relu2(f)                       dr = wp2^T demd, dwp2 = r demd^T
!   df = relu2_bwd(dr, f)              xn = rmsnorm(e1)
!   dffc = wfc^T df, dwfc = xn df^T    demd += rmsnorm_bwd(dffc, e1)
!   dao = wo^T demd, dwo = ao demd^T   attention backward -> dq, dk, dv
!   dqr = rope_bwd(dq), dkr = rope_bwd(dk)
!   dx1 = wq^T dqr, dx2 = wk^T dkr, dx3 = wv^T dv, and the three dw
!   dxa = dx1 + dx2 + dx3              demd += rmsnorm_bwd(dxa, e)
!
! Usage: layer_bwd_gpu [token count]
program layer_bwd_gpu
  use iso_c_binding
  use hipfort
  use hipfort_rocblas
  use hip_gemm_mod, only: mfi_handles_init, mfi_handles_done
  use bwd_layer_mod
  use fortran_kinds_mod, only: wp
  use fortran_backward_mod, only: linear3d_bwd, rmsnorm0_bwd, rope_4d_bwd
  use fortran_rmsnorm_mod, only: rmsnorm0
  use fortran_attn_mod, only: relu2, relu2_bwd, attn_bwd_sgemm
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
  ! Host mirror of one flat buffer.
  type :: hbuf_t
    real(c_float), pointer :: a(:)
  end type hbuf_t
  ! Slots. The order groups the inputs, the scratch and the outputs.
  integer, parameter :: &
    S_XA = 1, S_E = 2, S_E1 = 3, S_AO = 4, S_QR = 5, S_KR = 6, S_V = 7, &
    S_F = 8, S_DEMD = 9, S_COS = 10, S_SIN = 11, &
    S_WQ = 12, S_WK = 13, S_WV = 14, S_WO = 15, S_WFC = 16, S_WP2 = 17, &
    S_R = 18, S_DR = 19, S_DF = 20, S_XN = 21, S_DFFC = 22, S_DAO = 23, &
    S_DQ = 24, S_DK = 25, S_DV = 26, S_DQR = 27, S_DKR = 28, &
    S_DX1 = 29, S_DX2 = 30, S_DX3 = 31, S_DXA = 32, S_DXR = 33, &
    S_S = 34, S_P = 35, S_DP = 36, S_DS = 37, &
    S_DWQ = 38, S_DWK = 39, S_DWV = 40, S_DWO = 41, S_DWFC = 42, S_DWP2 = 43
  integer, parameter :: NS = 43
  real(c_double), parameter :: TOL = 2.0e-4_c_double
  real(c_float), parameter :: EPS = 1.0e-5_c_float
  integer :: ierr, bl, nfail
  character(len=32) :: cmdbuf
  type(hbuf_t) :: H(NS)
  type(c_ptr) :: D(NS)
  type(layer_t) :: L
  type(c_ptr) :: gh
  real(wp), pointer :: r_dwq(:), r_dwk(:), r_dwv(:), r_dwo(:), r_dwfc(:), r_dwp2(:)
  real(wp), pointer :: r_demd(:)
  real(wp), pointer :: g_dwq(:), g_dwk(:), g_dwv(:), g_dwo(:), g_dwfc(:), g_dwp2(:)
  real(wp), pointer :: g_demd(:), g_dr(:)
  real(wp), pointer :: demd0(:)
  real(wp), pointer :: h_dkv(:)
  real(wp), pointer :: h_sp(:), h_dpb(:), h_dsb(:)
  integer :: t0(8), t1(8)
  real(c_double) :: ms_gpu, ms_cpu

  bl = 8
  if (command_argument_count() >= 1) then
    call get_command_argument(1, cmdbuf)
    read (cmdbuf, *) bl
  end if
  print '(A,I0,A)', 'one d768 layer backward, token count ', bl, ''

  call setup(bl)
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

  ! ---- the CPU reference, from the repository's own backward ----
  call date_and_time(values=t0)
  call cpu_reference()
  call date_and_time(values=t1)
  ms_cpu = elapsed_ms(t0, t1)

  ! ---- the same layer on the GPU ----
  ! The first pass pays the Tensile kernel load of every shape and the first
  ! launch of every kernel. Warm up with one pass, then put demd back.
  call gpu_backward()
  ierr = hipDeviceSynchronize()
  ierr = hipMemcpy(D(S_DEMD), c_loc(demd0(1)), int(bl*dims_d, c_size_t)*4_c_size_t, &
                   hipMemcpyHostToDevice)
  call date_and_time(values=t0)
  call gpu_backward()
  ierr = hipDeviceSynchronize()
  call date_and_time(values=t1)
  ms_gpu = elapsed_ms(t0, t1)

  ! ---- compare ----
  call compare()
  print '(A,F10.3,A)', '  CPU backward: ', ms_cpu, ' ms'
  print '(A,F10.3,A)', '  GPU backward: ', ms_gpu, ' ms'
  if (nfail /= 0) then
    print '(A,I0,A)', 'FAIL: ', nfail, ' outputs differ from the CPU backward'
    error stop 5
  end if
  print '(A)', 'OK: the GPU layer backward matches the CPU backward'

  call release()
  ierr = rocblas_destroy_handle(gh)
  call mfi_handles_done()

contains

  ! Size of each flat buffer in elements, as [rows, cols].
  subroutine dims_of(slot, rows, cols)
    integer, intent(in) :: slot
    integer, intent(out) :: rows, cols
    select case (slot)
    case (S_XA, S_E, S_E1, S_DEMD, S_XN, S_DFFC, S_DX1, S_DX2, S_DX3, S_DXA, S_DXR)
      rows = bl; cols = dims_d
    case (S_AO, S_QR, S_DAO, S_DQ, S_DQR)
      rows = bl; cols = dims_hdd
    case (S_KR, S_V, S_DK, S_DV, S_DKR)
      rows = bl; cols = dims_kvd
    case (S_F, S_R, S_DR, S_DF)
      rows = bl; cols = dims_ff
    case (S_COS, S_SIN)
      rows = bl; cols = dims_hd/2
    case (S_WQ, S_DWQ)
      rows = dims_hdd; cols = dims_d
    case (S_WK, S_WV, S_DWK, S_DWV)
      rows = dims_kvd; cols = dims_d
    case (S_WO, S_DWO)
      rows = dims_d; cols = dims_hdd
    case (S_WFC, S_DWFC)
      rows = dims_ff; cols = dims_d
    case (S_WP2, S_DWP2)
      rows = dims_d; cols = dims_ff
    case (S_S, S_P, S_DP, S_DS)
      rows = dims_nh; cols = bl*bl
    case default
      print '(A,I0)', 'unknown slot: ', slot
      error stop 2
    end select
  end subroutine dims_of

  ! Allocate the host and device buffers, fill them, and copy the inputs.
  subroutine setup(bt)
    integer, intent(in) :: bt
    integer :: rows, cols, n, i, e, j
    bl = bt
    do i = 1, NS
      call dims_of(i, rows, cols)
      n = rows*cols
      allocate(H(i)%a(n))
      do j = 1, n
        ! A deterministic pattern. The values stay in [-0.5, 0.5] and never 0.
        H(i)%a(j) = real(mod(j*13 + i*7, 37), c_float)/37.0_c_float - 0.5_c_float
      end do
      ! The cos and sin tables need a small angle, or the rotation wraps.
      if (i == S_COS .or. i == S_SIN) then
        do j = 1, n
          H(i)%a(j) = real(mod(j, 31), c_float)*0.02_c_float
        end do
      end if
      ! The pre-activation f must have both signs, or relu2_bwd gives all zeros.
      if (i == S_F) then
        do j = 1, n
          H(i)%a(j) = real(mod(j*7, 23), c_float)/23.0_c_float - 0.5_c_float
        end do
      end if
      e = hipMalloc(D(i), int(n, c_size_t)*4_c_size_t)
      if (e /= 0) then
        print '(A,I0,A,I0)', 'hipMalloc failed for slot ', i, ' code=', e
        error stop 3
      end if
      e = hipMemcpy(D(i), c_loc(H(i)%a), int(n, c_size_t)*4_c_size_t, &
                    hipMemcpyHostToDevice)
      if (e /= 0) then
        print '(A,I0,A,I0)', 'hipMemcpy failed for slot ', i, ' code=', e
        error stop 3
      end if
    end do
    ! Hand the buffers to the layer module.
    L%xa = D(S_XA); L%e = D(S_E); L%e1 = D(S_E1); L%ao = D(S_AO)
    L%xn = D(S_XN); L%r = D(S_R); L%f = D(S_F); L%demd = D(S_DEMD)
    L%dr = D(S_DR); L%df = D(S_DF)
    L%dx1 = D(S_DX1); L%dx2 = D(S_DX2); L%dx3 = D(S_DX3); L%dxa = D(S_DXA)
    L%dffc = D(S_DFFC)
    L%dqr = D(S_DQR); L%dkr = D(S_DKR); L%dv = D(S_DV); L%dao = D(S_DAO)
    L%wq = D(S_WQ); L%wk = D(S_WK); L%wv = D(S_WV); L%wo = D(S_WO)
    L%wfc = D(S_WFC); L%wp2 = D(S_WP2)
    L%dwq = D(S_DWQ); L%dwk = D(S_DWK); L%dwv = D(S_DWV); L%dwo = D(S_DWO)
    L%dwfc = D(S_DWFC); L%dwp2 = D(S_DWP2)
    ! Reference outputs, on the host.
    allocate(r_dwq(dims_hdd*dims_d), r_dwk(dims_kvd*dims_d), r_dwv(dims_kvd*dims_d))
    allocate(r_dwo(dims_d*dims_hdd), r_dwfc(dims_ff*dims_d), r_dwp2(dims_d*dims_ff))
    allocate(r_demd(bl*dims_d))
    allocate(g_dwq(dims_hdd*dims_d), g_dwk(dims_kvd*dims_d), g_dwv(dims_kvd*dims_d))
    allocate(g_dwo(dims_d*dims_hdd), g_dwfc(dims_ff*dims_d), g_dwp2(dims_d*dims_ff))
    allocate(g_demd(bl*dims_d))
    allocate(g_dr(bl*dims_ff))
    allocate(demd0(bl*dims_d))
    allocate(h_dkv(2*bl*dims_kvd), h_sp(bl*bl), h_dpb(bl*bl), h_dsb(bl*bl))
    demd0 = H(S_DEMD)%a
  end subroutine setup

  ! The CPU backward, from the library routines. It reads the host inputs and
  ! writes the reference outputs. It also updates the host demd in place.
  subroutine cpu_reference()
    real(wp), pointer :: demd(:)
    demd => H(S_DEMD)%a
    ! group 1: relu2 makes r from f, then the down projection, then relu2_bwd
    ! makes df from dr. compute_grads uses this order: it copies f into rbuf,
    ! applies relu2 in place, and uses rbuf as the input of the down projection.
    H(S_R)%a = H(S_F)%a
    call relu2(H(S_R)%a, int(bl*dims_ff, c_int))
    call linear3d_bwd(demd, H(S_R)%a, H(S_WP2)%a, H(S_DR)%a, r_dwp2, &
        1_c_int, int(bl, c_int), int(dims_ff, c_int), int(dims_d, c_int))
    call relu2_bwd(H(S_DR)%a, H(S_F)%a, H(S_DF)%a, int(bl*dims_ff, c_int))
    ! group 2: the up projection, then the MLP path joins demd
    call rmsnorm0(H(S_E1)%a, H(S_XN)%a, int(bl, c_int), int(dims_d, c_int), EPS)
    call linear3d_bwd(H(S_DF)%a, H(S_XN)%a, H(S_WFC)%a, H(S_DFFC)%a, r_dwfc, &
        1_c_int, int(bl, c_int), int(dims_d, c_int), int(dims_ff, c_int))
    call rmsnorm0_bwd(H(S_DFFC)%a, H(S_E1)%a, H(S_DXR)%a, int(bl, c_int), &
        int(dims_d, c_int), EPS)
    call add_host(demd, H(S_DXR)%a, bl*dims_d)
    ! group 3: the output projection, then the attention backward
    call linear3d_bwd(demd, H(S_AO)%a, H(S_WO)%a, H(S_DAO)%a, r_dwo, &
        1_c_int, int(bl, c_int), int(dims_hdd, c_int), int(dims_d, c_int))
    H(S_DK)%a = 0.0_c_float
    H(S_DV)%a = 0.0_c_float
    call attn_bwd_sgemm(H(S_DAO)%a, H(S_QR)%a, H(S_KR)%a, H(S_V)%a, &
        H(S_DQ)%a, H(S_DK)%a, H(S_DV)%a, 1_c_int, int(bl, c_int), &
        int(dims_nh, c_int), int(dims_nkv, c_int), int(dims_hd, c_int), &
        h_sp, h_dpb, h_dsb, h_dkv)
    call rope_4d_bwd(H(S_DQ)%a, H(S_COS)%a, H(S_SIN)%a, H(S_DQR)%a, 1_c_int, &
        int(bl, c_int), int(dims_nh, c_int), int(dims_hd, c_int))
    call rope_4d_bwd(H(S_DK)%a, H(S_COS)%a, H(S_SIN)%a, H(S_DKR)%a, 1_c_int, &
        int(bl, c_int), int(dims_nkv, c_int), int(dims_hd, c_int))
    ! group 4: the Q, K and V projections
    call linear3d_bwd(H(S_DQR)%a, H(S_XA)%a, H(S_WQ)%a, H(S_DX1)%a, r_dwq, &
        1_c_int, int(bl, c_int), int(dims_d, c_int), int(dims_hdd, c_int))
    call linear3d_bwd(H(S_DKR)%a, H(S_XA)%a, H(S_WK)%a, H(S_DX2)%a, r_dwk, &
        1_c_int, int(bl, c_int), int(dims_d, c_int), int(dims_kvd, c_int))
    call linear3d_bwd(H(S_DV)%a, H(S_XA)%a, H(S_WV)%a, H(S_DX3)%a, r_dwv, &
        1_c_int, int(bl, c_int), int(dims_d, c_int), int(dims_kvd, c_int))
    call sum3_host(H(S_DXA)%a, H(S_DX1)%a, H(S_DX2)%a, H(S_DX3)%a, bl*dims_d)
    call rmsnorm0_bwd(H(S_DXA)%a, H(S_E)%a, H(S_DXR)%a, int(bl, c_int), &
        int(dims_d, c_int), EPS)
    call add_host(demd, H(S_DXR)%a, bl*dims_d)
    r_demd = demd
  end subroutine cpu_reference

  subroutine add_host(dst, src, n)
    real(wp), intent(inout) :: dst(*)
    real(wp), intent(in) :: src(*)
    integer, intent(in) :: n
    integer :: i
    do i = 1, n
      dst(i) = dst(i) + src(i)
    end do
  end subroutine add_host

  subroutine sum3_host(dst, a, b, c, n)
    real(wp), intent(out), target :: dst(*)
    real(wp), intent(in) :: a(*), b(*), c(*)
    integer, intent(in) :: n
    integer :: i
    do i = 1, n
      dst(i) = a(i) + b(i) + c(i)
    end do
  end subroutine sum3_host

  ! The same layer on the GPU. Every call passes through ck.
  subroutine gpu_backward()
    integer :: n
    ! group 1
    call ck('relu2 fwd', c_relu2(D(S_F), D(S_R), int(bl*dims_ff, c_int64_t)))
    call bwd_down(L, bl)
    call ck('relu2 bwd', c_relu2_bwd(D(S_DR), D(S_F), D(S_DF), int(bl*dims_ff, c_int64_t)))
    ! group 2
    call ck('rmsnorm fwd', c_rmsnorm_fwd(D(S_E1), D(S_XN), int(bl, c_int), &
        int(dims_d, c_int), EPS))
    call bwd_up(L, bl)
    call ck('rmsnorm bwd', c_rmsnorm_bwd(D(S_DFFC), D(S_E1), D(S_DXR), &
        int(bl, c_int), int(dims_d, c_int), EPS))
    n = bl*dims_d
    call ck('add mlp', c_vec_add(D(S_DEMD), D(S_DXR), int(n, c_int64_t)))
    ! group 3
    call bwd_out(L, bl)
    call gpu_attn_bwd()
    ! the rope backward, on the gradients of q and k
    call ck('rope bwd q', c_rope_bwd(D(S_DQ), D(S_COS), D(S_SIN), D(S_DQR), &
        int(bl, c_int), int(dims_nh, c_int), int(dims_hd, c_int)))
    call ck('rope bwd k', c_rope_bwd(D(S_DK), D(S_COS), D(S_SIN), D(S_DKR), &
        int(bl, c_int), int(dims_nkv, c_int), int(dims_hd, c_int)))
    ! group 4
    call bwd_qkv(L, bl)
    call ck('sum3 dxa', c_vec_sum3(D(S_DXA), D(S_DX1), D(S_DX2), D(S_DX3), &
        int(n, c_int64_t)))
    call ck('rmsnorm bwd e', c_rmsnorm_bwd(D(S_DXA), D(S_E), D(S_DXR), &
        int(bl, c_int), int(dims_d, c_int), EPS))
    call ck('add attn', c_vec_add(D(S_DEMD), D(S_DXR), int(n, c_int64_t)))
  end subroutine gpu_backward

  ! The attention backward. Five head GEMMs per (kv head, query head) pair.
  ! The softmax kernels take one head at a time, so S, P, dP and dS are stored
  ! in compact T*T blocks, one block per query head.
  subroutine gpu_attn_bwd()
    real(c_float), pointer, contiguous :: qrf(:), krf(:), vf(:), daof(:)
    real(c_float), pointer, contiguous :: dqf(:), dkf(:), dvf(:)
    real(c_float), pointer, contiguous :: sf(:), pf(:), dpf(:), dsf(:)
    real(c_float) :: scale
    integer :: kb, ih, rep, off, hd
    call c_f_pointer(D(S_QR), qrf, [bl*dims_hdd])
    call c_f_pointer(D(S_KR), krf, [bl*dims_kvd])
    call c_f_pointer(D(S_V), vf, [bl*dims_kvd])
    call c_f_pointer(D(S_DAO), daof, [bl*dims_hdd])
    call c_f_pointer(D(S_DQ), dqf, [bl*dims_hdd])
    call c_f_pointer(D(S_DK), dkf, [bl*dims_kvd])
    call c_f_pointer(D(S_DV), dvf, [bl*dims_kvd])
    call c_f_pointer(D(S_S), sf, [dims_nh*bl*bl])
    call c_f_pointer(D(S_P), pf, [dims_nh*bl*bl])
    call c_f_pointer(D(S_DP), dpf, [dims_nh*bl*bl])
    call c_f_pointer(D(S_DS), dsf, [dims_nh*bl*bl])
    hd = dims_hd
    rep = dims_nh/dims_nkv
    scale = 1.0_c_float/sqrt(real(hd, c_float))
    ! The CPU zeroes dk and dv before the call and folds the kv heads at the
    ! end. Here the accumulation goes straight into dk and dv, so they start
    ! at zero.
    call ck('zero dk', c_vec_zero(D(S_DK), int(bl*dims_kvd, c_int64_t)))
    call ck('zero dv', c_vec_zero(D(S_DV), int(bl*dims_kvd, c_int64_t)))
    do kb = 1, dims_nkv
      do ih = (kb-1)*rep + 1, kb*rep
        off = (ih-1)*bl*bl
        ! dP = V_kb^T . dy_ih
        call hg(ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_OPERATION_NONE, bl, bl, hd, &
            1.0_c_float, vf((kb-1)*hd + 1:), dims_kvd, daof((ih-1)*hd + 1:), &
            dims_hdd, 0.0_c_float, dpf(off + 1:), bl)
        ! S = scale * K_kb^T . Q_ih
        call hg(ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_OPERATION_NONE, bl, bl, hd, &
            scale, krf((kb-1)*hd + 1:), dims_kvd, qrf((ih-1)*hd + 1:), &
            dims_hdd, 0.0_c_float, sf(off + 1:), bl)
        ! P = softmax causal(S)
        call ck('softmax fwd', c_softmax_fwd(c_loc(sf(off+1)), c_loc(pf(off+1)), &
            int(bl, c_int), 1_c_int, 0.0_c_float))
        ! dV += P^T . dy_ih
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_TRANSPOSE, hd, bl, bl, &
            1.0_c_float, daof((ih-1)*hd + 1:), dims_hdd, pf(off + 1:), bl, &
            1.0_c_float, dvf((kb-1)*hd + 1:), dims_kvd)
        ! dS = P * (dP - rowsum)
        call ck('softmax bwd', c_softmax_bwd(c_loc(pf(off+1)), c_loc(dpf(off+1)), &
            c_loc(dsf(off+1)), int(bl, c_int), 1_c_int))
        ! dQ = scale * K_kb . dS
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_NONE, hd, bl, bl, &
            scale, krf((kb-1)*hd + 1:), dims_kvd, dsf(off + 1:), bl, &
            0.0_c_float, dqf((ih-1)*hd + 1:), dims_hdd)
        ! dK += scale * Q_ih . dS^T
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_TRANSPOSE, hd, bl, bl, &
            scale, qrf((ih-1)*hd + 1:), dims_hdd, dsf(off + 1:), bl, &
            1.0_c_float, dkf((kb-1)*hd + 1:), dims_kvd)
      end do
    end do
  end subroutine gpu_attn_bwd

  ! One head GEMM, with an explicit leading dimension. The buffer is read as
  ! column-major, which is how a row-major CPU buffer looks in Fortran order.
  subroutine hg(opa, opb, m, n, kk, alpha, a, lda, b, ldb, beta, c, ldc)
    integer(c_int), intent(in) :: opa, opb, m, n, kk, lda, ldb, ldc
    real(c_float), intent(in) :: alpha, beta
    real(c_float), intent(in), target, contiguous :: a(:), b(:)
    real(c_float), intent(inout), target, contiguous :: c(:)
    integer :: r
    r = rocblas_sgemm(gh, opa, opb, m, n, kk, alpha, c_loc(a(1)), lda, &
        c_loc(b(1)), ldb, beta, c_loc(c(1)), ldc)
    if (r /= 0) then
      print '(A,I0,A,3(I0,1X))', 'attention GEMM failed: ', r, ' m n k = ', m, n, kk
      error stop 9
    end if
  end subroutine hg

  ! A kernel that returns a status must be checked. A silent failure is the bug
  ! that produced the fake rate of 8886 GFLOP/s in the first wall program.
  subroutine ck(what, r)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: r
    if (r /= 0) then
      print '(A,A,A,I0)', 'kernel failed: ', what, ' status=', r
      error stop 9
    end if
  end subroutine ck

  ! Pull the seven outputs and compare each one with the CPU reference.
  subroutine compare()
    integer :: rows, cols, n
    nfail = 0
    call pull(S_DWQ, g_dwq, rows, cols, n)
    call check1('dwq ', g_dwq, r_dwq, n)
    call pull(S_DWK, g_dwk, rows, cols, n)
    call check1('dwk ', g_dwk, r_dwk, n)
    call pull(S_DWV, g_dwv, rows, cols, n)
    call check1('dwv ', g_dwv, r_dwv, n)
    call pull(S_DWO, g_dwo, rows, cols, n)
    call check1('dwo ', g_dwo, r_dwo, n)
    call pull(S_DWFC, g_dwfc, rows, cols, n)
    call check1('dwfc', g_dwfc, r_dwfc, n)
    call pull(S_DWP2, g_dwp2, rows, cols, n)
    call check1('dwp2', g_dwp2, r_dwp2, n)
    call pull(S_R, g_dr, rows, cols, n)
    call check1('r   ', g_dr, H(S_R)%a, n)
    call pull(S_DEMD, g_demd, rows, cols, n)
    call check1('demd', g_demd, r_demd, n)
  end subroutine compare

  subroutine pull(slot, dst, rows, cols, n)
    integer, intent(in) :: slot
    real(wp), intent(out), target :: dst(*)
    integer, intent(out) :: rows, cols, n
    integer :: e
    call dims_of(slot, rows, cols)
    n = rows*cols
    e = hipMemcpy(c_loc(dst(1)), D(slot), int(n, c_size_t)*4_c_size_t, &
                  hipMemcpyDeviceToHost)
    if (e /= 0) then
      print '(A,I0,A,I0)', 'pull failed for slot ', slot, ' code=', e
      error stop 3
    end if
  end subroutine pull

  ! The largest absolute difference, divided by the largest reference value.
  subroutine check1(name, got, ref, n)
    character(*), intent(in) :: name
    real(wp), intent(in) :: got(*), ref(*)
    integer, intent(in) :: n
    real(c_double) :: worst, scale, d
    integer :: i
    scale = 0.0_c_double
    do i = 1, n
      if (abs(real(ref(i), c_double)) > scale) scale = abs(real(ref(i), c_double))
    end do
    if (scale == 0.0_c_double) scale = 1.0_c_double
    worst = 0.0_c_double
    do i = 1, n
      d = abs(real(got(i), c_double) - real(ref(i), c_double))
      if (d > worst) worst = d
    end do
    worst = worst/scale
    print '(A,A,A,ES12.3)', '  ', name, '  worst relative error ', worst
    if (worst > TOL) nfail = nfail + 1
  end subroutine check1

  real(c_double) function elapsed_ms(a, b) result(r)
    integer, intent(in) :: a(8), b(8)
    r = (real(b(5)-a(5), c_double)*3600.0_c_double + &
         real(b(6)-a(6), c_double)*60.0_c_double + &
         real(b(7)-a(7), c_double) + &
         real(b(8)-a(8), c_double)/1000.0_c_double)*1000.0_c_double
  end function elapsed_ms

  subroutine release()
    integer :: i, e
    do i = 1, NS
      e = hipFree(D(i))
      deallocate(H(i)%a)
    end do
  end subroutine release

end program layer_bwd_gpu
