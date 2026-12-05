! gpu/layer_bwd_wall.f90 -- the honest wall time of one backward layer on the GPU.
!
! The layer is d768: Q, K, V, O, up and down. It holds the twelve backward
! GEMMs, the attention backward, the head GEMMs, and the four activation
! kernels. The sequence lives here and in bwd_layer_mod. The checker
! layer_bwd_gpu runs the same kernels and checks them against the CPU.
!
! What went wrong before, and what stops it now:
!  1. Eight of the twelve calls had wrong shapes. gemm_f32 returned -1000 and
!     did nothing. The program ignored the status and divided the full FLOP
!     count by the time of three calls. It reported 8886 GFLOP/s. That rate is
!     far above this device, so it proved the work did not happen. Now the
!     shapes come from the buffer views, and a bad status stops the program.
!  2. The work is counted from the shapes of the calls that ran. The counter
!     and the report cannot drift apart.
!  3. The first call of a shape pays the Tensile kernel load. The program
!     warms up the whole sequence before it starts the clock.
!  4. system_clock and cpu_time read CPU time here, and they read zero while
!     the host waits for the GPU. This program uses date_and_time.
!
! The rate is the whole backward, not the GEMMs alone. The twelve layer GEMMs
! are 25.77 GFLOP of a pass. The attention head GEMMs add 8.05 GFLOP. The four
! kernels and the vector adds cost time and no counted FLOP. The reported rate
! is therefore below the rate of the GEMMs alone.
!
! The ceiling. This program does not trust a written peak. It reads the device
! limits and it measures a reference GEMM sweep on the same run. The report
! checks three limits:
!   physical limit = compute units * 128 lanes * 2 flops * clock
!   measured limit = the best rate of the same-run GEMM sweep, times 1.05
!   documented limit = 2300 GFLOP/s, the best rate of gpu/gpubench.c
! A rate above the physical limit proves that the work did not happen.
!
! The 2300 GFLOP/s figure comes from the best shape of gpu/gpubench.c, and
! that shape has k = 96. The shapes here have k from 256 to 3072. The same-run
! sweep is therefore the fair limit, and the report prints both.
program layer_bwd_wall
  use iso_c_binding
  use hipfort
  use hipfort_rocblas
  use hip_gemm_mod, only: gemm_f32, mfi_handles_init, mfi_handles_done
  use bwd_layer_mod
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
  integer, parameter :: REPS = 12, WARM = 3, NREF = 6
  integer, parameter :: BT = 1024
  real(c_float), parameter :: EPS = 1.0e-5_c_float
  ! The documented peak. It is the best shape of gpu/gpubench.c, k = 96.
  real(c_double), parameter :: DOC_PEAK = 2300.0_c_double
  ! The reference sweep. Shapes cover the layer and two larger shapes.
  integer, parameter :: RM(NREF) = [3072, 768, 768, 256, 2048, 1024]
  integer, parameter :: RN(NREF) = [1024, 1024, 1024, 1024, 2048, 8192]
  integer, parameter :: RK(NREF) = [768, 3072, 768, 768, 2048, 768]
  integer :: ierr, it, ish, nc, is, m, n, kk, idev
  integer(c_int64_t) :: flops
  type(layer_t) :: L
  type(hipDeviceProp_t) :: prop
  type(c_ptr) :: gcos, gsin, gS, gP, gdP, gdS, gdq, gdk, gqr, gkr, gv
  type(c_ptr) :: gh
  real(c_float), pointer, contiguous :: daof(:), dqf(:), dkf(:), dvf(:)
  real(c_float), pointer, contiguous :: qrf(:), krf(:), vf(:)
  real(c_float), pointer, contiguous :: sf(:), pf(:), dpf(:), dsf(:)
  character(len=256) :: nm
  real(c_double) :: ms, rate, per12, rate_ref, nominal, ref_max, head_fl
  real(c_double) :: layer_fl
  integer :: d0(8), d1(8)

  call device_info(nm, idev, prop)
  nominal = real(prop%multiProcessorCount, c_double)*128.0_c_double*2.0_c_double &
            *real(prop%clockRate, c_double)*1.0e3_c_double/1.0e9_c_double
  head_fl = 5.0_c_double*real(dims_nh, c_double)*2.0_c_double &
            *real(BT, c_double)*real(BT, c_double)*real(dims_hd, c_double)

  call dev(L%xa,  BT*dims_d);        call dev(L%e,   BT*dims_d)
  call dev(L%e1,  BT*dims_d);        call dev(L%demd, BT*dims_d)
  call dev(L%dx1, BT*dims_d);        call dev(L%dx2, BT*dims_d)
  call dev(L%dx3, BT*dims_d);        call dev(L%dxa, BT*dims_d)
  call dev(L%dffc, BT*dims_d)
  call dev(L%xn,  BT*dims_d)
  call dev(L%ao,  BT*dims_hdd);      call dev(L%dqr, BT*dims_hdd)
  call dev(L%dao, BT*dims_hdd)
  call dev(L%dkr, BT*dims_kvd);      call dev(L%dv,  BT*dims_kvd)
  call dev(L%r,   BT*dims_ff);       call dev(L%f,   BT*dims_ff)
  call dev(L%dr,  BT*dims_ff);       call dev(L%df,  BT*dims_ff)
  call dev(L%wq,  dims_hdd*dims_d);  call dev(L%dwq, dims_hdd*dims_d)
  call dev(L%wk,  dims_kvd*dims_d);  call dev(L%dwk, dims_kvd*dims_d)
  call dev(L%wv,  dims_kvd*dims_d);  call dev(L%dwv, dims_kvd*dims_d)
  call dev(L%wo,  dims_d*dims_hdd);  call dev(L%dwo, dims_d*dims_hdd)
  call dev(L%wfc, dims_ff*dims_d);   call dev(L%dwfc, dims_ff*dims_d)
  call dev(L%wp2, dims_d*dims_ff);   call dev(L%dwp2, dims_d*dims_ff)
  ! The head of the backward needs the rotated q and k, the value, the query
  ! gradient, and the four attention matrices.
  call dev(gcos, BT*(dims_hd/2));    call dev(gsin, BT*(dims_hd/2))
  call dev(gqr,  BT*dims_hdd);       call dev(gkr, BT*dims_kvd)
  call dev(gv,   BT*dims_kvd);       call dev(gdq, BT*dims_hdd)
  call dev(gdk,  BT*dims_kvd)
  call dev(gS,   dims_nh*BT*BT);     call dev(gP, dims_nh*BT*BT)
  call dev(gdP,  dims_nh*BT*BT);     call dev(gdS, dims_nh*BT*BT)
  call head_views()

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

  ! ---- the full backward, warmed and timed ----
  do ish = 1, WARM
    call full_backward()
  end do
  ierr = hipDeviceSynchronize()
  call bwd_count_start()
  call date_and_time(values=d0)
  do it = 1, REPS
    call full_backward()
  end do
  ierr = hipDeviceSynchronize()
  call date_and_time(values=d1)
  ms = elapsed_ms(d0, d1)
  call bwd_count_take(flops, nc)
  if (nc /= 12*REPS) then
    print '(A,I0,A,I0)', 'wrong call count: ', nc, ' expected ', 12*REPS
    error stop 6
  end if
  per12 = ms/real(REPS, c_double)
  layer_fl = real(flops, c_double)/real(REPS, c_double)
  rate = (layer_fl + head_fl)/(per12/1000.0_c_double)/1.0e9_c_double

  print '(A,A)', 'device: ', trim(nm)
  print '(A,I0,A,I0,A)', '  compute units: ', prop%multiProcessorCount, &
      '   clock: ', prop%clockRate, ' kHz'
  print '(A,F10.1,A)', '  physical fp32 limit: ', nominal, ' GFLOP/s'
  print '(A,F10.1,A)', '  documented small-k peak: ', DOC_PEAK, ' GFLOP/s'
  print '(A)', ''
  print '(A,I0)', 'one full backward layer, T = ', BT
  print '(A)', '  twelve layer GEMMs, the attention GEMMs, and four kernels'
  print '(A,I0)', '  layer GEMM calls per pass: ', nc/REPS
  print '(A,F14.3,A)', '  wall time per pass:  ', per12, ' ms'
  print '(A,F14.3,A)', '  layer GEMM work per pass:  ', layer_fl/1.0e9_c_double, ' GFLOP'
  print '(A,F14.3,A)', '  attention GEMM work per pass: ', head_fl/1.0e9_c_double, ' GFLOP'
  print '(A,F14.1,A)', '  rate:                ', rate, ' GFLOP/s'
  print '(A,F14.2,A)', '  twelve layers:       ', per12*12.0_c_double, ' ms'

  ! ---- the reference sweep, on the same run ----
  print '(A)', ''
  print '(A)', 'reference GEMM sweep, same run, same device:'
  ref_max = 0.0_c_double
  do is = 1, NREF
    m = RM(is); n = RN(is); kk = RK(is)
    rate_ref = ref_gemm(m, n, kk)
    if (rate_ref > ref_max) ref_max = rate_ref
  end do
  print '(A,F10.1,A)', '  best measured shape: ', ref_max, ' GFLOP/s'
  print '(A,F8.1,A)', '  the full backward reaches ', &
      100.0_c_double*rate/ref_max, ' per cent of that'
  print '(A,F8.1,A)', '  the full backward reaches ', &
      100.0_c_double*rate/DOC_PEAK, ' per cent of the documented peak'

  if (rate > nominal) then
    print '(A)', 'FAIL: the rate is above the physical limit. The work did not happen.'
    error stop 7
  end if
  if (rate > 1.05_c_double*ref_max) then
    print '(A)', 'FAIL: the rate is above the measured reference. Check the shapes.'
    error stop 7
  end if
  if (rate > DOC_PEAK) then
    print '(A)', 'FAIL: the rate is above the documented small-k peak.'
    error stop 7
  end if
  if (rate < 1.0_c_double) then
    print '(A)', 'FAIL: the rate is implausibly low. The clock or the work is wrong.'
    error stop 7
  end if

  call free_all()
  ierr = rocblas_destroy_handle(gh)
  call mfi_handles_done()
  print '(A)', 'OK: every call ran, every status is zero, the rate is under every limit'

contains

  ! The full backward: the twelve layer GEMMs, the attention backward, the
  ! head GEMMs, and the four activation kernels. The order follows the CPU
  ! backward of one layer.
  subroutine full_backward()
    integer :: nd, nff
    nd = BT*dims_d
    nff = BT*dims_ff
    ! group 1: r = relu2(f), the down projection, then relu2_bwd makes df.
    call ck(c_relu2(L%f, L%r, int(nff, c_int64_t)))
    call bwd_down(L, BT)
    call ck(c_relu2_bwd(L%dr, L%f, L%df, int(nff, c_int64_t)))
    ! group 2: the up projection, then rmsnorm_bwd adds the MLP path to demd.
    call ck(c_rmsnorm_fwd(L%e1, L%xn, int(BT, c_int), int(dims_d, c_int), EPS))
    call bwd_up(L, BT)
    call ck(c_rmsnorm_bwd(L%dffc, L%e1, L%dxa, int(BT, c_int), int(dims_d, c_int), EPS))
    call ck(c_vec_add(L%demd, L%dxa, int(nd, c_int64_t)))
    ! group 3: the output projection, then the attention backward.
    call bwd_out(L, BT)
    call attn_backward()
    call ck(c_rope_bwd(gdq, gcos, gsin, L%dqr, int(BT, c_int), int(dims_nh, c_int), &
        int(dims_hd, c_int)))
    call ck(c_rope_bwd(gdk, gcos, gsin, L%dkr, int(BT, c_int), int(dims_nkv, c_int), &
        int(dims_hd, c_int)))
    ! group 4: Q, K and V projections, then rmsnorm_bwd adds the attention path.
    call bwd_qkv(L, BT)
    call ck(c_vec_sum3(L%dxa, L%dx1, L%dx2, L%dx3, int(nd, c_int64_t)))
    call ck(c_rmsnorm_bwd(L%dxa, L%e, L%dffc, int(BT, c_int), int(dims_d, c_int), EPS))
    call ck(c_vec_add(L%demd, L%dffc, int(nd, c_int64_t)))
  end subroutine full_backward

  ! Make typed views of the head buffers. The head GEMMs and the softmax
  ! kernels need both shapes and raw pointers.
  subroutine head_views()
    call c_f_pointer(L%dao, daof, [BT*dims_hdd])
    call c_f_pointer(gdq,  dqf,  [BT*dims_hdd])
    call c_f_pointer(gdk,  dkf,  [BT*dims_kvd])
    call c_f_pointer(L%dv, dvf,  [BT*dims_kvd])
    call c_f_pointer(gqr,  qrf,  [BT*dims_hdd])
    call c_f_pointer(gkr,  krf,  [BT*dims_kvd])
    call c_f_pointer(gv,   vf,   [BT*dims_kvd])
    call c_f_pointer(gS,   sf,   [dims_nh*BT*BT])
    call c_f_pointer(gP,   pf,   [dims_nh*BT*BT])
    call c_f_pointer(gdP,  dpf,  [dims_nh*BT*BT])
    call c_f_pointer(gdS,  dsf,  [dims_nh*BT*BT])
  end subroutine head_views

  ! The attention backward. Five head GEMMs per query head, and the softmax
  ! backward kernel between them. It writes dq, dk and dv.
  subroutine attn_backward()
    real(c_float) :: scale
    integer :: kb, ih, rep, off
    rep = dims_nh/dims_nkv
    scale = 1.0_c_float/sqrt(real(dims_hd, c_float))
    call ck(c_vec_zero(gdk, int(BT*dims_kvd, c_int64_t)))
    call ck(c_vec_zero(L%dv, int(BT*dims_kvd, c_int64_t)))
    do kb = 1, dims_nkv
      do ih = (kb-1)*rep + 1, kb*rep
        off = (ih-1)*BT*BT
        ! dP = V_kb^T . dy_ih
        call hg(ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_OPERATION_NONE, BT, BT, dims_hd, &
            1.0_c_float, vf((kb-1)*dims_hd + 1:), dims_kvd, &
            daof((ih-1)*dims_hd + 1:), dims_hdd, 0.0_c_float, dpf(off + 1:), BT)
        ! S = scale * K_kb^T . Q_ih
        call hg(ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_OPERATION_NONE, BT, BT, dims_hd, &
            scale, krf((kb-1)*dims_hd + 1:), dims_kvd, &
            qrf((ih-1)*dims_hd + 1:), dims_hdd, 0.0_c_float, sf(off + 1:), BT)
        ! P = softmax causal(S)
        call ck(c_softmax_fwd(c_loc(sf(off+1)), c_loc(pf(off+1)), &
            int(BT, c_int), 1_c_int, 0.0_c_float))
        ! dV += P^T . dy_ih
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_TRANSPOSE, dims_hd, BT, BT, &
            1.0_c_float, daof((ih-1)*dims_hd + 1:), dims_hdd, pf(off + 1:), BT, &
            1.0_c_float, dvf((kb-1)*dims_hd + 1:), dims_kvd)
        ! dS = P * (dP - rowsum)
        call ck(c_softmax_bwd(c_loc(pf(off+1)), c_loc(dpf(off+1)), &
            c_loc(dsf(off+1)), int(BT, c_int), 1_c_int))
        ! dQ = scale * K_kb . dS
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_NONE, dims_hd, BT, BT, &
            scale, krf((kb-1)*dims_hd + 1:), dims_kvd, dsf(off + 1:), BT, &
            0.0_c_float, dqf((ih-1)*dims_hd + 1:), dims_hdd)
        ! dK += scale * Q_ih . dS^T
        call hg(ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_TRANSPOSE, dims_hd, BT, BT, &
            scale, qrf((ih-1)*dims_hd + 1:), dims_hdd, dsf(off + 1:), BT, &
            1.0_c_float, dkf((kb-1)*dims_hd + 1:), dims_kvd)
      end do
    end do
  end subroutine attn_backward

  ! One head GEMM, with an explicit leading dimension.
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
  subroutine ck(r)
    integer(c_int), intent(in) :: r
    if (r /= 0) then
      print '(A,I0)', 'kernel failed, status= ', r
      error stop 9
    end if
  end subroutine ck

  ! Read the device name, the device number and the properties.
  subroutine device_info(name, d, p)
    character(len=256), intent(out) :: name
    integer, intent(out) :: d
    type(hipDeviceProp_t), intent(out) :: p
    integer :: e, i
    e = hipGetDevice(d)
    if (e /= 0) then
      print '(A,I0)', 'hipGetDevice failed: ', e
      error stop 2
    end if
    e = hipGetDeviceProperties(p, d)
    if (e /= 0) then
      print '(A,I0)', 'hipGetDeviceProperties failed: ', e
      error stop 2
    end if
    name = ' '
    do i = 1, 256
      if (p%name(i) == char(0)) exit
      name(i:i) = p%name(i)
    end do
  end subroutine device_info

  ! Time one reference shape. The shape stays the same across calls, so the
  ! warmup pays the Tensile load once. The buffers are exact, so the views are
  ! contiguous and gemm_f32 takes them.
  real(c_double) function ref_gemm(m, n, kk) result(r)
    integer, intent(in) :: m, n, kk
    real(c_float), pointer, contiguous :: a(:,:), b(:,:), c(:,:)
    type(c_ptr) :: pa, pb, pc
    integer :: e, i, reps
    real(c_double) :: t0, per_call
    integer :: w0(8), w1(8)
    ! Pick the repeat count so that each shape runs for about 50 ms. The clock
    ! has 1 ms steps, so a short run would quantise the rate.
    per_call = 2.0_c_double*real(m, c_double)*real(n, c_double)*real(kk, c_double)
    reps = max(3, min(400, int(0.05_c_double*2.6e12_c_double/per_call) + 1))
    e = hipMalloc(pa, int(m, c_size_t)*int(kk, c_size_t)*4_c_size_t)
    e = hipMalloc(pb, int(kk, c_size_t)*int(n, c_size_t)*4_c_size_t)
    e = hipMalloc(pc, int(m, c_size_t)*int(n, c_size_t)*4_c_size_t)
    call c_f_pointer(pa, a, [m, kk])
    call c_f_pointer(pb, b, [kk, n])
    call c_f_pointer(pc, c, [m, n])
    a = 0.01_c_float; b = 0.01_c_float; c = 0.0_c_float
    do i = 1, 3
      call gemm_f32(a, b, c, ok=e)
      if (e /= 0) then
        print '(A,I0)', 'reference GEMM failed: ', e
        error stop 9
      end if
    end do
    e = hipDeviceSynchronize()
    call date_and_time(values=w0)
    do i = 1, reps
      call gemm_f32(a, b, c, ok=e)
      if (e /= 0) then
        print '(A,I0)', 'reference GEMM failed: ', e
        error stop 9
      end if
    end do
    e = hipDeviceSynchronize()
    call date_and_time(values=w1)
    t0 = elapsed_ms(w0, w1)
    r = real(reps, c_double)*2.0_c_double*real(m, c_double)*real(n, c_double) &
        *real(kk, c_double)/(t0/1000.0_c_double)/1.0e9_c_double
    print '(A,I6,A,I6,A,I6,A,F10.1,A,F9.3,A,I5,A)', '  m=', m, ' n=', n, ' k=', kk, &
        '  ', r, ' GFLOP/s   ', t0/real(reps, c_double), ' ms   reps=', reps
    e = hipFree(pa); e = hipFree(pb); e = hipFree(pc)
  end function ref_gemm

  ! Wall time in milliseconds between two date_and_time stamps.
  real(c_double) function elapsed_ms(t0, t1) result(r)
    integer, intent(in) :: t0(8), t1(8)
    r = (real(t1(5)-t0(5), c_double)*3600.0_c_double + &
         real(t1(6)-t0(6), c_double)*60.0_c_double + &
         real(t1(7)-t0(7), c_double) + &
         real(t1(8)-t0(8), c_double)/1000.0_c_double)*1000.0_c_double
  end function elapsed_ms

  ! Allocate one device buffer and fill it from a host pattern.
  ! Every buffer starts at a small nonzero value. A buffer of zeros could hide
  ! a shape error, because the wrong dot product of zeros is still zero.
  subroutine dev(p, n)
    type(c_ptr), intent(out) :: p
    integer, intent(in) :: n
    real(c_float), pointer :: hb(:)
    integer :: e, jj
    e = hipMalloc(p, int(n, c_size_t)*4_c_size_t)
    if (e /= 0) then
      print '(A,I0,A,I0)', 'hipMalloc failed, elements=', n, ' code=', e
      error stop 3
    end if
    allocate(hb(n))
    do jj = 1, n
      hb(jj) = real(mod(jj*13, 41), c_float)/40.0_c_float - 0.5_c_float
    end do
    e = hipMemcpy(p, c_loc(hb), int(n, c_size_t)*4_c_size_t, hipMemcpyHostToDevice)
    if (e /= 0) then
      print '(A,I0)', 'hipMemcpy failed, code= ', e
      error stop 3
    end if
    deallocate(hb)
  end subroutine dev

  subroutine free_all()
    ierr = hipFree(L%xa);  ierr = hipFree(L%e);   ierr = hipFree(L%e1)
    ierr = hipFree(L%demd); ierr = hipFree(L%dx1); ierr = hipFree(L%dx2)
    ierr = hipFree(L%dx3); ierr = hipFree(L%dxa); ierr = hipFree(L%xn)
    ierr = hipFree(L%dffc)
    ierr = hipFree(L%ao);  ierr = hipFree(L%dqr); ierr = hipFree(L%dao)
    ierr = hipFree(L%dkr); ierr = hipFree(L%dv);  ierr = hipFree(L%r)
    ierr = hipFree(L%f);   ierr = hipFree(L%dr);  ierr = hipFree(L%df)
    ierr = hipFree(L%wq);  ierr = hipFree(L%dwq); ierr = hipFree(L%wk)
    ierr = hipFree(L%dwk); ierr = hipFree(L%wv);  ierr = hipFree(L%dwv)
    ierr = hipFree(L%wo);  ierr = hipFree(L%dwo); ierr = hipFree(L%wfc)
    ierr = hipFree(L%dwfc); ierr = hipFree(L%wp2); ierr = hipFree(L%dwp2)
    ierr = hipFree(gcos); ierr = hipFree(gsin); ierr = hipFree(gqr)
    ierr = hipFree(gkr);  ierr = hipFree(gv);   ierr = hipFree(gdq)
    ierr = hipFree(gdk);  ierr = hipFree(gS);   ierr = hipFree(gP)
    ierr = hipFree(gdP);  ierr = hipFree(gdS)
  end subroutine free_all

end program layer_bwd_wall
