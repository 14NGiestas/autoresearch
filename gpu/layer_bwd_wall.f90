! gpu/layer_bwd_wall.f90 -- the honest wall time of one backward layer on the GPU.
!
! The layer is d768: Q, K, V, O, up and down. Six linears, twelve backward
! GEMMs. The sequence lives in bwd_layer_mod, so the checker and this timer
! run the same code. See that module for the layout rule and the shapes.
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
! The ceiling. This program does not trust a written peak. It reads the device
! limits and it measures a reference GEMM sweep on the same run. The reported
! layer rate must stay below both limits:
!   physical limit = compute units * 128 lanes * 2 flops * clock
!   measured limit = the best rate of the reference sweep, times 1.3
! The 1.3 allows for cache effects. A rate above the physical limit proves that
! the work did not happen.
!
! The earlier figure of 2300 GFLOP/s came from gpu/gpubench.c. That was the best
! of six shapes, not a hardware limit. This device has 6 compute units at 2.6
! GHz, so the physical limit is about 4000 GFLOP/s.
program layer_bwd_wall
  use iso_c_binding
  use hipfort
  use hip_gemm_mod, only: gemm_f32, mfi_handles_init, mfi_handles_done
  use bwd_layer_mod
  implicit none
  integer, parameter :: REPS = 50, WARM = 3, NREF = 6
  integer, parameter :: BT = 1024
  ! The reference sweep. Shapes cover the layer and two larger shapes.
  integer, parameter :: RM(NREF) = [3072, 768, 768, 256, 2048, 1024]
  integer, parameter :: RN(NREF) = [1024, 1024, 1024, 1024, 2048, 8192]
  integer, parameter :: RK(NREF) = [768, 3072, 768, 768, 2048, 768]
  integer :: ierr, it, ish, nc, is, m, n, kk, idev
  integer(c_int64_t) :: flops
  type(layer_t) :: L
  type(hipDeviceProp_t) :: prop
  character(len=256) :: nm
  real(c_double) :: ms, rate, per12, rate_ref, nominal, ref_max
  integer :: d0(8), d1(8)

  call device_info(nm, idev, prop)
  nominal = real(prop%multiProcessorCount, c_double)*128.0_c_double*2.0_c_double &
            *real(prop%clockRate, c_double)*1.0e3_c_double/1.0e9_c_double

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

  call mfi_handles_init(ok=ierr)
  if (ierr /= 0) then
    print '(A,I0)', 'handle init failed: ', ierr
    error stop 4
  end if

  ! ---- the layer, warmed and timed ----
  do ish = 1, WARM
    call bwd_layer_gemms(L, BT)
  end do
  ierr = hipDeviceSynchronize()
  call bwd_count_start()
  call date_and_time(values=d0)
  do it = 1, REPS
    call bwd_layer_gemms(L, BT)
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
  rate = real(flops, c_double)/(ms/1000.0_c_double)/1.0e9_c_double

  print '(A,A)', 'device: ', trim(nm)
  print '(A,I0,A,I0,A)', '  compute units: ', prop%multiProcessorCount, &
      '   clock: ', prop%clockRate, ' kHz'
  print '(A,F10.1,A)', '  physical fp32 limit: ', nominal, ' GFLOP/s'
  print '(A)', ''
  print '(A,I0)', 'one backward layer, twelve GEMMs, T = ', BT
  print '(A,I0)', '  GEMM calls per pass: ', nc/REPS
  print '(A,F14.3,A)', '  wall time per pass:  ', per12, ' ms'
  print '(A,F14.3,A)', '  work per pass:       ', real(flops, c_double)/real(REPS, c_double)/1.0e9_c_double, ' GFLOP'
  print '(A,F14.1,A)', '  rate:                ', rate, ' GFLOP/s'
  print '(A,F14.2,A)', '  twelve layers:       ', per12*12.0_c_double, ' ms'
  print '(A,F14.2,A)', '  step (forward 75.60 + backward): ', &
      75.60_c_double + per12*12.0_c_double, ' ms'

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
  print '(A,F8.1,A)', '  the layer reaches ', &
      100.0_c_double*rate/ref_max, ' per cent of that'

  if (rate > nominal) then
    print '(A)', 'FAIL: the rate is above the physical limit. The work did not happen.'
    error stop 7
  end if
  if (rate > 1.3_c_double*ref_max) then
    print '(A)', 'FAIL: the rate is above the measured reference. Check the shapes.'
    error stop 7
  end if
  if (rate < 1.0_c_double) then
    print '(A)', 'FAIL: the rate is implausibly low. The clock or the work is wrong.'
    error stop 7
  end if

  call free_all()
  call mfi_handles_done()
  print '(A)', 'OK: every call ran, every status is zero, the rate is under both limits'

contains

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
  end subroutine free_all

end program layer_bwd_wall
