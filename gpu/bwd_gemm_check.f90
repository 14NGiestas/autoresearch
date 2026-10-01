! gpu/bwd_gemm_check.f90 -- prove the twelve backward GEMMs of one layer.
!
! The layer GEMM sequence lives in bwd_layer_mod. This program runs that exact
! sequence on real data and compares every output against a CPU reference.
! A zero status is not enough. A call with a wrong shape can return a zero
! status and do no work. Here the numbers must match.
!
! The CPU reference is the definition in src/lib/fortran_backward.f90,
! subroutine linear3d_bwd, written out in flat row-major index arithmetic:
!   dx(bt,i) = sum over o of dy(bt,o) * w(o,i)
!   dw(o,i)  = sum over bt of dy(bt,o) * x(bt,i)
! The reference sums in double precision. The comparison therefore also shows
! the float32 rounding of the GPU path.
!
! The program checks three token counts. At 4 and 17 it checks every element of
! every output against the reference. At 1024, the size the wall timer uses, it
! checks twelve sampled elements per output. The naive reference is too slow for
! every element at 1024. The samples prove that the timed size computes real
! values, and not only that the calls return a zero status.
!
! A leading dimension that depends on the token count in the wrong way shows up
! at the second count.
program bwd_gemm_check
  use iso_c_binding
  use hipfort
  use hip_gemm_mod, only: mfi_handles_init, mfi_handles_done
  use bwd_layer_mod
  implicit none
  ! Host mirror of one flat buffer.
  type :: hbuf_t
    real(c_float), pointer :: a(:)
  end type hbuf_t
  ! Buffer slots, in the order the layer hands them over.
  integer, parameter :: B_XA = 1, B_E = 2, B_E1 = 3, B_AO = 4, B_XN = 5
  integer, parameter :: B_R = 6, B_F = 7, B_DEMD = 8
  integer, parameter :: B_DR = 9, B_DF = 10
  integer, parameter :: B_DX1 = 11, B_DX2 = 12, B_DX3 = 13, B_DXA = 14
  integer, parameter :: B_DFFC = 15, B_DQR = 16, B_DKR = 17, B_DV = 18
  integer, parameter :: B_DAO = 19
  integer, parameter :: B_WQ = 20, B_WK = 21, B_WV = 22
  integer, parameter :: B_WO = 23, B_WFC = 24, B_WP2 = 25
  integer, parameter :: B_DWQ = 26, B_DWK = 27, B_DWV = 28
  integer, parameter :: B_DWO = 29, B_DWFC = 30, B_DWP2 = 31
  integer, parameter :: NBF = 31
  real(c_double), parameter :: TOL = 1.0e-4_c_double
  integer, parameter :: NTS(3) = [4, 17, 1024]
  integer, parameter :: SAMPLE_ABOVE = 64
  integer :: ierr, bl, test
  type(hbuf_t) :: H(NBF)
  type(c_ptr) :: D(NBF)
  type(layer_t) :: L

  call mfi_handles_init(ok=ierr)
  if (ierr /= 0) then
    print '(A,I0)', 'handle init failed: ', ierr
    error stop 4
  end if

  do test = 1, size(NTS)
    call build(NTS(test))
    call bwd_count_start()
    call bwd_layer_gemms(L, bl)
    ierr = hipDeviceSynchronize()
    call report_table()
    call pull_outputs()
    call compare(bl)
    call release()
    print '(A,I0,A)', 'token count ', bl, ': every output matches the CPU reference'
  end do
  call mfi_handles_done()
  print '(A)', 'OK: the twelve backward GEMMs are shape correct and value correct'

contains

  ! Size of each flat buffer in elements, as [rows, cols].
  subroutine dims_of(slot, rows, cols)
    integer, intent(in) :: slot
    integer, intent(out) :: rows, cols
    select case (slot)
    case (B_XA, B_E, B_E1, B_XN, B_DEMD, B_DX1, B_DX2, B_DX3, B_DXA, B_DFFC)
      rows = bl; cols = dims_d
    case (B_AO, B_DQR, B_DAO)
      rows = bl; cols = dims_hdd
    case (B_DKR, B_DV)
      rows = bl; cols = dims_kvd
    case (B_R, B_F, B_DR, B_DF)
      rows = bl; cols = dims_ff
    case (B_WQ, B_DWQ)
      rows = dims_hdd; cols = dims_d
    case (B_WK, B_WV, B_DWK, B_DWV)
      rows = dims_kvd; cols = dims_d
    case (B_WO, B_DWO)
      rows = dims_d; cols = dims_hdd
    case (B_WFC, B_DWFC)
      rows = dims_ff; cols = dims_d
    case (B_WP2, B_DWP2)
      rows = dims_d; cols = dims_ff
    case default
      print '(A,I0)', 'unknown slot: ', slot
      error stop 2
    end select
  end subroutine dims_of

  ! Allocate the host and device buffers, and hand them to the layer.
  subroutine build(bt)
    integer, intent(in) :: bt
    integer :: rows, cols, n, i, e, j
    bl = bt
    do i = 1, NBF
      call dims_of(i, rows, cols)
      n = rows*cols
      allocate(H(i)%a(n))
      do j = 1, n
        ! A deterministic pattern. The values stay in [-0.5, 0.5] and never 0.
        H(i)%a(j) = real(mod(j*13 + i*7, 37), c_float)/37.0_c_float - 0.5_c_float
      end do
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
    L%xa = D(B_XA); L%e = D(B_E); L%e1 = D(B_E1); L%ao = D(B_AO)
    L%xn = D(B_XN); L%r = D(B_R); L%f = D(B_F); L%demd = D(B_DEMD)
    L%dr = D(B_DR); L%df = D(B_DF)
    L%dx1 = D(B_DX1); L%dx2 = D(B_DX2); L%dx3 = D(B_DX3); L%dxa = D(B_DXA)
    L%dffc = D(B_DFFC)
    L%dqr = D(B_DQR); L%dkr = D(B_DKR); L%dv = D(B_DV); L%dao = D(B_DAO)
    L%wq = D(B_WQ); L%wk = D(B_WK); L%wv = D(B_WV); L%wo = D(B_WO)
    L%wfc = D(B_WFC); L%wp2 = D(B_WP2)
    L%dwq = D(B_DWQ); L%dwk = D(B_DWK); L%dwv = D(B_DWV); L%dwo = D(B_DWO)
    L%dwfc = D(B_DWFC); L%dwp2 = D(B_DWP2)
  end subroutine build

  ! Print the twelve recorded calls. Shape and status come from the module.
  subroutine report_table()
    character(len=10) :: tag
    integer :: i, m, n, k, e, nc
    integer(c_int64_t) :: f
    call bwd_count_take(f, nc)
    print '(A,I0,A,F12.3,A)', 'the module ran these backward GEMMs: ', nc, &
        ', work ', real(f, c_double)/1.0e9_c_double, ' GFLOP'
    do i = 1, nc
      call bwd_call_table(i, tag, m, n, k, e)
      print '(A,I2,A,A,A,I6,A,I6,A,I6,A,I0)', '  ', i, ' ', tag, &
          '  m=', m, ' n=', n, ' k=', k, ' status=', e
    end do
  end subroutine report_table

  ! Copy the twelve outputs of the twelve calls back to the host.
  subroutine pull_outputs()
    integer, parameter :: OUT(12) = [B_DR, B_DWP2, B_DFFC, B_DWFC, B_DAO, &
                                     B_DWO, B_DX1, B_DWQ, B_DX2, B_DWK, &
                                     B_DX3, B_DWV]
    integer :: i, rows, cols, n, e
    do i = 1, 12
      call dims_of(OUT(i), rows, cols)
      n = rows*cols
      e = hipMemcpy(c_loc(H(OUT(i))%a), D(OUT(i)), int(n, c_size_t)*4_c_size_t, &
                    hipMemcpyDeviceToHost)
      if (e /= 0) then
        print '(A,I0,A,I0)', 'pull failed for slot ', OUT(i), ' code=', e
        error stop 3
      end if
    end do
  end subroutine pull_outputs

  ! Compare every output against the CPU reference of its own linear.
  subroutine compare(bt)
    integer, intent(in) :: bt
    ! Down projection: IF = FF, OF = D.
    call one_dx('down dx ', B_WP2, B_DEMD, B_DR, dims_ff, dims_d, bt)
    call one_dw('down dw ', B_R, B_DEMD, B_DWP2, dims_ff, dims_d, bt)
    ! Up projection: IF = D, OF = FF.
    call one_dx('up   dx ', B_WFC, B_DF, B_DFFC, dims_d, dims_ff, bt)
    call one_dw('up   dw ', B_XN, B_DF, B_DWFC, dims_d, dims_ff, bt)
    ! Output projection: IF = HDD, OF = D.
    call one_dx('out  dx ', B_WO, B_DEMD, B_DAO, dims_hdd, dims_d, bt)
    call one_dw('out  dw ', B_AO, B_DEMD, B_DWO, dims_hdd, dims_d, bt)
    ! Q, K and V projections: IF = D.
    call one_dx('q    dx ', B_WQ, B_DQR, B_DX1, dims_d, dims_hdd, bt)
    call one_dw('q    dw ', B_XA, B_DQR, B_DWQ, dims_d, dims_hdd, bt)
    call one_dx('k    dx ', B_WK, B_DKR, B_DX2, dims_d, dims_kvd, bt)
    call one_dw('k    dw ', B_XA, B_DKR, B_DWK, dims_d, dims_kvd, bt)
    call one_dx('v    dx ', B_WV, B_DV, B_DX3, dims_d, dims_kvd, bt)
    call one_dw('v    dw ', B_XA, B_DV, B_DWV, dims_d, dims_kvd, bt)
  end subroutine compare

  ! dx(bt,i) = sum over o of dy(bt,o) * w(o,i).
  subroutine one_dx(name, wi, yi, oi, i_f, o_f, bt)
    character(*), intent(in) :: name
    integer, intent(in) :: wi, yi, oi, i_f, o_f, bt
    real(c_float), allocatable :: ref(:)
    real(c_double) :: acc, worst
    integer :: t, i, o
    if (bt > SAMPLE_ABOVE) then
      call sample_dx(name, wi, yi, oi, i_f, o_f, bt)
      return
    end if
    allocate(ref(bt*i_f))
    do t = 1, bt
      do i = 1, i_f
        acc = 0.0_c_double
        do o = 1, o_f
          acc = acc + real(H(yi)%a((t-1)*o_f + o), c_double) &
                    * real(H(wi)%a((o-1)*i_f + i), c_double)
        end do
        ref((t-1)*i_f + i) = real(acc, c_float)
      end do
    end do
    call diff_and_report(name, oi, ref, size(ref), worst)
    deallocate(ref)
  end subroutine one_dx

  ! dw(o,i) = sum over bt of dy(bt,o) * x(bt,i).
  subroutine one_dw(name, xi, yi, oi, i_f, o_f, bt)
    character(*), intent(in) :: name
    integer, intent(in) :: xi, yi, oi, i_f, o_f, bt
    real(c_float), allocatable :: ref(:)
    real(c_double) :: acc, worst
    integer :: t, i, o
    if (bt > SAMPLE_ABOVE) then
      call sample_dw(name, xi, yi, oi, i_f, o_f, bt)
      return
    end if
    allocate(ref(i_f*o_f))
    do o = 1, o_f
      do i = 1, i_f
        acc = 0.0_c_double
        do t = 1, bt
          acc = acc + real(H(yi)%a((t-1)*o_f + o), c_double) &
                    * real(H(xi)%a((t-1)*i_f + i), c_double)
        end do
        ref((o-1)*i_f + i) = real(acc, c_float)
      end do
    end do
    call diff_and_report(name, oi, ref, size(ref), worst)
    deallocate(ref)
  end subroutine one_dw

  ! Twelve sampled elements of a dx output, spread over both axes.
  subroutine sample_dx(name, wi, yi, oi, i_f, o_f, bt)
    character(*), intent(in) :: name
    integer, intent(in) :: wi, yi, oi, i_f, o_f, bt
    integer :: ts(4), is(3), a, b, t, i, o
    real(c_double) :: acc, ref, worst, scale
    ts = [1, bt/3, 2*bt/3, bt]
    is = [1, i_f/2, i_f]
    worst = 0.0_c_double; scale = 0.0_c_double
    do a = 1, 4
      do b = 1, 3
        t = ts(a); i = is(b)
        acc = 0.0_c_double
        do o = 1, o_f
          acc = acc + real(H(yi)%a((t-1)*o_f + o), c_double) &
                    * real(H(wi)%a((o-1)*i_f + i), c_double)
        end do
        ref = acc
        if (abs(ref) > scale) scale = abs(ref)
        worst = max(worst, abs(real(H(oi)%a((t-1)*i_f + i), c_double) - ref))
      end do
    end do
    call report_samples(name, worst, scale, 12)
  end subroutine sample_dx

  ! Twelve sampled elements of a dw output, spread over both axes.
  ! The dw sum runs over the whole token axis, so each sample costs bt products.
  subroutine sample_dw(name, xi, yi, oi, i_f, o_f, bt)
    character(*), intent(in) :: name
    integer, intent(in) :: xi, yi, oi, i_f, o_f, bt
    integer :: os(3), is(4), a, b, i, o, tt
    real(c_double) :: acc, ref, worst, scale
    os = [1, o_f/2, o_f]
    is = [1, i_f/4, i_f/2, i_f]
    worst = 0.0_c_double; scale = 0.0_c_double
    do a = 1, 3
      do b = 1, 4
        o = os(a); i = is(b)
        acc = 0.0_c_double
        do tt = 1, bt
          acc = acc + real(H(yi)%a((tt-1)*o_f + o), c_double) &
                    * real(H(xi)%a((tt-1)*i_f + i), c_double)
        end do
        ref = acc
        if (abs(ref) > scale) scale = abs(ref)
        worst = max(worst, abs(real(H(oi)%a((o-1)*i_f + i), c_double) - ref))
      end do
    end do
    call report_samples(name, worst, scale, 12)
  end subroutine sample_dw

  ! Print and test a sampled comparison.
  subroutine report_samples(name, worst, scale, n)
    character(*), intent(in) :: name
    integer, intent(in) :: n
    real(c_double), intent(in) :: worst
    real(c_double), intent(inout) :: scale
    real(c_double) :: rel
    if (scale == 0.0_c_double) scale = 1.0_c_double
    rel = worst/scale
    print '(A,A,A,I0,A,ES12.3)', '  ', name, '  ', n, &
        ' samples, worst relative error ', rel
    if (rel > TOL) then
      print '(A,A,A,ES12.3)', 'FAIL ', name, ' sample error above the tolerance ', TOL
      error stop 5
    end if
  end subroutine report_samples

  ! The largest absolute difference, divided by the largest reference value.
  subroutine diff_and_report(name, oi, ref, n, worst)
    character(*), intent(in) :: name
    integer, intent(in) :: oi, n
    real(c_float), intent(in) :: ref(:)
    real(c_double), intent(out) :: worst
    real(c_double) :: d, scale
    integer :: i
    scale = maxval(abs(real(ref, c_double)))
    if (scale == 0.0_c_double) scale = 1.0_c_double
    worst = 0.0_c_double
    do i = 1, n
      d = abs(real(H(oi)%a(i), c_double) - real(ref(i), c_double))
      if (d > worst) worst = d
    end do
    worst = worst/scale
    print '(A,A,A,ES12.3)', '  ', name, '  worst relative error ', worst
    if (worst > TOL) then
      print '(A,A,A,ES12.3)', 'FAIL ', name, ' error above the tolerance ', TOL
      error stop 5
    end if
  end subroutine diff_and_report

  subroutine release()
    integer :: i, e
    do i = 1, NBF
      e = hipFree(D(i))
      deallocate(H(i)%a)
    end do
  end subroutine release

end program bwd_gemm_check
