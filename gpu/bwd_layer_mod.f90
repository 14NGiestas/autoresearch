! gpu/bwd_layer_mod.f90 -- the backward GEMMs of one d768 layer.
!
! One layer holds six linears: Q, K, V, O, up and down.
! Each linear has two backward GEMMs. This module writes the twelve calls once.
! The CPU checker and the wall timer both call this module.
! So the check and the timing run the same code.
!
! Layout rule. A device buffer holds the same bytes as a CPU buffer.
! A CPU buffer is row-major [rows, cols]. A Fortran view of it is (cols, rows).
! The token axis is therefore the last Fortran axis. Every GEMM below reads a
! token column. The shapes come from this rule and not from a written number.
!
!   forward   y[BT,OF]  = x[BT,IF] . W[OF,IF]^T
!   backward  dx[BT,IF] = dy[BT,OF] . W[OF,IF]
!             dW[OF,IF] = dy[BT,OF]^T . x[BT,IF]
!
! In Fortran view order the three calls become:
!   fwd  gemm_f32(Wv(IF,OF), Xv(IF,BT), Yv(OF,BT), transa='T')
!   dx   gemm_f32(Wv(IF,OF), DYv(OF,BT), DXv(IF,BT))
!   dW   gemm_f32(Xv(IF,BT), DYv(OF,BT), DWv(IF,OF), transb='T')
!
! The module counts the floating point work of every call it makes.
! It reads the count from the array shapes. The report can therefore not drift
! from the calls that really ran.
!
! Shape table of this configuration:
!   D = 768, NH = 6, HD = 128, HDD = 768, NKV = 2, KVD = 256, FF = 3072.
!   xa, e, demd, dx1..3, dxa : [BT, D]
!   r, f, dr, df             : [BT, FF]
!   q, dqr, ao, dao          : [BT, HDD]
!   k, v, dkr, dv            : [BT, KVD]
!   wq, dwq                  : [HDD, D]     wo, dwo   : [D, HDD]
!   wk, dwk, wv, dwv         : [KVD, D]     wfc, dwfc : [FF, D]
!   wp2, dwp2                : [D, FF]
module bwd_layer_mod
  use iso_c_binding
  use hip_gemm_mod, only: gemm_f32
  implicit none
  private
  public :: layer_t, bwd_layer_gemms, bwd_count_start, bwd_count_take, bwd_calls
  public :: bwd_call_table
  public :: bwd_down, bwd_up, bwd_out, bwd_qkv
  public :: dims_d, dims_hdd, dims_kvd, dims_ff, dims_nh, dims_nkv, dims_hd

  integer, parameter :: dims_d = 768      ! model width
  integer, parameter :: dims_nh = 6       ! query heads
  integer, parameter :: dims_hd = 128     ! head width
  integer, parameter :: dims_hdd = 768    ! query width = nh * hd
  integer, parameter :: dims_nkv = 2      ! key and value heads
  integer, parameter :: dims_kvd = 256    ! key and value width = nkv * hd
  integer, parameter :: dims_ff = 3072    ! MLP width = 4 * d

  integer, parameter :: max_calls = 32

  integer(c_int64_t), save :: g_flops = 0_c_int64_t
  integer, save :: g_calls = 0
  character(len=10), save :: g_tag(max_calls) = ''
  integer, save :: g_m(max_calls) = 0, g_n(max_calls) = 0, g_k(max_calls) = 0
  integer, save :: g_err(max_calls) = 0

  ! One pointer per buffer. A missing pointer stops the run at bind time.
  type :: layer_t
    type(c_ptr) :: xa = c_null_ptr, e = c_null_ptr, e1 = c_null_ptr
    type(c_ptr) :: ao = c_null_ptr, xn = c_null_ptr
    type(c_ptr) :: r = c_null_ptr, f = c_null_ptr
    type(c_ptr) :: demd = c_null_ptr, dr = c_null_ptr, df = c_null_ptr
    type(c_ptr) :: dx1 = c_null_ptr, dx2 = c_null_ptr, dx3 = c_null_ptr
    type(c_ptr) :: dffc = c_null_ptr
    type(c_ptr) :: dxa = c_null_ptr
    type(c_ptr) :: dqr = c_null_ptr, dkr = c_null_ptr, dv = c_null_ptr
    type(c_ptr) :: dao = c_null_ptr
    type(c_ptr) :: wq = c_null_ptr, wk = c_null_ptr, wv = c_null_ptr
    type(c_ptr) :: wo = c_null_ptr, wfc = c_null_ptr, wp2 = c_null_ptr
    type(c_ptr) :: dwq = c_null_ptr, dwk = c_null_ptr, dwv = c_null_ptr
    type(c_ptr) :: dwo = c_null_ptr, dwfc = c_null_ptr, dwp2 = c_null_ptr
  end type layer_t

contains

  ! Zero the work counters. Call this once before a measured region.
  subroutine bwd_count_start()
    g_flops = 0_c_int64_t
    g_calls = 0
    g_tag = ''
    g_m = 0; g_n = 0; g_k = 0; g_err = 0
  end subroutine bwd_count_start

  ! Return the work counted since the start, and the number of GEMM calls.
  subroutine bwd_count_take(flops, ncalls)
    integer(c_int64_t), intent(out) :: flops
    integer, intent(out) :: ncalls
    flops = g_flops
    ncalls = g_calls
  end subroutine bwd_count_take

  integer function bwd_calls() result(n)
    n = g_calls
  end function bwd_calls

  ! Read back one recorded call. The checker prints the table.
  subroutine bwd_call_table(i, tag, m, n, k, ierr)
    integer, intent(in) :: i
    character(*), intent(out) :: tag
    integer, intent(out) :: m, n, k, ierr
    if (i < 1 .or. i > g_calls) then
      tag = '?' ; m = 0 ; n = 0 ; k = 0 ; ierr = -1
      return
    end if
    tag = g_tag(i); m = g_m(i); n = g_n(i); k = g_k(i); ierr = g_err(i)
  end subroutine bwd_call_table

  ! The twelve backward GEMMs of one layer, in the order the CPU backward uses.
  ! Four groups, because three activation kernels must run between them.
  !   group 1 down projection, then relu2_bwd makes df from dr
  !   group 2 up projection, then rmsnorm_bwd adds the MLP path to demd
  !   group 3 output projection, then the attention backward makes dqr, dkr, dv
  !   group 4 Q, K and V projections
  subroutine bwd_layer_gemms(L, BT)
    type(layer_t), intent(in) :: L
    integer, intent(in) :: BT
    call bwd_down(L, BT)
    call bwd_up(L, BT)
    call bwd_out(L, BT)
    call bwd_qkv(L, BT)
  end subroutine bwd_layer_gemms

  ! group 1: the down projection. IF = FF, OF = D.
  !   dr   = wp2^T . demd      dwp2 = r . demd^T
  subroutine bwd_down(L, BT)
    type(layer_t), intent(in) :: L
    integer, intent(in) :: BT
    real(c_float), pointer, contiguous :: demd(:,:), r(:,:), dr(:,:), wp2(:,:), dwp2(:,:)
    call bind2(L%demd, demd, dims_d,  BT, 'demd')
    call bind2(L%r,    r,    dims_ff, BT, 'r')
    call bind2(L%dr,   dr,   dims_ff, BT, 'dr')
    call bind2(L%wp2,  wp2,  dims_ff, dims_d, 'wp2')
    call bind2(L%dwp2, dwp2, dims_ff, dims_d, 'dwp2')
    call gm('down/dx ', wp2, demd, dr)
    call gm_t('down/dw ', r, demd, dwp2)
  end subroutine bwd_down

  ! group 2: the up projection. IF = D, OF = FF.
  !   dffc = wfc^T . df        dwfc = xn . df^T
  subroutine bwd_up(L, BT)
    type(layer_t), intent(in) :: L
    integer, intent(in) :: BT
    real(c_float), pointer, contiguous :: df(:,:), xn(:,:), dffc(:,:)
    real(c_float), pointer, contiguous :: wfc(:,:), dwfc(:,:)
    call bind2(L%df,   df,   dims_ff, BT, 'df')
    call bind2(L%xn,   xn,   dims_d,  BT, 'xn')
    call bind2(L%dffc, dffc, dims_d,  BT, 'dffc')
    call bind2(L%wfc,  wfc,  dims_d,  dims_ff, 'wfc')
    call bind2(L%dwfc, dwfc, dims_d,  dims_ff, 'dwfc')
    call gm('up/dx   ', wfc, df, dffc)
    call gm_t('up/dw   ', xn, df, dwfc)
  end subroutine bwd_up

  ! group 3: the output projection. IF = HDD, OF = D.
  !   dao  = wo^T . demd       dwo  = ao . demd^T
  subroutine bwd_out(L, BT)
    type(layer_t), intent(in) :: L
    integer, intent(in) :: BT
    real(c_float), pointer, contiguous :: demd(:,:), ao(:,:), dao(:,:)
    real(c_float), pointer, contiguous :: wo(:,:), dwo(:,:)
    call bind2(L%demd, demd, dims_d,   BT, 'demd')
    call bind2(L%ao,   ao,   dims_hdd, BT, 'ao')
    call bind2(L%dao,  dao,  dims_hdd, BT, 'dao')
    call bind2(L%wo,   wo,   dims_hdd, dims_d, 'wo')
    call bind2(L%dwo,  dwo,  dims_hdd, dims_d, 'dwo')
    call gm('out/dx  ', wo, demd, dao)
    call gm_t('out/dw  ', ao, demd, dwo)
  end subroutine bwd_out

  ! group 4: the Q, K and V projections. IF = D.
  !   dx1  = wq^T . dqr        dwq  = xa . dqr^T
  !   dx2  = wk^T . dkr        dwk  = xa . dkr^T
  !   dx3  = wv^T . dv         dwv  = xa . dv^T
  subroutine bwd_qkv(L, BT)
    type(layer_t), intent(in) :: L
    integer, intent(in) :: BT
    real(c_float), pointer, contiguous :: xa(:,:), dx1(:,:), dx2(:,:), dx3(:,:)
    real(c_float), pointer, contiguous :: dqr(:,:), dkr(:,:), dv(:,:)
    real(c_float), pointer, contiguous :: wq(:,:), wk(:,:), wv(:,:)
    real(c_float), pointer, contiguous :: dwq(:,:), dwk(:,:), dwv(:,:)
    call bind2(L%xa,  xa,  dims_d,   BT, 'xa')
    call bind2(L%dx1, dx1, dims_d,   BT, 'dx1')
    call bind2(L%dx2, dx2, dims_d,   BT, 'dx2')
    call bind2(L%dx3, dx3, dims_d,   BT, 'dx3')
    call bind2(L%dqr, dqr, dims_hdd, BT, 'dqr')
    call bind2(L%dkr, dkr, dims_kvd, BT, 'dkr')
    call bind2(L%dv,  dv,  dims_kvd, BT, 'dv')
    call bind2(L%wq,  wq,  dims_d,   dims_hdd, 'wq')
    call bind2(L%wk,  wk,  dims_d,   dims_kvd, 'wk')
    call bind2(L%wv,  wv,  dims_d,   dims_kvd, 'wv')
    call bind2(L%dwq, dwq, dims_d,   dims_hdd, 'dwq')
    call bind2(L%dwk, dwk, dims_d,   dims_kvd, 'dwk')
    call bind2(L%dwv, dwv, dims_d,   dims_kvd, 'dwv')
    call gm('q/dx    ', wq, dqr, dx1)
    call gm_t('q/dw    ', xa, dqr, dwq)
    call gm('k/dx    ', wk, dkr, dx2)
    call gm_t('k/dw    ', xa, dkr, dwk)
    call gm('v/dx    ', wv, dv, dx3)
    call gm_t('v/dw    ', xa, dv, dwv)
  end subroutine bwd_qkv

  ! c(m,n) = a . b, with no transpose.
  subroutine gm(tag, a, b, c)
    character(*), intent(in) :: tag
    real(c_float), intent(in), target, contiguous :: a(:,:), b(:,:)
    real(c_float), intent(inout), target, contiguous :: c(:,:)
    integer :: ierr
    call gemm_f32(a, b, c, ok=ierr)
    call note(tag, ierr, size(c,1), size(c,2), size(a,2))
  end subroutine gm

  ! c(m,n) = a . b^T with a (k,n) and b (n,k).
  subroutine gm_t(tag, a, b, c)
    character(*), intent(in) :: tag
    real(c_float), intent(in), target, contiguous :: a(:,:), b(:,:)
    real(c_float), intent(inout), target, contiguous :: c(:,:)
    integer :: ierr
    call gemm_f32(a, b, c, transb='T', ok=ierr)
    call note(tag, ierr, size(c,1), size(c,2), size(a,2))
  end subroutine gm_t

  ! Count the call and stop on a bad status. A silent bad status is the bug that
  ! produced a rate of 8886 GFLOP/s. A failed call must stop the program.
  subroutine note(tag, ierr, m, n, k)
    character(*), intent(in) :: tag
    integer, intent(in) :: ierr, m, n, k
    g_calls = g_calls + 1
    g_flops = g_flops + 2_c_int64_t*int(m, c_int64_t)*int(n, c_int64_t)*int(k, c_int64_t)
    if (g_calls <= max_calls) then
      g_tag(g_calls) = tag
      g_m(g_calls) = m; g_n(g_calls) = n; g_k(g_calls) = k
      g_err(g_calls) = ierr
    end if
    if (ierr /= 0) then
      write (*, '(A,A,A,I0,A,I0,A,I0,A,I0)') 'rocBLAS failed at ', tag, &
          ' status=', ierr, ' m=', m, ' n=', n, ' k=', k
      error stop 9
    end if
  end subroutine note

  ! Make a typed view of a flat buffer. A null pointer stops the run here.
  subroutine bind2(p, v, c, r, tag)
    type(c_ptr), intent(in) :: p
    real(c_float), pointer, contiguous, intent(out) :: v(:,:)
    integer, intent(in) :: c, r
    character(*), intent(in) :: tag
    if (.not. c_associated(p)) then
      write (*, '(A,A)') 'null buffer in the layer: ', tag
      error stop 8
    end if
    if (c <= 0 .or. r <= 0) then
      write (*, '(A,A)') 'bad extent in the layer: ', tag
      error stop 8
    end if
    call c_f_pointer(p, v, [c, r])
  end subroutine bind2

end module bwd_layer_mod
