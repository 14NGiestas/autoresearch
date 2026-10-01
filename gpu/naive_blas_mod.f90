! gpu/naive_blas_mod.f90 -- a small CPU sgemm for the gpu/ checkers.
!
! src/lib/fortran_attn.f90 takes sgemm from fortran_blas_mod. That module wraps
! OpenBLAS, and its library path lives in the nix store. A checker in gpu/ must
! not depend on a store path, so this file defines the same module name and the
! same call with a plain loop.
!
! The loop follows the BLAS definition for column-major storage:
!   C(i,j) = alpha * sum over l of op(A)(i,l) * op(B)(l,j) + beta * C(i,j)
! A stored element (i,j) sits at i + (j-1)*lda.
!
! The checkers use small token counts, so the speed does not matter.
! Do not compile this file together with src/lib/fortran_blas.f90.
module fortran_blas_mod
  use iso_c_binding, only: c_int64_t
  use fortran_kinds_mod, only: wp
  implicit none
  private
  public :: sgemm

contains

  subroutine sgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    character(len=1), intent(in) :: transa, transb
    integer(c_int64_t), intent(in) :: m, n, k, lda, ldb, ldc
    real(wp), intent(in) :: alpha
    real(wp), intent(in) :: a(*), b(*)
    real(wp), intent(in) :: beta
    real(wp), intent(inout) :: c(*)
    integer(c_int64_t) :: i, j, l
    real(wp) :: acc, av, bv
    logical :: tn, tt, an, bn
    tn = (transa == 'N' .or. transa == 'n')
    tt = (transb == 'N' .or. transb == 'n')
    do j = 1, n
      do i = 1, m
        acc = 0.0_wp
        do l = 1, k
          an = tn
          if (an) then
            av = a(i + (l-1)*lda)
          else
            av = a(l + (i-1)*lda)
          end if
          bn = tt
          if (bn) then
            bv = b(l + (j-1)*ldb)
          else
            bv = b(j + (l-1)*ldb)
          end if
          acc = acc + av*bv
        end do
        c(i + (j-1)*ldc) = alpha*acc + beta*c(i + (j-1)*ldc)
      end do
    end do
  end subroutine sgemm

end module fortran_blas_mod
