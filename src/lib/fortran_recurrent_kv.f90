! lib/fortran_recurrent_kv.f90 - Recurrent linear attention context cache.
!
! Implements a constant-size context cache for autoregressive models.
! The recurrent state matrix replaces sequential key-value storage.
! State size remains fixed at (head_dim, head_dim) per head per layer.
!
! Equations:
!   S_t = alpha * S_{t-1} + k_t (x) v_t
!   y_t = scale * q_t * S_t
!
! All arrays are row-major flat real(wp) buffers.

module fortran_recurrent_kv_mod
  use iso_c_binding
  use fortran_kinds_mod, only: wp
  implicit none
contains

  ! Zero all elements in a recurrent state buffer.
  subroutine recurrent_kv_zero(state, total_size)
    integer(c_int), intent(in) :: total_size
    real(wp), intent(inout) :: state(:)
    integer :: i

    !$omp parallel do
    do i = 1, total_size
      state(i) = 0.0_wp
    end do
    !$omp end parallel do
  end subroutine recurrent_kv_zero

  ! Single-step recurrent attention update and query projection.
  ! q:     (BB, HH, DD)
  ! k, v:  (BB, K_HH, DD)
  ! state: (BB, K_HH, DD, DD) flat buffer
  ! y:     (BB, HH, DD)
  subroutine recurrent_attn_step(q, k, v, state, y, BB, HH, K_HH, DD, alpha)
    integer(c_int), intent(in) :: BB, HH, K_HH, DD
    real(wp), intent(in)  :: q(:), k(:), v(:)
    real(wp), intent(inout) :: state(:)
    real(wp), intent(out) :: y(:)
    real(wp), intent(in)  :: alpha

    integer :: ia, ik, ih, r, c, rep
    integer :: state_base, k_base, v_base, q_base, y_base
    real(wp) :: scale, acc, kval

    scale = 1.0_wp / sqrt(real(DD, wp))
    rep = HH / K_HH

    ! 1. Update state matrices for each KV head
    !$omp parallel do collapse(2) private(ia, ik, state_base, k_base, v_base, r, c, kval)
    do ia = 1, BB
      do ik = 1, K_HH
        state_base = ((ia - 1) * K_HH + (ik - 1)) * DD * DD
        k_base = ((ia - 1) * K_HH + (ik - 1)) * DD
        v_base = ((ia - 1) * K_HH + (ik - 1)) * DD

        do r = 1, DD
          kval = k(k_base + r)
          do c = 1, DD
            state(state_base + (r - 1) * DD + c) = &
                alpha * state(state_base + (r - 1) * DD + c) + &
                kval * v(v_base + c)
          end do
        end do
      end do
    end do
    !$omp end parallel do

    ! 2. Query projection for each query head
    !$omp parallel do collapse(2) private(ia, ih, ik, state_base, q_base, y_base, c, r, acc)
    do ia = 1, BB
      do ih = 1, HH
        ik = (ih - 1) / rep + 1
        state_base = ((ia - 1) * K_HH + (ik - 1)) * DD * DD
        q_base = ((ia - 1) * HH + (ih - 1)) * DD
        y_base = ((ia - 1) * HH + (ih - 1)) * DD

        do c = 1, DD
          acc = 0.0_wp
          do r = 1, DD
            acc = acc + q(q_base + r) * state(state_base + (r - 1) * DD + c)
          end do
          y(y_base + c) = acc * scale
        end do
      end do
    end do
    !$omp end parallel do
  end subroutine recurrent_attn_step

  ! Full-sequence recurrent scan over TT tokens.
  ! q:    (BB, TT, HH, DD)
  ! k, v: (BB, TT, K_HH, DD)
  ! y:    (BB, TT, HH, DD)
  subroutine recurrent_attn_forward(q, k, v, y, BB, TT, HH, K_HH, DD, alpha)
    integer(c_int), intent(in) :: BB, TT, HH, K_HH, DD
    real(wp), intent(in)  :: q(:), k(:), v(:)
    real(wp), intent(out) :: y(:)
    real(wp), intent(in)  :: alpha

    real(wp), allocatable :: state(:)
    real(wp), allocatable :: q1(:), k1(:), v1(:), y1(:)
    integer :: t, q_stride, kv_stride, state_size
    integer :: q_off, kv_off

    q_stride = BB * HH * DD
    kv_stride = BB * K_HH * DD
    state_size = BB * K_HH * DD * DD

    allocate(state(state_size))
    allocate(q1(q_stride))
    allocate(k1(kv_stride))
    allocate(v1(kv_stride))
    allocate(y1(q_stride))

    call recurrent_kv_zero(state, state_size)

    do t = 1, TT
      q_off = (t - 1) * q_stride
      kv_off = (t - 1) * kv_stride

      q1(1:q_stride) = q(q_off + 1 : q_off + q_stride)
      k1(1:kv_stride) = k(kv_off + 1 : kv_off + kv_stride)
      v1(1:kv_stride) = v(kv_off + 1 : kv_off + kv_stride)

      call recurrent_attn_step(q1, k1, v1, state, y1, BB, HH, K_HH, DD, alpha)

      y(q_off + 1 : q_off + q_stride) = y1(1:q_stride)
    end do

    deallocate(state, q1, k1, v1, y1)
  end subroutine recurrent_attn_forward

end module fortran_recurrent_kv_mod
