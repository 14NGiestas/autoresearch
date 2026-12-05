! repl/state.f90 — session state for the interactive REPL.
!
! Aggregates the per-turn buffers (KV cache, RoPE tables, logits, history)
! into a single derived type so the main loop stops allocating/deallocating
! by hand every turn. The type owns its memory; cleanup() frees it all.

module repl_state
  use iso_c_binding
  implicit none
  integer, parameter :: sp = c_float

  type :: session_t
    integer :: max_seq_len = 2048
    integer :: n_layer, d_model, n_head, n_kv, hd, vocab_size
    integer :: keep_hist = 0
    integer :: clen = 0
    integer(c_int64_t) :: rng = 12345_c_int64_t

    ! KV cache: flat (n_layer * max_seq_len * n_kv_head * hd)
    real(sp), allocatable :: ckv(:), cvv(:)
    ! RoPE tables for the current turn
    real(sp), allocatable :: cos_b(:), sin_b(:)
    ! One-row logits buffer (B=1)
    real(sp), allocatable :: out1(:)
    ! Optional full logits for QK-hop mode (B * max_seq_len * vocab)
    real(sp), allocatable :: outfull(:)
    ! Conversation history ids (no BOS), capped at keep_hist
    integer, allocatable :: hist(:)
    ! Model weights, loaded once from the checkpoint directory.
    real(sp), allocatable :: wte(:), lm(:), c_q(:), c_k(:), c_v(:), c_pr(:), c_fc(:), c_pr2(:)

  contains
    procedure :: init
    procedure :: reset_kv
    procedure :: prepare_rope
    procedure :: update_history
    procedure :: cleanup
  end type session_t

contains

  subroutine init(self, n_layer, d_model, n_head, n_kv, hd, vocab_size, &
      max_seq_len, keep_hist)
    class(session_t), intent(inout) :: self
    integer, intent(in) :: n_layer, d_model, n_head, n_kv, hd, vocab_size
    integer, intent(in) :: max_seq_len, keep_hist

    self%n_layer = n_layer
    self%d_model = d_model
    self%n_head = n_head
    self%n_kv = n_kv
    self%hd = hd
    self%vocab_size = vocab_size
    self%max_seq_len = max_seq_len
    self%keep_hist = keep_hist
    self%clen = 0

    ! Pre-allocate the maximum buffers so no realloc happens mid-turn.
    allocate(self%ckv(n_layer * max_seq_len * n_kv * hd))
    allocate(self%cvv(n_layer * max_seq_len * n_kv * hd))
    allocate(self%out1(vocab_size))
    allocate(self%outfull(self%max_seq_len * self%vocab_size))
  end subroutine init

  subroutine reset_kv(self)
    class(session_t), intent(inout) :: self
    self%ckv = 0.0_sp
    self%cvv = 0.0_sp
    self%clen = 0
  end subroutine reset_kv

  subroutine prepare_rope(self, ntot)
    class(session_t), intent(inout) :: self
    integer, intent(in) :: ntot
    integer :: i, j, d2
    real(sp) :: theta, ang

    d2 = self%hd / 2
    if (allocated(self%cos_b)) deallocate(self%cos_b, self%sin_b)
    allocate(self%cos_b(ntot * d2), self%sin_b(ntot * d2))

    do i = 1, ntot
      do j = 1, d2
        theta = 10000.0_sp ** (-2.0_sp * real(j - 1, sp) / real(self%hd, sp))
        ang = real(i - 1, sp) * theta
        self%cos_b((i - 1) * d2 + j) = cos(ang)
        self%sin_b((i - 1) * d2 + j) = sin(ang)
      end do
    end do
  end subroutine prepare_rope

  subroutine update_history(self, new_tokens)
    class(session_t), intent(inout) :: self
    integer, intent(in) :: new_tokens(:)
    integer, allocatable :: temp_hist(:)

    if (self%keep_hist <= 0) return

    if (allocated(self%hist)) then
      temp_hist = [self%hist, new_tokens]
      if (size(temp_hist) > self%keep_hist) then
        self%hist = temp_hist(size(temp_hist) - self%keep_hist + 1:)
      else
        self%hist = temp_hist
      end if
    else
      self%hist = new_tokens
    end if
  end subroutine update_history

  subroutine cleanup(self)
    class(session_t), intent(inout) :: self
    if (allocated(self%ckv)) deallocate(self%ckv, self%cvv)
    if (allocated(self%cos_b)) deallocate(self%cos_b, self%sin_b)
    if (allocated(self%out1)) deallocate(self%out1)
    if (allocated(self%outfull)) deallocate(self%outfull)
    if (allocated(self%hist)) deallocate(self%hist)
  end subroutine cleanup

end module repl_state