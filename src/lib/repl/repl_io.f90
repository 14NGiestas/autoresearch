! repl/repl_io.f90 — REPL input reading.
!
! Reads multi-line input until an empty line or EOF. Keeps
! stdin handling out of the orchestrator.

module repl_io
  use iso_fortran_env, only: output_unit
  implicit none
contains

  subroutine read_multiline_input(prompt, linebuf, nlen, ios)
    character(len=*), intent(in) :: prompt
    character(len=*), intent(out) :: linebuf
    integer, intent(out) :: nlen, ios
    character(len=8192) :: chunk_buf
    integer :: accum_len, chunk_len

    write (0, '(A)', advance='no') prompt
    linebuf = ""
    nlen = 0
    ios = 0
    accum_len = 0

    do
      read (*, '(A)', iostat=ios) chunk_buf
      if (ios /= 0) exit
      chunk_len = len_trim(chunk_buf)
      if (chunk_len == 0) exit ! blank line = send

      if (accum_len > 0) then
        linebuf = linebuf(1:accum_len) // char(10) // chunk_buf(1:chunk_len)
        accum_len = accum_len + 1 + chunk_len
      else
        linebuf = chunk_buf(1:chunk_len)
        accum_len = chunk_len
      end if
    end do

    if (ios /= 0 .and. accum_len == 0) then
      nlen = 0
      return
    end if
    nlen = accum_len
  end subroutine read_multiline_input

end module repl_io
