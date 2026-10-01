! gpu/dev_info.f90 -- print the device limits that the wall report needs.
program dev_info
  use iso_c_binding
  use hipfort
  implicit none
  integer :: ierr, dev, i
  type(hipDeviceProp_t) :: p
  character(len=256) :: nm
  ierr = hipGetDevice(dev)
  if (ierr /= 0) then
    print '(A,I0)', 'hipGetDevice failed: ', ierr
    error stop 2
  end if
  ierr = hipGetDeviceProperties(p, dev)
  if (ierr /= 0) then
    print '(A,I0)', 'hipGetDeviceProperties failed: ', ierr
    error stop 2
  end if
  nm = ' '
  do i = 1, 256
    nm(i:i) = p%name(i)
  end do
  print '(A,A)', 'name:  ', trim(nm)
  print '(A,I0)', 'compute units: ', p%multiProcessorCount
  print '(A,I0,A)', 'clock: ', p%clockRate, ' kHz'
end program dev_info
