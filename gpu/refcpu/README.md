# refcpu -- a pinned copy of the CPU reference kernels

These six files are copies of `src/lib/`. The GPU checker compiles them and
calls them as the CPU reference.

Why a copy. Another agent edits `src/lib/fortran_attn.f90` and the other
library files. A checker that reads the live tree changes under its feet, and a
result then depends on the moment it ran. This copy pins the reference.

What is inside, and where it came from:

| file | source |
|---|---|
| fortran_kinds.f90 | src/lib/fortran_kinds.f90 |
| fortran_math.f90 | src/lib/fortran_math.f90 |
| fortran_backward.f90 | src/lib/fortran_backward.f90 |
| fortran_rmsnorm.f90 | src/lib/fortran_rmsnorm.f90 |
| fortran_rope.f90 | src/lib/fortran_rope.f90 |
| fortran_attn.f90 | src/lib/fortran_attn.f90 |

Taken on 2026-09-21, at 23:26 UTC. The sha256 of each file is in
`SHA256SUMS`.

`gpu/naive_blas_mod.f90` supplies the `fortran_blas_mod` module, because
`fortran_attn.f90` takes `sgemm` from it. That module wraps OpenBLAS, whose
library path lives in the nix store. The naive module does the same call with a
plain loop, so the checker needs no store path.

The copy carries the phase hooks that `src/lib/fortran_attn.f90` holds today
(`ap_go`, `ap_lap`). They call `system_clock`. The CPU time of the checker
therefore includes that small overhead.

To refresh the copy, copy the files again and rebuild.
