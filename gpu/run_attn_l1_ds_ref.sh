#!/usr/bin/env bash
# gpu/run_attn_l1_ds_ref.sh -- build and run the double precision dS reference.
#
# The program links the real attention module. Link with gfortran, never hipcc.
# The scratch directory is gpu/build_ds_ref and only this script writes there.
# EXTRA_FLAGS adds compiler flags, LOG_SUFFIX names the log file.
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
BD=gpu/build_ds_ref
LOG="gpu/attn_l1_ds_ref${LOG_SUFFIX:-}.log"
mkdir -p "$BD"

F90FLAGS="-cpp -O2 -fopenmp -ffree-line-length-none ${EXTRA_FLAGS:-}"

for f in src/lib/fortran_kinds.f90 src/lib/fortran_math.f90 \
         src/lib/fortran_blas_gpu.f90 src/lib/fortran_blas.f90 \
         src/lib/fortran_attn.f90; do
  gfortran $F90FLAGS -J "$BD" -c "$f" -o "$BD/$(basename "$f" .f90).o"
done

gfortran $F90FLAGS -I "$BD" -J "$BD" gpu/attn_l1_ds_ref.f90 \
  "$BD"/fortran_kinds.o "$BD"/fortran_math.o "$BD"/fortran_blas_gpu.o \
  "$BD"/fortran_blas.o "$BD"/fortran_attn.o \
  -o "$BD/attn_l1_ds_ref" -lopenblas

"$BD/attn_l1_ds_ref" | tee "$LOG"
echo "# provenance" | tee -a "$LOG"
echo "# flags: $F90FLAGS" | tee -a "$LOG"
echo "# hash: $(sha256sum src/lib/fortran_attn.f90 src/lib/fortran_blas.f90 gpu/attn_l1_ds_ref.f90 | awk '{print $1}' | tr '\n' ' ')" | tee -a "$LOG"
echo "# commit: $(git rev-parse --short HEAD)" | tee -a "$LOG"
