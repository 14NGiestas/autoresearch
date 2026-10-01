#!/usr/bin/env bash
# gpu/build.sh -- build one gpu/ program against native rocBLAS.
#
# Run it inside the rocm shell:
#   nix develop .#rocm --command gpu/build.sh layer_bwd_wall.f90
#
# The script compiles every gpu/*_kernel.cpp once and caches the object files.
# It links with gfortran, because hipcc is a clang driver and has no gfortran
# runtime. The output binary lands in gpu/bin/.
#
# Arguments:
#   $1        the main .f90 source, a name relative to gpu/
#   $2 ...    more .f90 sources, also relative to gpu/ or to the repo root
#
# The module hip_gemm_mod.f90 and bwd_layer_mod.f90 always build first.
# Extra .f90 files build after them and BEFORE the main program.
# Put a module before the code that uses it, exactly as Fortran needs.
#
# A program that checks the GPU against the repository CPU backward needs the
# library sources. This table names them, so the caller does not repeat the
# list. The checker takes them from gpu/refcpu/, a pinned copy. See the README
# in that directory for the reason.
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
MAIN=$1
shift
MODS=(hip_gemm_mod.f90 bwd_layer_mod.f90)
case "$(basename "$MAIN")" in
  layer_bwd_gpu.f90)
    LIBREF=(naive_blas_mod.f90 refcpu/fortran_kinds.f90 refcpu/fortran_math.f90 \
      refcpu/fortran_backward.f90 refcpu/fortran_rmsnorm.f90 \
      refcpu/fortran_rope.f90 refcpu/fortran_attn.f90)
    ;;
  step_gpu.f90)
    # The full step needs the whole CPU library, and it needs a fast CPU BLAS.
    LIBREF=(refcpu/fortran_kinds.f90 refcpu/fortran_math.f90 \
      refcpu/fortran_blas_gpu.f90 refcpu/fortran_blas.f90 \
      refcpu/fortran_backward.f90 refcpu/fortran_rmsnorm.f90 \
      refcpu/fortran_rope.f90 refcpu/fortran_attn.f90 \
      refcpu/fortran_linear.f90 refcpu/fortran_adamw.f90 \
      refcpu/fortran_muon.f90 refcpu/fortran_qkhop.f90 \
      refcpu/fortran_train.f90)
    CPUBLAS=1
    ;;
  *)
    LIBREF=()
    ;;
esac
CPUBLAS=${CPUBLAS:-0}
if [ "$CPUBLAS" = "1" ]; then
  OB=$(nix eval --raw nixpkgs#openblas.outPath)
  BLASFLAGS=(-L"$OB/lib" -lopenblas -Wl,-rpath,"$OB/lib")
else
  BLASFLAGS=()
fi
OUT=bin/"$(basename "$MAIN" .f90)"

H=$(dirname "$(dirname "$(command -v hipfc)")")
RB=$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep rocblas | head -1)
CL=$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep 'clr-' | head -1)
[ -n "$RB" ] || { echo "build.sh: run me inside the rocm shell"; exit 2; }
[ -n "$CL" ] || { echo "build.sh: no clr library in LD_LIBRARY_PATH"; exit 2; }
HIPI=$H/include

mkdir -p bin obj

# Compile each kernel when its source is newer than the object file.
for SRC in *_kernel.cpp; do
  OBJ=obj/"$(basename "$SRC" .cpp)".o
  if [ ! -f "$OBJ" ] || [ "$SRC" -nt "$OBJ" ]; then
    hipcc -O2 -c "$SRC" -o "$OBJ"
    echo "[build.sh] hipcc $SRC"
  fi
done

gfortran -O2 -fopenmp -Wall -cpp -Jobj -Iobj \
  -I"$HIPI/hipfort/amdgcn" -I"$HIPI" -I. \
  "${MODS[@]}" "${LIBREF[@]}" "$@" "$MAIN" obj/*.o -o "$OUT" \
  "${BLASFLAGS[@]}" \
  -L"$H/lib" -lhipfort-amdgcn -L"$RB" -lrocblas -L"$CL" -lamdhip64
echo "[build.sh] $OUT"
