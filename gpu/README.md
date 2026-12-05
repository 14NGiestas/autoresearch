// o shim mora em src/lib/gpu_shim.cpp, com o caminho GPU sob ARCH_GPU.
//
// attn_l1_ds_ref: a double precision dS reference for the L1 attention
// backward. It decides a question that the single precision finite difference
// cannot. See attn_l1_ds_ref.md, and run gpu/attn_l1_ds_ref.sbatch.

# The GPU backward

Four programs check the backward against the CPU reference in `refcpu/`.
Run them through `sbatch gpu/jobs/bwd_wall.sbatch "prog.f90 args"`.

| program | what it proves |
|---|---|
| `bwd_gemm_check` | the twelve layer GEMMs have the right shape and the right values |
| `layer_bwd_gpu` | one full layer backward matches the CPU backward |
| `layer_bwd_wall` | the wall time of one full backward layer, under three limits |
| `step_gpu` | the full training step matches the CPU step |

`bwd_layer_mod` holds the twelve backward GEMMs. It takes every shape from the
buffer views, so `lda >= m` holds by construction. A bad rocBLAS status stops
the program. A zero status alone is not proof, so `bwd_gemm_check` compares
every output against a double precision CPU reference.

`layer_bwd_gpu` adds the four backward kernels. It checks the gradient of every
weight, the activations `r` and `demd`, and the loss.

`step_gpu` runs the forward, the loss and the backward of the whole model, once
on the CPU and once on the GPU. It compares the loss and the eight gradient
groups. The embedding gather and scatter stay on the host. The comparison
ignores the last digit, because the two paths sum in a different order.

## Timing rules

The timer uses `date_and_time`. Here `system_clock` returns CPU time and reads
zero while the host waits for the GPU. Every shape is warmed before the clock
starts, because the first call pays the Tensile kernel load.

`layer_bwd_wall` checks the rate against three limits. The physical limit is
compute units x 128 lanes x 2 flops x clock. The measured limit is the best
rate of a reference GEMM sweep on the same run. The documented limit is
2300 GFLOP/s, the best shape of `gpu/gpubench.c`. The report prints all three.

## The beta = 0 question

The backward writes most gradients with `beta = 0`. If the rocBLAS kernel read
the output buffer, a stale NaN would give 0 x NaN = NaN. `nan_beta_test.cpp`
fills the output with NaN, runs the head and the layer GEMMs with `beta = 0`,
and counts the NaN in the result. rocBLAS ignores the output buffer here. Run
it in the rocm shell:

    hipcc -O2 -I$(dirname $RB)/include -o gpu/bin/nan_beta_test \
      gpu/nan_beta_test.cpp -L$RB -lrocblas && gpu/bin/nan_beta_test

## The non-finite fault: cause found

`step_gpu` can read a NaN from a device buffer while a step runs. The cause is
the amdgpu SVM page worker. The kernel log names it:

    workqueue: svm_range_restore_work [amdgpu] hogged CPU for >10000us

That worker restores or migrates the pages of a `hipMalloc` buffer. A kernel
that reads a page during the restore gets a poison value. The poison is
0xFFFFFFFF, which is a quiet NaN, so the NaN spreads through the step.

Evidence:

- The three logged worker messages (2026-09-27 22:31:20, 22:32:35, 22:37:50)
  fall inside the three failing jobs (gpubwd_280 spec 3, 281 spec 3, 284
  spec 1). The jobs with no message passed.
- A 9 GiB host memory hog reproduces the fault: 2 of 4 runs fail
  (`logs/nanhunt_293.log`). A no-hog control run just after the hog also
  failed 4 of 6, so the pressure state stays for minutes (`logs/nanhunt_294.log`).
- The phase flags (`GPU_BWD_DIAG=1`) put the first NaN at a random step and a
  random phase: sometimes the forward logits, sometimes the backward at a
  random layer. See `logs/diagstep_295.log`, `logs/diagfwd_296.log`.
- The persistent buffers (weights, cos, sin) stay clean, so no weight is
  corrupted.
- OMP=1 fails like OMP=8, so it is not a host thread race.

What is ruled out: a stale output buffer at `beta = 0` (`nan_beta_test.cpp`),
a corrupted weight, a deterministic shape error, a host thread race, and an
unstable read. Two consecutive bit-exact reads of the same buffer always
agree, so the NaN is really in the device memory.

Reproduce:

    sbatch gpu/jobs/nanhunt.sbatch 9 4 8    # 9 GiB hog, 4 runs
    sbatch gpu/jobs/nanhunt.sbatch 0 6 8    # control, no hog
    dmesg | grep svm_range_restore_work

The compare routine now counts non-finite values and fails loudly, so a broken
run can never look correct.

The candidate fix is pinned memory: `GPU_BWD_PINNED=1` makes `step_gpu`
allocate every buffer with `hipHostMalloc`. Page-locked memory is not
migratable, so the worker cannot move it. `gpu/jobs/nanhunt_pinned.sbatch`
tests it. The result is not in yet.
