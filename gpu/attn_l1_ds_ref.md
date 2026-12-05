# L1 attention backward: a double precision dS reference

Date: 2026-09-21. Owner: l1-paradox. Code: gpu/attn_l1_ds_ref.f90.

## The question

Two single precision backwards disagree in L1 mode. attn_bwd and
attn_bwd_sgemm differ by more than 2e-3. Each one passes its own finite
difference test. The finite difference floor in single precision is about
2e-3, so that floor cannot decide the question. The hypotheses hyp_60afbf
and hyp_70d298 record this.

## The instrument

The program gpu/attn_l1_ds_ref.f90 builds a reference that the single
precision paths cannot build.

1. The program replays the causal forward in double precision.
2. The program computes dS by hand in double precision from that P and dP.
3. Central differences of the double precision forward validate the hand dS.

Then the program calls the two real routines on the same case. It prints the
distance from each routine to the reference. It prints the number that the
gate measures too.

## The formula

For each query row: s_i = scale*(q.k_i), r_i = max(s_i,0), S = sum r_i,
P_i = r_i/S, dP_i = dy.v_i.

    dS_i = (s_i > 0) * (dP_i - sum_j P_j dP_j) / S
    dq   = scale * sum_i dS_i k_i
    dk_i = scale * dS_i q          dv_i = P_i dy

## The build and the run

    sbatch gpu/attn_l1_ds_ref.sbatch

The job builds twice. The first build uses the flags of fpm test. The second
build uses the training flags -march=native -ffast-math. The logs are
gpu/attn_l1_ds_ref.log and gpu/attn_l1_ds_ref_fastmath.log. Both builds agree.
Each log ends with the flags, the source hash and the commit.

The repository gate itself stays green:

    sbatch gpu/fpm_test.sbatch

That job runs fortran-fpm test with its own build directory, so src/build
stays untouched. The result is exit 0 with two lines of ===0 failures ===.
The output is gpu/fpm_test.log.

## The result

Four cases. Every error is a max absolute error. The reference scale is
max|gradient| of the case.

| case | shape | hand dS vs f64 FD | naive L1 vs f64 | sgemm L1 vs f64 | naive L1 vs sgemm L1 | sgemm L1 vs naive relu/T |
|---|---|---|---|---|---|---|
| 1 | T=4 D=4, mask all ones | 1.8e-9 | 2.1e-7 | 1.8e-7 | 1.3e-7 | 1.49 |
| 2 | T=4 D=4, mask active | 4.7e-9 | 3.8e-7 | 3.8e-7 | 3.0e-8 | 4.50 |
| 3 | T=8 H=2 | 2.7e-8 | 1.1e-5 | 5.0e-6 | 7.2e-6 | 4.55 |
| 4 | T=32 H=4 KH=2 D=8 | 5.4e-7 | 1.1e-5 | 9.1e-6 | 1.2e-5 | 5.59 |

The dS alone tells the same story. The naive L1 dS sits 4.3e-7 to 1.4e-5
from the double precision dS. The naive relu/T dS sits 7.6 to 11.9 away.

The gate binary reports one more number. For its L1 call it prints
|bwd blas - bwd naive| = 1.04. A fresh build printed the same number, and the
suite was green on that tree. The raw output is in gpu/gate_l1_divergence.txt.

## The verdict

Both single precision L1 backwards are correct. Each one stays within
float32 roundoff of the same double precision gradient, at a relative 2.4e-6
or better. The two L1 paths agree with each other from 3.0e-8 to 1.2e-5.
That spread is pure summation order.

The disagreement does not live between the two L1 paths. It lives between
attn_bwd_sgemm in L1 and attn_bwd in relu/T. Those are two different
functions, with two different dS formulas. The relu/T dS divides dP by T.
The L1 dS divides dP minus its weighted row sum by S. Nothing forces those
two quantities to be close, and they are not.

## The cause of the gate number

src/test/test_kernels.f90 line 1205 reads:

    call attn_bwd(dy, q, k, v, dq2, dk2, dv2, B, T, H, KH, DD, cp, relu)

The call omits relu_l1. For the l1 case the routine then runs in relu/T
mode. The cross-check compares attn_bwd_sgemm in L1 with attn_bwd in relu/T.
The line 1884 call inside test_attn_bwd shows the correct form, which passes
relu_l1=l1.

The fix is one argument on that line. Another agent owns the file, so this
note does not apply it. Until then the gate skips the cross-check in l1.

## The limits

The f64 finite difference floor grows with the reduction length. The worst
case here has a floor of 5.4e-7 absolute, or 9.5e-8 relative. The check
accepts a relative 1e-6, ten times that floor. The step is 1e-5. The largest
case needs that step: a step of 1e-3 crosses the relu kink and lifts the
error to 5.9e-1, and a step of 1e-7 hits double precision roundoff and lifts
it to 5.3e-5. The small cases accept any step from 1e-4 to 1e-7.

This whole instrument is a CPU check. It runs no GPU work. It links no
rocBLAS. It only needs gfortran and openblas.

## Re-verification on the current module

The first run used fortran_attn.f90 hash 7fece64c. Another agent then edited
that file. The edit adds contiguous dummies and OpenMP row loops. It does not
change the L1 dS arithmetic. The new hash is a2305a57. The old logs stay as
gpu/attn_l1_ds_ref_7fece64c.log and gpu/attn_l1_ds_ref_7fece64c_fastmath.log.

The job was re-run on the new hash. Each new log is byte identical to the old
one, except the hash line. Every error figure repeats. The verdict holds on the
current module.

The whole tree does not build now. src/app/repl.f90 fails with an ambiguous sp
from use repl_engine. Another agent split the repl into src/lib/repl. That file
is not ours. The gate was therefore rebuilt in a scratch copy of src with app
removed. See gpu/gate_full_copy.sbatch and gpu/gate_full_copy.log.

The fresh test_kernels reports zero failures. It prints
|bwd blas - bwd naive| = 1.04 and skips the cross-check. Its L1 finite
difference lines repeat the old figures: dq 1.55e-5, dk 1.78e-5, dv 8.20e-6.
So the gate number still comes from the omitted relu_l1 argument.

The copy suite also reports 13 failures in test_st_ckpt. They concern energy
card fields, and only the real tree can attribute them. They are not L1.

## The record

The debug registry at debug/registry.jsonl now holds this resolution.

    hyp_60afbf  refuted    belief 0.01  the naive path is not the defect
    hyp_70d298  refuted    belief 0.02  the cross-check is the wrong instrument here
    hyp_7f7451  supported  belief 0.97  the gate call omits relu_l1

The evidence for each one names gpu/attn_l1_ds_ref.log and
src/test/test_kernels.f90:1205. The re-verification evidence names the module
hash a2305a57 and gpu/gate_full_copy.log.
