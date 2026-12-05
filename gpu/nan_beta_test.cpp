// gpu/nan_beta_test.c -- does rocBLAS read C when beta = 0?
//
// The backward writes most gradient buffers with beta = 0. If the rocBLAS
// kernel still reads C to compute beta * C, then a stale NaN in C gives
// 0 * NaN = NaN, and the result is NaN. This test fills C with NaN, runs the
// GEMM of the language-model head with beta = 0, and counts the NaN in the
// result.
//
// Run inside the rocm shell, one sbatch job, never in the foreground.
#include <hip/hip_runtime.h>
#include <math.h>
#include <rocblas/rocblas.h>
#include <stdio.h>
#include <stdlib.h>

static int run_case(rocblas_handle h, rocblas_operation opa,
                    rocblas_operation opb, int m, int n, int k,
                    int fill_nan, const char *tag) {
  float *A, *B, *C, *hA, *hB, *hC, *hO;
  float alpha = 1.0f, beta = 0.0f;
  size_t sa, sb, sc;
  long i;
  int nb = 0;
  /* The buffers use the leading dimension that the column-major call needs. */
  int lda = (opa == rocblas_operation_none) ? m : k;
  int ldb = (opb == rocblas_operation_none) ? k : n;
  sa = (size_t)lda * k * 4;
  sb = (size_t)ldb * n * 4;
  sc = (size_t)m * n * 4;
  hipMalloc((void **)&A, sa);
  hipMalloc((void **)&B, sb);
  hipMalloc((void **)&C, sc);
  hA = (float *)malloc(sa);
  hB = (float *)malloc(sb);
  hC = (float *)malloc(sc);
  for (i = 0; i < (long)(sa / 4); i++) hA[i] = 0.01f;
  for (i = 0; i < (long)(sb / 4); i++) hB[i] = 0.01f;
  for (i = 0; i < (long)(sc / 4); i++) hC[i] = fill_nan ? NAN : 0.0f;
  hipMemcpy(A, hA, sa, hipMemcpyHostToDevice);
  hipMemcpy(B, hB, sb, hipMemcpyHostToDevice);
  hipMemcpy(C, hC, sc, hipMemcpyHostToDevice);
  rocblas_sgemm(h, opa, opb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, m);
  hipDeviceSynchronize();
  hO = (float *)malloc(sc);
  hipMemcpy(hO, C, sc, hipMemcpyDeviceToHost);
  for (i = 0; i < (long)(sc / 4); i++)
    if (isnan(hO[i])) nb++;
  printf("  %-28s C=%-4s  nan=%d of %ld  C[0]=%g\n", tag,
         fill_nan ? "NaN" : "0", nb, (long)(sc / 4), hO[0]);
  hipFree(A); hipFree(B); hipFree(C);
  free(hA); free(hB); free(hC); free(hO);
  return nb;
}

int main(void) {
  rocblas_handle h;
  int bad = 0;
  hipGetDevice(&bad);
  rocblas_create_handle(&h);
  /* the head GEMM: C(768,8192) = A(768,1024) . B(8192,1024)^T */
  bad = run_case(h, rocblas_operation_none, rocblas_operation_transpose,
                 768, 8192, 1024, 0, "head, clean C");
  bad += run_case(h, rocblas_operation_none, rocblas_operation_transpose,
                  768, 8192, 1024, 1, "head, NaN C");
  /* a layer GEMM: C(3072,768) = A(3072,1024) . B(768,1024)^T */
  bad += run_case(h, rocblas_operation_none, rocblas_operation_transpose,
                  3072, 768, 1024, 1, "down dw, NaN C");
  /* a plain GEMM: C(3072,1024) = A(3072,768) . B(768,1024) */
  bad += run_case(h, rocblas_operation_none, rocblas_operation_none,
                  3072, 1024, 768, 1, "down dx, NaN C");
  rocblas_destroy_handle(h);
  printf("VERDICT: %s\n", bad > 0 ? "rocBLAS READS C when beta=0"
                                 : "rocBLAS ignores C when beta=0");
  return bad > 0 ? 1 : 0;
}
