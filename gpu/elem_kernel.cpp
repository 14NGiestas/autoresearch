// gpu/elem_kernels.cpp -- the small elementwise steps of the layer backward.
//
// The layer backward adds two vectors in two places and sums three vectors in
// one place. The CPU code writes those loops in Fortran. On the GPU they must
// be kernels, because a host loop over a device buffer costs a copy each way.
//
// Three calls:
//   vec_add_inplace  dst[i] += src[i]
//   vec_sum3         dst[i] = a[i] + b[i] + c[i]
//   vec_zero         dst[i] = 0
//
// The kernels write every element, so a stale value cannot survive.
#include <hip/hip_runtime.h>
#include <stdint.h>

__global__ void vec_add_kernel(float* __restrict__ dst, const float* __restrict__ src,
                               int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] += src[i];
}

__global__ void vec_sum3_kernel(float* __restrict__ dst, const float* __restrict__ a,
                                const float* __restrict__ b, const float* __restrict__ c,
                                int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = a[i] + b[i] + c[i];
}

__global__ void vec_zero_kernel(float* __restrict__ dst, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = 0.0f;
}

extern "C" int vec_add_inplace(float* dst, const float* src, int64_t n) {
  if (n <= 0) return -1;
  int threads = 256;
  int64_t blocks = (n + threads - 1) / threads;
  hipLaunchKernelGGL(vec_add_kernel, dim3((unsigned)blocks), dim3(threads), 0, 0,
                     dst, src, n);
  return (int)hipDeviceSynchronize();
}

extern "C" int vec_sum3(float* dst, const float* a, const float* b, const float* c,
                        int64_t n) {
  if (n <= 0) return -1;
  int threads = 256;
  int64_t blocks = (n + threads - 1) / threads;
  hipLaunchKernelGGL(vec_sum3_kernel, dim3((unsigned)blocks), dim3(threads), 0, 0,
                     dst, a, b, c, n);
  return (int)hipDeviceSynchronize();
}

extern "C" int vec_zero(float* dst, int64_t n) {
  if (n <= 0) return -1;
  int threads = 256;
  int64_t blocks = (n + threads - 1) / threads;
  hipLaunchKernelGGL(vec_zero_kernel, dim3((unsigned)blocks), dim3(threads), 0, 0,
                     dst, n);
  return (int)hipDeviceSynchronize();
}

// The head: cross entropy over the vocabulary, one block per token row.
// The forward writes the per-row nll. The host sums the rows.
// The backward writes the gradient of the logits. Both follow
// src/lib/fortran_backward.f90 (xent_fwd and xent_bwd) with the target as a
// 1-based index.
__global__ void ce_fwd_kernel(const float* __restrict__ logits,
                              const int* __restrict__ targets,
                              float* __restrict__ nll, int V) {
  extern __shared__ float sh[];
  int row = blockIdx.x;
  int t = threadIdx.x, n = blockDim.x;
  const float* lr = logits + (size_t)row * V;
  float m = -INFINITY;
  for (int j = t; j < V; j += n) if (lr[j] > m) m = lr[j];
  sh[t] = m;
  __syncthreads();
  for (int s = n / 2; s > 0; s >>= 1) {
    if (t < s && sh[t + s] > sh[t]) sh[t] = sh[t + s];
    __syncthreads();
  }
  m = sh[0];
  float acc = 0.0f;
  for (int j = t; j < V; j += n) acc += __expf(lr[j] - m);
  sh[t] = acc;
  __syncthreads();
  for (int s = n / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] += sh[t + s];
    __syncthreads();
  }
  if (t == 0) nll[row] = (m + logf(sh[0])) - lr[targets[row] - 1];
}

__global__ void ce_bwd_kernel(const float* __restrict__ logits,
                              const int* __restrict__ targets,
                              float* __restrict__ dl, float scale, int V) {
  extern __shared__ float sh[];
  int row = blockIdx.x;
  int t = threadIdx.x, n = blockDim.x;
  const float* lr = logits + (size_t)row * V;
  float* dr = dl + (size_t)row * V;
  float m = -INFINITY;
  for (int j = t; j < V; j += n) if (lr[j] > m) m = lr[j];
  sh[t] = m;
  __syncthreads();
  for (int s = n / 2; s > 0; s >>= 1) {
    if (t < s && sh[t + s] > sh[t]) sh[t] = sh[t + s];
    __syncthreads();
  }
  m = sh[0];
  float acc = 0.0f;
  for (int j = t; j < V; j += n) acc += __expf(lr[j] - m);
  sh[t] = acc;
  __syncthreads();
  for (int s = n / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] += sh[t + s];
    __syncthreads();
  }
  float inv = 1.0f / sh[0];
  for (int j = t; j < V; j += n) dr[j] = __expf(lr[j] - m) * inv * scale;
  // The one-hot write must wait for every thread to finish its write.
  // Without the barrier thread 0 can subtract scale first, and the owner of
  // that element then overwrites it. The target gradient would vanish.
  __syncthreads();
  if (t == 0) dr[targets[row] - 1] -= scale;
}

extern "C" int ce_fwd(const float* logits, const int* targets, float* nll,
                      int rows, int V) {
  if (rows <= 0 || V <= 0) return -1;
  int threads = 128;
  hipLaunchKernelGGL(ce_fwd_kernel, dim3((unsigned)rows), dim3(threads),
                     threads * sizeof(float), 0, logits, targets, nll, V);
  return (int)hipDeviceSynchronize();
}

extern "C" int ce_bwd(const float* logits, const int* targets, float* dl,
                      float scale, int rows, int V) {
  if (rows <= 0 || V <= 0) return -1;
  int threads = 128;
  hipLaunchKernelGGL(ce_bwd_kernel, dim3((unsigned)rows), dim3(threads),
                     threads * sizeof(float), 0, logits, targets, dl, scale, V);
  return (int)hipDeviceSynchronize();
}
