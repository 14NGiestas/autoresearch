/* gpu/memhog.cpp -- hold host memory to force amdgpu SVM page restore.
 *
 * The intermittent non-finite in step_gpu aligns with the kernel message
 * "workqueue: svm_range_restore_work [amdgpu] hogged CPU". That worker
 * migrates device pages when host memory is tight. This program holds G
 * gibibytes of touched anonymous memory so the driver must evict and restore
 * the hipMalloc buffers of a GPU job that runs beside it.
 *
 * Usage: memhog <gibibytes> [seconds]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
  size_t gib = (argc > 1) ? (size_t)atoi(argv[1]) : 8;
  int secs = (argc > 2) ? atoi(argv[2]) : 600;
  size_t n = gib * 1024UL * 1024UL * 1024UL;
  unsigned char *p = (unsigned char *)malloc(n);
  if (!p) {
    fprintf(stderr, "memhog: malloc of %zu GiB failed\n", gib);
    return 1;
  }
  memset(p, 0xa5, n);
  /* Touch one byte per page every second so the pages stay resident. */
  for (int s = 0; s < secs; s++) {
    for (size_t j = 0; j < n; j += 4096) p[j] ^= 1;
    sleep(1);
  }
  printf("memhog: held %zu GiB for %d s\n", gib, secs);
  free(p);
  return 0;
}
