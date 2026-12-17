#ifndef CNN_GEMM_H
#define CNN_GEMM_H
#include <stddef.h>
/* Row-major contiguous buffers: A[m,k], B[k,n], C[m,n].
 * Add into C, dA and dB; inputs must not overlap outputs. dA/dB may
 * be NULL (not requested) or the same buffer for a shared operand.
 * Dimensions and storage sizes must be validated by the caller.
 * Mode: 0=plain, 1=blocked, 2=AVX2 microkernel (blocked fallback without explicit SIMD). */
void gemm_forward(double *c,const double *a,const double *b,size_t m,size_t k,size_t n,int blocked);
void gemm_backward(double *da,double *db,const double *a,const double *b,const double *g,size_t m,size_t k,size_t n,int blocked);
#endif
