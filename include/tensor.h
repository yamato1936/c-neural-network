#ifndef CNN_TENSOR_H
#define CNN_TENSOR_H
#include "matrix.h"
#include "tensor_memory.h"
typedef size_t TDValue;
#define TD_INVALID SIZE_MAX
typedef struct TDNode TDNode;
typedef struct { TDNode *nodes; size_t count,capacity; TDMemory memory; int blocked; double gemm_forward_seconds,gemm_backward_seconds; size_t gemm_forward_calls,gemm_backward_calls; } TDTape;
/* Select GEMM kernel before the first node: 0=plain, 1=blocked, 2=micro. */
int td_set_gemm(TDTape *t,int blocked);
/* Configure only a fresh, zero-initialized tape. Default: heap, no timing. */
int td_configure(TDTape *t,int pool,int profile);
/* IDs are tape-local, invalid after reset. Leaves copy input data. */
void td_reset(TDTape *t);
void td_free(TDTape *t);
TDValue td_leaf(TDTape *t,size_t rows,size_t cols,const double *data,int requires_grad);
TDValue td_add(TDTape *t,TDValue a,TDValue b);
TDValue td_sub(TDTape *t,TDValue a,TDValue b);
TDValue td_mul(TDTape *t,TDValue a,TDValue b);
TDValue td_div(TDTape *t,TDValue a,TDValue b);
TDValue td_matmul(TDTape *t,TDValue a,TDValue b);
TDValue td_bias(TDTape *t,TDValue a,TDValue b);
TDValue td_relu(TDTape *t,TDValue a);
TDValue td_tanh(TDTape *t,TDValue a);
TDValue td_sum(TDTape *t,TDValue a);
TDValue td_mean(TDTape *t,TDValue a);
TDValue td_cross_entropy(TDTape *t,TDValue logits,const size_t *labels,size_t n);
/* Returned matrices are borrowed; do not retain across tape mutation. */
const Matrix *td_value(const TDTape *t,TDValue a);
const Matrix *td_grad(const TDTape *t,TDValue a);
/* Scalar output only; clear all gradients before every backward. */
int td_backward(TDTape *t,TDValue loss);
#endif
