#ifndef NN_PARALLEL_H
#define NN_PARALLEL_H
#include "nn.h"
/* Private workspace per worker; weights/biases are borrowed from net.
 * Free before replacing/freeing net. Inputs are contiguous row vectors. */
typedef struct { NN *workers; const Layer *owner; size_t threads,count,input; } NNParallel;
int nn_parallel_init(NNParallel *p,const NN *net,size_t threads);
void nn_parallel_free(NNParallel *p);
/* Replaces net gradients with batch sums. No parameter update occurs. */
int nn_parallel_batch(NNParallel *p,NN *net,const double *x,const size_t *y,size_t n,double *loss,size_t *correct);
#endif
