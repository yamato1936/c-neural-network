#ifndef NN_H
#define NN_H
#include "matrix.h"
typedef struct { Matrix w,b,gw,gb,a,d; } Layer;
typedef struct { size_t input, count; Layer *layers; double logsum, maxlogit; } NN;
/* All non-final layers use ReLU; final layer uses softmax. */
int nn_init(NN *net,const size_t *sizes,size_t n,uint64_t seed);
void nn_free(NN *net);
const double *nn_forward(NN *net,const double *x);
double nn_loss(NN *net,const double *x,size_t y);
void nn_zero_grad(NN *net);
/* Runs forward and accumulates unscaled gradients for one sample. */
double nn_backward(NN *net,const double *x,size_t y);
void nn_step(NN *net,double lr,size_t batch);
size_t nn_predict(NN *net,const double *x);
size_t nn_argmax(const double *p,size_t n);
size_t nn_parameters(const NN *net);
/* Load into a zero-initialized or valid NN; failure leaves it unchanged. */
int nn_save(const NN *net,const char *path);
int nn_load(NN *net,const char *path);
/* Adam state is separate from model parameters. Initialize once, free before
 * reinitializing or replacing the associated network. */
typedef struct { const Layer *layers; size_t parameters; uint64_t steps; double *m,*v; double beta1,beta2,epsilon,power1,power2; } Adam;
int adam_init(Adam *a,const NN *net,double beta1,double beta2,double eps);
void adam_free(Adam *a);
int adam_step(Adam *a,NN *net,double lr,size_t batch);
#endif
