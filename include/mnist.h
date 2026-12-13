#ifndef MNIST_H
#define MNIST_H
#include "matrix.h"
typedef struct { size_t count, rows, cols; unsigned char *images,*labels; } MNIST;
int mnist_load(MNIST *d,const char *images,const char *labels);
void mnist_free(MNIST *d);
void mnist_normalize(const MNIST *d,size_t i,double *x);
void shuffle(size_t *indices,size_t n,RNG *r);
#endif
