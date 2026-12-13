#ifndef MATRIX_H
#define MATRIX_H
#include <stddef.h>
#include <stdint.h>
typedef struct { size_t rows, cols; double *data; } Matrix;
typedef struct { uint64_t state; } RNG;
int mat_init(Matrix *m, size_t rows, size_t cols);
void mat_free(Matrix *m);
void mat_zero(Matrix *m);
int mat_mul(Matrix *out, const Matrix *a, const Matrix *b);
int mat_transpose(Matrix *out, const Matrix *a);
int mat_add(Matrix *out, const Matrix *a, const Matrix *b);
int mat_hadamard(Matrix *out, const Matrix *a, const Matrix *b);
void mat_scale(Matrix *m, double x);
uint64_t rng_next(RNG *r);
double rng_uniform(RNG *r);
size_t rng_bounded(RNG *r, size_t n);
void mat_init_weights(Matrix *m, RNG *r, int relu);
#endif
