#include "matrix.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
int mat_init(Matrix *m, size_t rows, size_t cols) {
    if (!m) return 0;
    *m = (Matrix){0};
    if (!rows || !cols || rows > SIZE_MAX / cols || rows * cols > SIZE_MAX / sizeof(double)) return 0;
    m->data = calloc(rows * cols, sizeof(double));
    if (!m->data) return 0;
    m->rows = rows; m->cols = cols; return 1;
}
void mat_free(Matrix *m) { if (m) { free(m->data); *m = (Matrix){0}; } }
void mat_zero(Matrix *m) { memset(m->data, 0, m->rows * m->cols * sizeof(double)); }
static int same(const Matrix *a, const Matrix *b) { return a->rows == b->rows && a->cols == b->cols; }
int mat_mul(Matrix *o, const Matrix *a, const Matrix *b) {
    if (a->cols != b->rows || o->rows != a->rows || o->cols != b->cols || o->data == a->data || o->data == b->data) return 0;
    mat_zero(o);
    for (size_t i=0;i<a->rows;i++) for (size_t k=0;k<a->cols;k++) {
        double x=a->data[i*a->cols+k];
        for (size_t j=0;j<b->cols;j++) o->data[i*o->cols+j]+=x*b->data[k*b->cols+j];
    }
    return 1;
}
int mat_transpose(Matrix *o, const Matrix *a) {
    if (o->rows != a->cols || o->cols != a->rows || o->data == a->data) return 0;
    for(size_t i=0;i<a->rows;i++) for(size_t j=0;j<a->cols;j++) o->data[j*o->cols+i]=a->data[i*a->cols+j];
    return 1;
}
int mat_add(Matrix *o,const Matrix *a,const Matrix *b) {
    if(!same(o,a)||!same(a,b)) return 0;
    for(size_t i=0;i<a->rows*a->cols;i++) o->data[i]=a->data[i]+b->data[i];
    return 1;
}
int mat_hadamard(Matrix *o,const Matrix *a,const Matrix *b) {
    if(!same(o,a)||!same(a,b)) return 0;
    for(size_t i=0;i<a->rows*a->cols;i++) o->data[i]=a->data[i]*b->data[i];
    return 1;
}
void mat_scale(Matrix *m,double x) { for(size_t i=0;i<m->rows*m->cols;i++) m->data[i]*=x; }
/* SplitMix64: deterministic even for seed zero. */
uint64_t rng_next(RNG *r) { uint64_t z=(r->state+=UINT64_C(0x9e3779b97f4a7c15)); z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9); z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb); return z^(z>>31); }
double rng_uniform(RNG *r) { return (double)(rng_next(r)>>11)*0x1.0p-53; }
size_t rng_bounded(RNG *r,size_t n) { if(!n) return 0; uint64_t b=(uint64_t)n, t=(uint64_t)(-b)%b, x; do{x=rng_next(r);}while(x<t); return (size_t)(x%b); }
void mat_init_weights(Matrix *m,RNG *r,int relu) {
    double bound=sqrt(relu?6.0/(double)m->rows:6.0/((double)m->rows+(double)m->cols));
    for(size_t i=0;i<m->rows*m->cols;i++) m->data[i]=(2*rng_uniform(r)-1)*bound;
}
