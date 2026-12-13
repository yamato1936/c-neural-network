#ifndef NN_KERNELS_H
#define NN_KERNELS_H
#include <stddef.h>
#include <math.h>
#ifdef NN_EXPLICIT_SIMD
#include <immintrin.h>
#endif

/* Contiguous FP64 kernels. Buffers passed to restrict parameters must not overlap.
 * Unaligned loads and scalar tails support arbitrary layer widths. */
static inline void k_axpy(double *restrict dst,const double *restrict src,double scale,size_t n) {
    size_t i=0;
#ifdef NN_EXPLICIT_SIMD
    __m256d s=_mm256_set1_pd(scale);
    for(;n-i>=4;i+=4) _mm256_storeu_pd(dst+i,_mm256_fmadd_pd(s,_mm256_loadu_pd(src+i),_mm256_loadu_pd(dst+i)));
#endif
    for(;i<n;i++) dst[i]+=scale*src[i];
}
static inline void k_add(double *restrict dst,const double *restrict src,size_t n) {
    size_t i=0;
#ifdef NN_EXPLICIT_SIMD
    for(;n-i>=4;i+=4) _mm256_storeu_pd(dst+i,_mm256_add_pd(_mm256_loadu_pd(dst+i),_mm256_loadu_pd(src+i)));
#endif
    for(;i<n;i++) dst[i]+=src[i];
}
static inline double k_dot(const double *x,const double *y,size_t n) {
    size_t i=0;double sum=0;
#ifdef NN_EXPLICIT_SIMD
    __m256d v=_mm256_setzero_pd();
    for(;n-i>=4;i+=4) v=_mm256_fmadd_pd(_mm256_loadu_pd(x+i),_mm256_loadu_pd(y+i),v);
    double lane[4];_mm256_storeu_pd(lane,v);sum=(lane[0]+lane[1])+(lane[2]+lane[3]);
#endif
    for(;i<n;i++) sum+=x[i]*y[i];
    return sum;
}
static inline void k_adam(double *restrict p,const double *restrict grad,double *restrict m,double *restrict v,size_t n,double lr,double inv,double b1,double b2,double c1,double c2,double eps) {
    size_t i=0;
#ifdef NN_EXPLICIT_SIMD
    const __m256d iv=_mm256_set1_pd(inv),B1=_mm256_set1_pd(b1),B2=_mm256_set1_pd(b2),A1=_mm256_set1_pd(1-b1),A2=_mm256_set1_pd(1-b2),C1=_mm256_set1_pd(c1),C2=_mm256_set1_pd(c2),LR=_mm256_set1_pd(lr),EPS=_mm256_set1_pd(eps);
    for(;n-i>=4;i+=4) {
        __m256d g=_mm256_mul_pd(_mm256_loadu_pd(grad+i),iv);
        __m256d mt=_mm256_fmadd_pd(B1,_mm256_loadu_pd(m+i),_mm256_mul_pd(A1,g));
        __m256d vt=_mm256_fmadd_pd(B2,_mm256_loadu_pd(v+i),_mm256_mul_pd(_mm256_mul_pd(A2,g),g));
        __m256d num=_mm256_mul_pd(LR,_mm256_div_pd(mt,C1));
        __m256d den=_mm256_add_pd(_mm256_sqrt_pd(_mm256_div_pd(vt,C2)),EPS);
        _mm256_storeu_pd(m+i,mt);_mm256_storeu_pd(v+i,vt);
        _mm256_storeu_pd(p+i,_mm256_sub_pd(_mm256_loadu_pd(p+i),_mm256_div_pd(num,den)));
    }
#endif
    for(;i<n;i++) {
        double g=grad[i]*inv;
        m[i]=b1*m[i]+(1-b1)*g;
        v[i]=b2*v[i]+(1-b2)*g*g;
        p[i]-=lr*(m[i]/c1)/(sqrt(v[i]/c2)+eps);
    }
}
#endif
