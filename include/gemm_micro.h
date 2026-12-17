#ifndef CNN_GEMM_MICRO_H
#define CNN_GEMM_MICRO_H
#include "kernels.h"
#ifdef NN_EXPLICIT_SIMD
/* C += A B. A can be a transposed view; B and C are row-major.
 * Full tiles keep 32 output doubles in eight YMM accumulators. */
static inline void gemm_tile48(double *c,const double *a,const double *b,
                              size_t rs,size_t ks,size_t n,size_t depth){
    __m256d c00=_mm256_loadu_pd(c),c01=_mm256_loadu_pd(c+4);
    __m256d c10=_mm256_loadu_pd(c+n),c11=_mm256_loadu_pd(c+n+4);
    __m256d c20=_mm256_loadu_pd(c+2*n),c21=_mm256_loadu_pd(c+2*n+4);
    __m256d c30=_mm256_loadu_pd(c+3*n),c31=_mm256_loadu_pd(c+3*n+4);
    for(size_t p=0;p<depth;p++){
        const double *ap=a+p*ks;
        double a0=ap[0],a1=ap[rs],a2=ap[2*rs],a3=ap[3*rs];
        if(a0==0&&a1==0&&a2==0&&a3==0)continue;
        __m256d b0=_mm256_loadu_pd(b+p*n),b1=_mm256_loadu_pd(b+p*n+4),v;
        if(a0!=0){v=_mm256_set1_pd(a0);c00=_mm256_fmadd_pd(v,b0,c00);c01=_mm256_fmadd_pd(v,b1,c01);}
        if(a1!=0){v=_mm256_set1_pd(a1);c10=_mm256_fmadd_pd(v,b0,c10);c11=_mm256_fmadd_pd(v,b1,c11);}
        if(a2!=0){v=_mm256_set1_pd(a2);c20=_mm256_fmadd_pd(v,b0,c20);c21=_mm256_fmadd_pd(v,b1,c21);}
        if(a3!=0){v=_mm256_set1_pd(a3);c30=_mm256_fmadd_pd(v,b0,c30);c31=_mm256_fmadd_pd(v,b1,c31);}
    }
    _mm256_storeu_pd(c,c00);_mm256_storeu_pd(c+4,c01);
    _mm256_storeu_pd(c+n,c10);_mm256_storeu_pd(c+n+4,c11);
    _mm256_storeu_pd(c+2*n,c20);_mm256_storeu_pd(c+2*n+4,c21);
    _mm256_storeu_pd(c+3*n,c30);_mm256_storeu_pd(c+3*n+4,c31);
}
static inline void gemm_micro(double *c,const double *a,const double *b,
                              size_t m,size_t k,size_t n,size_t rs,size_t ks){
    for(size_t pp=0;pp<k;){
        size_t depth=k-pp<128?k-pp:128,i=0;
        for(;m-i>=4;i+=4){
            size_t j=0;
            for(;n-j>=8;j+=8)gemm_tile48(c+i*n+j,a+i*rs+pp*ks,b+pp*n+j,rs,ks,n,depth);
            if(j<n)for(size_t r=0;r<4;r++)for(size_t p=pp;p<pp+depth;p++){
                double v=a[(i+r)*rs+p*ks];if(v!=0)k_axpy(c+(i+r)*n+j,b+p*n+j,v,n-j);
            }
        }
        for(;i<m;i++)for(size_t p=pp;p<pp+depth;p++){
            double v=a[i*rs+p*ks];if(v!=0)k_axpy(c+i*n,b+p*n,v,n);
        }
        pp+=depth;
    }
}
#endif
#endif
