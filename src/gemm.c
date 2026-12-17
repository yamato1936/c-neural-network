#include "gemm.h"
#include "kernels.h"
#include "gemm_micro.h"
/* Small tiles: reuse a panel of B or dB across multiple examples.
 * These are initial tuning parameters, not machine-specific optima. */
enum { BM=8, BK=32, BN=64 };
static size_t span(size_t left,size_t cap){return left<cap?left:cap;}
void gemm_forward(double *c,const double *a,const double *b,size_t m,size_t k,size_t n,int blocked){
#ifdef NN_EXPLICIT_SIMD
    if(blocked==2){gemm_micro(c,a,b,m,k,n,k,1);return;}
#endif
    if(!blocked){
        for(size_t i=0;i<m;i++)for(size_t p=0;p<k;p++){
            double v=a[i*k+p];if(v!=0)k_axpy(c+i*n,b+p*n,v,n);
        }
        return;
    }
    for(size_t ii=0;ii<m;){size_t im=span(m-ii,BM);
        for(size_t pp=0;pp<k;){size_t pk=span(k-pp,BK);
            for(size_t jj=0;jj<n;){size_t jn=span(n-jj,BN);
                for(size_t p=pp;p<pp+pk;p++)for(size_t i=ii;i<ii+im;i++){
                    double v=a[i*k+p];if(v!=0)k_axpy(c+i*n+jj,b+p*n+jj,v,jn);
                }
                jj+=jn;
            }
            pp+=pk;
        }
        ii+=im;
    }
}
void gemm_backward(double *da,double *db,const double *a,const double *b,const double *g,size_t m,size_t k,size_t n,int blocked){
    if(!blocked){
        for(size_t i=0;i<m;i++)for(size_t p=0;p<k;p++){
            if(da)da[i*k+p]+=k_dot(g+i*n,b+p*n,n);
            if(db&&a[i*k+p]!=0)k_axpy(db+p*n,g+i*n,a[i*k+p],n);
        }
        return;
    }
    /* dA = G B^T, dB = A^T G. Keep one dB panel hot over the batch. */
    if(da)for(size_t i=0;i<m;i++)for(size_t p=0;p<k;p++)da[i*k+p]+=k_dot(g+i*n,b+p*n,n);
#ifdef NN_EXPLICIT_SIMD
    if(blocked==2){if(db)gemm_micro(db,a,g,k,m,n,1,k);return;}
#endif
    if(db)for(size_t pp=0;pp<k;){size_t pk=span(k-pp,BK);
        for(size_t jj=0;jj<n;){size_t jn=span(n-jj,BN);
            for(size_t i=0;i<m;i++)for(size_t p=pp;p<pp+pk;p++){
                double v=a[i*k+p];if(v!=0)k_axpy(db+p*n+jj,g+i*n+jj,v,jn);
            }
            jj+=jn;
        }
        pp+=pk;
    }
}
