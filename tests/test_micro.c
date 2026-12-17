#include "gemm.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static double maxerr;
/* Offset by one double and keep sentinel elements before/after the view. */
static double *buf(size_t n){double *p=calloc(n+2,sizeof(*p));assert(p);p[0]=123;p[n+1]=-456;return p+1;}
static void drop(double *p,size_t n){assert(p[-1]==123&&p[n]==-456);free(p-1);}
static double value(size_t i,int sparse){return sparse&&i%5!=0?0:((double)(i%23)-11)/17;}
static void near(double a,long double b){double e=(double)fabsl((long double)a-b);assert(isfinite(e)&&e<1e-10);if(e>maxerr)maxerr=e;}
static void check(size_t m,size_t k,size_t n,int sparse){
    double *a=buf(m*k),*b=buf(k*n),*g=buf(m*n),*c=buf(m*n),*da=buf(m*k),*db=buf(k*n);
    for(size_t i=0;i<m*k;i++)a[i]=value(i,sparse);
    for(size_t i=0;i<k*n;i++)b[i]=value(i+7,0);
    for(size_t i=0;i<m*n;i++)g[i]=value(i+13,0);
    for(int mode=0;mode<=2;mode++){
        for(size_t i=0;i<m*k;i++)da[i]=0.125;
        for(size_t i=0;i<k*n;i++)db[i]=-0.25;
        for(size_t i=0;i<m*n;i++)c[i]=0.5;
        gemm_forward(c,a,b,m,k,n,mode);gemm_backward(da,db,a,b,g,m,k,n,mode);
        for(size_t i=0;i<m;i++)for(size_t j=0;j<n;j++){long double s=0.5;for(size_t p=0;p<k;p++)s+=(long double)a[i*k+p]*b[p*n+j];near(c[i*n+j],s);}
        for(size_t i=0;i<m;i++)for(size_t p=0;p<k;p++){long double s=0.125;for(size_t j=0;j<n;j++)s+=(long double)g[i*n+j]*b[p*n+j];near(da[i*k+p],s);}
        for(size_t p=0;p<k;p++)for(size_t j=0;j<n;j++){long double s=-0.25;for(size_t i=0;i<m;i++)s+=(long double)a[i*k+p]*g[i*n+j];near(db[p*n+j],s);}
        gemm_backward(NULL,db,a,b,g,m,k,n,mode);gemm_backward(da,NULL,a,b,g,m,k,n,mode);
        for(size_t i=0;i<m;i++)for(size_t p=0;p<k;p++){long double s=0.125;for(size_t j=0;j<n;j++)s+=2*(long double)g[i*n+j]*b[p*n+j];near(da[i*k+p],s);}
        for(size_t p=0;p<k;p++)for(size_t j=0;j<n;j++){long double s=-0.25;for(size_t i=0;i<m;i++)s+=2*(long double)a[i*k+p]*g[i*n+j];near(db[p*n+j],s);}
    }
    drop(a,m*k);drop(b,k*n);drop(g,m*n);drop(c,m*n);drop(da,m*k);drop(db,k*n);
}
int main(void){
    for(int sparse=0;sparse<=1;sparse++){
        check(1,1,1,sparse);check(3,5,7,sparse);check(9,129,17,sparse);
        check(64,784,128,sparse);check(64,128,10,sparse);check(32,784,128,sparse);
    }
    double a[64],g[64],x[64]={0},y[64]={0};for(size_t i=0;i<64;i++){a[i]=value(i,1);g[i]=value(i+3,0);}
    gemm_backward(x,x,a,a,g,8,8,8,0);gemm_backward(y,y,a,a,g,8,8,8,2);for(size_t i=0;i<64;i++)near(y[i],x[i]);
    printf("Microkernel tests PASS: dense/sparse, unaligned tails, accumulated/shared gradients; max_abs_error=%.12e\n",maxerr);return 0;
}
