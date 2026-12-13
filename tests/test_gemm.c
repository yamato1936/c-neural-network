#include "gemm.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static double maxerr;
static double *buf(size_t n){double *p=calloc(n,sizeof(*p));assert(p);return p;}
static double value(size_t i){return i%5==0?0:((double)(i%23)-11)/17;}
static void near(double a,double b){double e=fabs(a-b);assert(isfinite(e)&&e<1e-10);if(e>maxerr)maxerr=e;}
static void check(size_t m,size_t k,size_t n){
    double *a=buf(m*k),*b=buf(k*n),*g=buf(m*n),*c=buf(m*n),*d=buf(m*n),*da=buf(m*k),*ea=buf(m*k),*db=buf(k*n),*eb=buf(k*n);
    for(size_t i=0;i<m*k;i++){a[i]=value(i);da[i]=ea[i]=0.125;}
    for(size_t i=0;i<k*n;i++){b[i]=value(i+7);db[i]=eb[i]=-0.25;}
    for(size_t i=0;i<m*n;i++){g[i]=value(i+13);c[i]=d[i]=0.5;}
    gemm_forward(c,a,b,m,k,n,0);gemm_forward(d,a,b,m,k,n,1);
    gemm_backward(da,db,a,b,g,m,k,n,0);gemm_backward(ea,eb,a,b,g,m,k,n,1);
    for(size_t i=0;i<m;i++)for(size_t j=0;j<n;j++){long double s=0.5;for(size_t p=0;p<k;p++)s+=(long double)a[i*k+p]*b[p*n+j];near(c[i*n+j],s);near(d[i*n+j],s);}
    for(size_t i=0;i<m;i++)for(size_t p=0;p<k;p++){long double s=0.125;for(size_t j=0;j<n;j++)s+=(long double)g[i*n+j]*b[p*n+j];near(da[i*k+p],s);near(ea[i*k+p],s);}
    for(size_t p=0;p<k;p++)for(size_t j=0;j<n;j++){long double s=-0.25;for(size_t i=0;i<m;i++)s+=(long double)a[i*k+p]*g[i*n+j];near(db[p*n+j],s);near(eb[p*n+j],s);}
    gemm_backward(NULL,eb,a,b,g,m,k,n,1);gemm_backward(ea,NULL,a,b,g,m,k,n,1);
    for(size_t i=0;i<m*k;i++)near(ea[i],2*da[i]-0.125);
    for(size_t i=0;i<k*n;i++)near(eb[i],2*db[i]+0.25);
    free(a);free(b);free(g);free(c);free(d);free(da);free(ea);free(db);free(eb);
}
int main(void){
    check(1,1,1);check(3,5,7);check(9,33,65);check(64,784,128);check(64,128,10);check(32,784,128);
    double a[]={1,2,3,4},g[]={2,3,4,5},x[4]={0},y[4]={0};
    gemm_backward(x,x,a,a,g,2,2,2,0);gemm_backward(y,y,a,a,g,2,2,2,1);for(size_t i=0;i<4;i++)near(x[i],y[i]);
    printf("GEMM tests PASS: long-double reference, tails, accumulation, shared gradients; max_abs_error=%.12e\n",maxerr);return 0;
}
