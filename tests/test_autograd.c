#include "autograd.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static double f(double x,double y){return log(exp(x*y)+pow(x,2.5))+tanh(x/y)-fmax(0,-x+y)+fmax(0,x-y);}
static void near(double a,double b,double tol){assert(isfinite(a)&&fabs(a-b)<tol);}
int main(void){
    ADTape t={0};ADValue x=ad_leaf(&t,2),y=ad_leaf(&t,3);
    ADValue z=ad_add(&t,ad_mul(&t,x,y),x),unused=ad_mul(&t,y,y);
    assert(ad_backward(&t,z));near(ad_value(&t,z),8,1e-12);near(ad_grad(&t,x),4,1e-12);near(ad_grad(&t,y),2,1e-12);near(ad_grad(&t,unused),0,1e-12);
    assert(ad_backward(&t,unused));near(ad_grad(&t,x),0,1e-12);near(ad_grad(&t,y),6,1e-12);assert(ad_backward(&t,z));near(ad_grad(&t,y),2,1e-12);
    ad_reset(&t);assert(isnan(ad_value(&t,x)));x=ad_leaf(&t,1.3);y=ad_leaf(&t,0.8);
    ADValue a=ad_log(&t,ad_add(&t,ad_exp(&t,ad_mul(&t,x,y)),ad_pow(&t,x,2.5)));
    ADValue b=ad_tanh(&t,ad_div(&t,x,y));ADValue c=ad_relu(&t,ad_add(&t,ad_neg(&t,x),y));ADValue d=ad_relu(&t,ad_sub(&t,x,y));
    z=ad_add(&t,ad_sub(&t,ad_add(&t,a,b),c),d);assert(ad_backward(&t,z));near(ad_value(&t,z),f(1.3,0.8),1e-12);
    double h=1e-5,ex=fabs(ad_grad(&t,x)-(f(1.3+h,0.8)-f(1.3-h,0.8))/(2*h)),ey=fabs(ad_grad(&t,y)-(f(1.3,0.8+h)-f(1.3,0.8-h))/(2*h));
    assert(ex<1e-8&&ey<1e-8);
    ADValue zero=ad_leaf(&t,0),neg=ad_leaf(&t,-2);assert(ad_div(&t,x,zero)==AD_INVALID&&ad_log(&t,zero)==AD_INVALID&&ad_pow(&t,neg,0.5)==AD_INVALID&&ad_pow(&t,zero,0)==AD_INVALID);
    assert(ad_leaf(&t,INFINITY)==AD_INVALID&&ad_relu(&t,AD_INVALID)==AD_INVALID&&ad_pow(&t,AD_INVALID,0)==AD_INVALID&&ad_mul(&t,x,AD_INVALID)==AD_INVALID&&!ad_backward(&t,AD_INVALID));
    z=ad_relu(&t,zero);assert(ad_backward(&t,z));near(ad_grad(&t,zero),0,1e-12);
    z=ad_pow(&t,neg,3);assert(ad_backward(&t,z));near(ad_value(&t,z),-8,1e-12);near(ad_grad(&t,neg),12,1e-12);
    ad_reset(&t);x=ad_leaf(&t,1);ADValue one=ad_leaf(&t,1);z=x;
    for(size_t i=0;i<100000;i++){z=ad_add(&t,z,one);assert(z!=AD_INVALID);}
    assert(ad_backward(&t,z));near(ad_grad(&t,x),1,1e-12);near(ad_grad(&t,one),100000,1e-12);near(ad_value(&t,z),100001,1e-12);
    ad_free(&t);ad_free(&t);
    printf("Autograd tests PASS: finite-difference max_abs_error=%.12e; shared nodes, reset, domains, 100000-op chain\n",fmax(ex,ey));return 0;
}
