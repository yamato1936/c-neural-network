#include "matrix.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static void near(double a,double b){assert(fabs(a-b)<1e-12);}
int main(void){Matrix a,b,c,t,e,bad;assert(mat_init(&a,2,3));assert(mat_init(&b,3,2));assert(mat_init(&c,2,2));assert(mat_init(&t,3,2));assert(mat_init(&e,2,3));assert(!mat_init(&bad,SIZE_MAX,2));assert(!mat_init(&bad,0,2));
    double av[]={1,2,3,4,5,6},bv[]={7,8,9,10,11,12},cv[]={58,64,139,154},tv[]={1,4,2,5,3,6};memcpy(a.data,av,sizeof av);memcpy(b.data,bv,sizeof bv);
    assert(mat_mul(&c,&a,&b));for(size_t i=0;i<4;i++)near(c.data[i],cv[i]);assert(!mat_mul(&a,&a,&b));assert(mat_transpose(&t,&a));for(size_t i=0;i<6;i++)near(t.data[i],tv[i]);
    assert(mat_add(&e,&a,&a));for(size_t i=0;i<6;i++)near(e.data[i],2*av[i]);assert(mat_hadamard(&e,&a,&a));for(size_t i=0;i<6;i++)near(e.data[i],av[i]*av[i]);mat_scale(&e,0.5);for(size_t i=0;i<6;i++)near(e.data[i],0.5*av[i]*av[i]);mat_zero(&e);for(size_t i=0;i<6;i++)near(e.data[i],0);
    RNG r={42},s={42};for(size_t i=0;i<1000;i++)assert(rng_next(&r)==rng_next(&s));mat_init_weights(&a,&r,1);for(size_t i=0;i<6;i++)assert(fabs(a.data[i])<=sqrt(3.0));mat_free(&a);mat_free(&b);mat_free(&c);mat_free(&t);mat_free(&e);mat_free(&e);puts("Matrix/RNG tests PASS");return 0;}
