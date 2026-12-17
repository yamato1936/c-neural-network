#include "tensor.h"
#include "nn.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static double maxerr;
static int blocked;
static void near(double a,double b,double tol){double e=fabs(a-b);assert(isfinite(e)&&e<tol);if(e>maxerr)maxerr=e;}
static double expression(const double *x,const double *w,const double *b,int check){
    TDTape t={0};assert(td_set_gemm(&t,blocked));size_t labels[]={0,2};TDValue a=td_leaf(&t,2,2,x,1),p=td_leaf(&t,2,3,w,1),q=td_leaf(&t,1,3,b,1);
    TDValue z=td_bias(&t,td_matmul(&t,a,p),q),h=td_tanh(&t,z),u=td_add(&t,h,h),loss=td_cross_entropy(&t,u,labels,2);
    assert(loss!=TD_INVALID);double value=td_value(&t,loss)->data[0];
    if(check){assert(td_backward(&t,loss));double xx[4],ww[6],bb[3];for(size_t j=0;j<4;j++)xx[j]=x[j];for(size_t j=0;j<6;j++)ww[j]=w[j];for(size_t j=0;j<3;j++)bb[j]=b[j];double *buf[]={xx,ww,bb};size_t len[]={4,6,3};TDValue ids[]={a,p,q};for(size_t k=0;k<3;k++)for(size_t j=0;j<len[k];j++){double old=buf[k][j],eps=1e-5;buf[k][j]=old+eps;double hi=expression(xx,ww,bb,0);buf[k][j]=old-eps;double lo=expression(xx,ww,bb,0);buf[k][j]=old;near(td_grad(&t,ids[k])->data[j],(hi-lo)/(2*eps),1e-7);}assert(td_backward(&t,loss));}
    td_free(&t);return value;
}
static void parity(void){
    NN net={0};size_t sizes[]={2,4,3},labels[]={0,2,1};double x[]={0.2,0.7,-0.4,0.8,0.5,-0.2};assert(nn_init(&net,sizes,3,42));TDTape t={0};assert(td_set_gemm(&t,blocked));TDValue a=td_leaf(&t,3,2,x,0),w[2],b[2];
    for(size_t l=0;l<2;l++){Layer *p=&net.layers[l];w[l]=td_leaf(&t,p->w.rows,p->w.cols,p->w.data,1);b[l]=td_leaf(&t,1,p->b.cols,p->b.data,1);a=td_bias(&t,td_matmul(&t,a,w[l]),b[l]);if(!l)a=td_relu(&t,a);}
    TDValue loss=td_cross_entropy(&t,a,labels,3);assert(td_backward(&t,loss));double ref=0;nn_zero_grad(&net);for(size_t i=0;i<3;i++)ref+=nn_backward(&net,x+2*i,labels[i]);near(td_value(&t,loss)->data[0],ref/3,1e-12);
    for(size_t l=0;l<2;l++){Layer *p=&net.layers[l];for(size_t i=0;i<p->w.rows*p->w.cols;i++)near(td_grad(&t,w[l])->data[i],p->gw.data[i]/3,1e-12);for(size_t i=0;i<p->b.cols;i++)near(td_grad(&t,b[l])->data[i],p->gb.data[i]/3,1e-12);}
    td_free(&t);nn_free(&net);
}
static void check(void){
    maxerr=0;printf("Tensor GEMM mode=%s\n",blocked==2?"micro":blocked?"blocked":"plain");
    double x[]={0.3,-0.4,0.7,0.2},w[]={0.2,0.1,-0.3,0.7,-0.5,0.4},b[]={0.1,-0.2,0.3};expression(x,w,b,1);printf("Tensor finite difference max_abs_error=%.12e\n",maxerr);maxerr=0;parity();printf("Tensor/manual gradient parity max_abs_error=%.12e\n",maxerr);
    TDTape t={0};assert(td_set_gemm(&t,blocked));double v[]={2,4},q[]={1,2};TDValue a=td_leaf(&t,1,2,v,1),c=td_leaf(&t,1,2,q,0);TDValue z=td_sum(&t,td_sub(&t,td_div(&t,td_mul(&t,a,a),c),a));assert(td_backward(&t,z));near(td_grad(&t,a)->data[0],3,1e-12);near(td_grad(&t,a)->data[1],3,1e-12);assert(!td_grad(&t,c));z=td_mean(&t,a);assert(td_backward(&t,z));near(td_grad(&t,a)->data[0],0.5,1e-12);assert(td_matmul(&t,a,c)==TD_INVALID&&!td_backward(&t,a));td_reset(&t);assert(!td_value(&t,a));double logits[]={1000,-1000};size_t y[]={1};a=td_leaf(&t,1,2,logits,1);z=td_cross_entropy(&t,a,y,1);assert(td_backward(&t,z));near(td_value(&t,z)->data[0],2000,1e-12);near(td_grad(&t,a)->data[0],1,1e-12);y[0]=2;assert(td_cross_entropy(&t,a,y,1)==TD_INVALID);double zero[]={0,0};c=td_leaf(&t,1,2,zero,0);assert(td_div(&t,a,c)==TD_INVALID);td_free(&t);puts("Tensor autograd tests PASS");
}

int main(void){for(blocked=0;blocked<=2;blocked++)check();return 0;}
