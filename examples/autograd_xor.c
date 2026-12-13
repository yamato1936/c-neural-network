#include "autograd.h"
#include <math.h>
#include <stdio.h>
#define H 4
#define P (4*H+1)
/* 2 -> H tanh -> 1 linear, MSE, full-batch SGD. */
static ADValue predict(ADTape *t,const ADValue *p,double x,double y){
    ADValue a=ad_leaf(t,x),b=ad_leaf(t,y),out=p[4*H];
    for(size_t j=0;j<H;j++){
        ADValue z=ad_add(t,ad_add(t,ad_mul(t,a,p[3*j]),ad_mul(t,b,p[3*j+1])),p[3*j+2]);
        out=ad_add(t,out,ad_mul(t,ad_tanh(t,z),p[3*H+j]));
    }
    return out;
}
int main(void){
    const double x[4][2]={{0,0},{0,1},{1,0},{1,1}},y[]={0,1,1,0};
    double params[P]={0.6,-0.7,0.1,-0.4,0.8,-0.2,0.5,0.5,-0.3,-0.8,-0.6,0.4,0.3,-0.4,0.5,0.2,0};
    ADTape t={0};ADValue p[P];double loss=0;int rc=1;
    for(size_t ep=0;ep<3000;ep++){
        ad_reset(&t);for(size_t j=0;j<P;j++)p[j]=ad_leaf(&t,params[j]);
        ADValue sum=ad_leaf(&t,0);
        for(size_t i=0;i<4;i++){
            ADValue err=ad_sub(&t,predict(&t,p,x[i][0],x[i][1]),ad_leaf(&t,y[i]));
            sum=ad_add(&t,sum,ad_mul(&t,err,err));
        }
        ADValue mean=ad_mul(&t,sum,ad_leaf(&t,0.25));
        if(!ad_backward(&t,mean))goto done;
        loss=ad_value(&t,mean);for(size_t j=0;j<P;j++)params[j]-=0.05*ad_grad(&t,p[j]);
    }
    ad_reset(&t);for(size_t j=0;j<P;j++)p[j]=ad_leaf(&t,params[j]);
    size_t correct=0;double final=0;
    for(size_t i=0;i<4;i++){
        double v=ad_value(&t,predict(&t,p,x[i][0],x[i][1]));if(!isfinite(v))goto done;
        correct+=(v>=0.5)==(y[i]>0.5);final+=(v-y[i])*(v-y[i]);
        printf("%.0f XOR %.0f = %d (output=%.9f)\n",x[i][0],x[i][1],v>=0.5,v);
    }
    printf("Autograd XOR accuracy=%zu/4 final_mse=%.12e last_training_mse=%.12e parameters=%d epochs=3000\n",correct,final/4,loss,P);
    rc=!(correct==4&&final/4<1e-3);
 done:ad_free(&t);return rc;
}
