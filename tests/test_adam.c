#include "nn.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static void near(double a,double b){assert(fabs(a-b)<1e-12);}
int main(void){
    NN n={0};Adam a={0};size_t sizes[]={1,2};assert(nn_init(&n,sizes,2,42));
    assert(!adam_init(&a,&n,1,0.999,1e-8));assert(adam_init(&a,&n,0.9,0.999,1e-8));
    Layer *p=&n.layers[0];double *param[]={&p->w.data[0],&p->w.data[1],&p->b.data[0],&p->b.data[1]};
    double *grad[]={&p->gw.data[0],&p->gw.data[1],&p->gb.data[0],&p->gb.data[1]};
    double expected[4],m[4]={0},v[4]={0};const double g[3][4]={{2,-4,0,1},{-1,3,0,2},{0,0,0,-2}};
    for(size_t i=0;i<4;i++)expected[i]=*param[i];
    assert(!adam_step(&a,&n,0.01,0));assert(a.steps==0);
    for(size_t t=1;t<=3;t++){
        for(size_t i=0;i<4;i++){
            double x=g[t-1][i];*grad[i]=x*4;
            m[i]=0.9*m[i]+0.1*x;v[i]=0.999*v[i]+0.001*x*x;
            expected[i]-=0.01*(m[i]/(1-pow(0.9,(double)t)))/(sqrt(v[i]/(1-pow(0.999,(double)t)))+1e-8);
        }
        assert(adam_step(&a,&n,0.01,4));assert(a.steps==t);
        for(size_t i=0;i<4;i++){near(*param[i],expected[i]);near(a.m[i],m[i]);near(a.v[i],v[i]);}
    }
    adam_free(&a);nn_free(&n);
    const double x[4][2]={{0,0},{0,1},{1,0},{1,1}};const size_t y[]={0,1,1,0},s[]={2,8,2};
    assert(nn_init(&n,s,3,42));assert(adam_init(&a,&n,0.9,0.999,1e-8));
    for(size_t t=0;t<1000;t++){nn_zero_grad(&n);for(size_t i=0;i<4;i++)nn_backward(&n,x[i],y[i]);assert(adam_step(&a,&n,0.01,4));}
    double loss=0;for(size_t i=0;i<4;i++){loss+=nn_loss(&n,x[i],y[i]);assert(nn_predict(&n,x[i])==y[i]);}
    printf("Adam tests PASS: 3 reference updates; XOR accuracy=4/4 loss=%.12f\n",loss/4);assert(loss/4<0.02);
    adam_free(&a);nn_free(&n);return 0;
}
