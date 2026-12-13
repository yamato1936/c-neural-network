#include "nn.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static const double x[3][3]={{0.2,-0.4,0.7},{0.8,0.1,-0.3},{-0.2,0.5,0.9}};
static const size_t y[]={0,1,0};
static double loss(NN *n){double v=0;for(size_t i=0;i<3;i++)v+=nn_loss(n,x[i],y[i]);return v/3;}
int main(void){size_t sizes[]={3,4,3,2};NN net;assert(nn_init(&net,sizes,4,19));
    nn_zero_grad(&net);for(size_t i=0;i<3;i++)nn_backward(&net,x[i],y[i]);double max_abs=0,max_scaled=0;size_t checked=0;const double h=1e-5;
    for(size_t l=0;l<net.count;l++){Layer *p=&net.layers[l];Matrix *param[]={&p->w,&p->b},*grad[]={&p->gw,&p->gb};for(size_t k=0;k<2;k++)for(size_t i=0;i<param[k]->rows*param[k]->cols;i++){
        double *v=&param[k]->data[i],old=*v;*v=old+h;double plus=loss(&net);*v=old-h;double minus=loss(&net);*v=old;
        double numeric=(plus-minus)/(2*h),analytic=grad[k]->data[i]/3,err=fabs(numeric-analytic),scaled=err/fmax(1e-8,fabs(numeric)+fabs(analytic));assert(isfinite(err));max_abs=fmax(max_abs,err);max_scaled=fmax(max_scaled,scaled);checked++;
    }}
    printf("Gradient check: parameters=%zu max_absolute_error=%.12e max_scaled_error=%.12e threshold=1e-7 (absolute)\n",checked,max_abs,max_scaled);assert(checked==nn_parameters(&net));assert(max_abs<1e-7);
    double before=loss(&net);nn_step(&net,0.01,3);assert(loss(&net)<before);nn_free(&net);
    size_t small[]={1,2};assert(nn_init(&net,small,2,1));net.layers[0].w.data[0]=1000;net.layers[0].w.data[1]=-1000;double z[]={1};double ce=nn_loss(&net,z,1);assert(isfinite(ce)&&fabs(ce-2000)<1e-10);const double *p=nn_forward(&net,z);assert(fabs(p[0]+p[1]-1)<1e-12);nn_free(&net);puts("Gradient/SGD/numerical stability tests PASS");return 0;}
