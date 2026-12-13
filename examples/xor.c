#include "nn.h"
#include <stdio.h>
#include <math.h>
#include <time.h>
static double now(void){struct timespec t;timespec_get(&t,TIME_UTC);return (double)t.tv_sec+1e-9*t.tv_nsec;}
int main(void) {
    const double x[4][2]={{0,0},{0,1},{1,0},{1,1}};const size_t y[]={0,1,1,0},sizes[]={2,8,2};NN net;
    if(!nn_init(&net,sizes,3,42))return 1;
    double start=now(),loss=0;
    for(size_t ep=0;ep<3000;ep++){nn_zero_grad(&net);for(size_t i=0;i<4;i++)nn_backward(&net,x[i],y[i]);nn_step(&net,0.1,4);}
    double elapsed=now()-start;size_t correct=0;start=now();
    for(size_t i=0;i<4;i++){loss+=nn_loss(&net,x[i],y[i]);correct+=nn_argmax(net.layers[net.count-1].a.data,2)==y[i];}
    double infer=now()-start;
    printf("XOR accuracy=%zu/4 loss=%.12f training_seconds=%.9f inference_seconds=%.9f parameters=%zu\n",correct,loss/4,elapsed,infer,nn_parameters(&net));
    for(size_t i=0;i<4;i++){const double *p=nn_forward(&net,x[i]);printf("%.0f XOR %.0f = %zu (p1=%.6f)\n",x[i][0],x[i][1],nn_argmax(p,2),p[1]);}
    nn_free(&net);return correct==4&&loss/4<0.02?0:1;
}
