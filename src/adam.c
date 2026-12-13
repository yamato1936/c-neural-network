#include "nn.h"
#include "kernels.h"
#include <math.h>
#include <stdlib.h>

/* The optimizer owns its moments, not the network. Reinitialize after loading
 * a model or changing its architecture. Gradients are batch sums. */
int adam_init(Adam *a,const NN *net,double beta1,double beta2,double eps) {
    if(!a)return 0;
    *a=(Adam){0};
    if(!net||!net->layers||!net->count||!(beta1>=0&&beta1<1)||!(beta2>=0&&beta2<1)||!(eps>0)||!isfinite(eps))return 0;
    size_t n=nn_parameters(net);
    if(!n||n>SIZE_MAX/sizeof(double))return 0;
    a->m=calloc(n,sizeof(double));a->v=calloc(n,sizeof(double));
    if(!a->m||!a->v){adam_free(a);return 0;}
    a->layers=net->layers;a->parameters=n;a->beta1=beta1;a->beta2=beta2;a->epsilon=eps;a->power1=1;a->power2=1;
    return 1;
}
void adam_free(Adam *a){if(a){free(a->m);free(a->v);*a=(Adam){0};}}
int adam_step(Adam *a,NN *net,double lr,size_t batch){
    if(!a||!net||!a->m||!a->v||a->layers!=net->layers||a->parameters!=nn_parameters(net)||!batch||!(lr>0)||!isfinite(lr)||a->steps==UINT64_MAX)return 0;
    a->steps++;a->power1*=a->beta1;a->power2*=a->beta2;
    double c1=1-a->power1,c2=1-a->power2,inv=1.0/(double)batch;
    size_t k=0;
    for(size_t l=0;l<net->count;l++){
        Layer *p=&net->layers[l];Matrix *param[]={&p->w,&p->b},*grad[]={&p->gw,&p->gb};
        for(size_t j=0;j<2;j++){
            size_t n=param[j]->rows*param[j]->cols;
            k_adam(param[j]->data,grad[j]->data,a->m+k,a->v+k,n,lr,inv,a->beta1,a->beta2,c1,c2,a->epsilon);
            k+=n;
        }
    }
    return 1;
}
