#include "parallel.h"
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
void nn_parallel_free(NNParallel *p) {
    if(!p)return;
    if(p->workers)for(size_t t=0;t<p->threads;t++) {
        NN *w=&p->workers[t];
        if(w->layers)for(size_t l=0;l<w->count;l++) {
            Layer *q=&w->layers[l];
            mat_free(&q->gw);mat_free(&q->gb);mat_free(&q->a);mat_free(&q->d);
        }
        free(w->layers); /* Never free borrowed weights/biases. */
    }
    free(p->workers);*p=(NNParallel){0};
}
int nn_parallel_init(NNParallel *p,const NN *net,size_t threads) {
    if(!p)return 0;
    *p=(NNParallel){0};
    if(!net||!net->layers||!net->count||!threads||threads>INT_MAX||threads>SIZE_MAX/sizeof(NN))return 0;
#ifndef _OPENMP
    if(threads!=1)return 0;
#endif
    p->workers=calloc(threads,sizeof(NN));if(!p->workers)return 0;
    p->threads=threads;p->owner=net->layers;p->count=net->count;p->input=net->input;
    for(size_t t=0;t<threads;t++) {
        NN *w=&p->workers[t];w->count=net->count;w->input=net->input;
        w->layers=calloc(w->count,sizeof(Layer));if(!w->layers)goto fail;
        for(size_t l=0;l<w->count;l++) {
            Layer *q=&w->layers[l];const Layer *r=&net->layers[l];q->w=r->w;q->b=r->b;
            if(!mat_init(&q->gw,r->w.rows,r->w.cols)||!mat_init(&q->gb,1,r->w.cols)||!mat_init(&q->a,1,r->w.cols)||!mat_init(&q->d,1,r->w.cols))goto fail;
        }
    }
    return 1;
 fail:nn_parallel_free(p);return 0;
}
/* Divide a contiguous gradient into disjoint chunks; accumulate each worker
 * in a fixed order. Contiguous inner loops allow compiler vectorization. */
static void reduce_matrix(Matrix *out,const NNParallel *p,size_t l,int bias,size_t tid,size_t team) {
    size_t n=out->rows*out->cols,base=n/team,extra=n%team;
    size_t start=tid*base+(tid<extra?tid:extra),len=base+(tid<extra);
    if(!len)return;
    double *dst=out->data+start;
    const Layer *q=&p->workers[0].layers[l];
    const double *src=(bias?q->gb.data:q->gw.data)+start;
    memcpy(dst,src,len*sizeof(double));
    for(size_t t=1;t<team;t++) {
        q=&p->workers[t].layers[l];src=(bias?q->gb.data:q->gw.data)+start;
        for(size_t i=0;i<len;i++)dst[i]+=src[i];
    }
}
int nn_parallel_batch(NNParallel *p,NN *net,const double *x,const size_t *y,size_t n,double *loss,size_t *correct) {
    if(!p||!net||!p->workers||p->owner!=net->layers||p->count!=net->count||p->input!=net->input||!x||!y||!n||n>SIZE_MAX/p->input||!loss||!correct)return 0;
    size_t classes=net->layers[net->count-1].w.cols;
    for(size_t i=0;i<n;i++)if(y[i]>=classes)return 0;
    double sum=0;size_t hits=0;int bad=0;size_t actual=1;
#ifdef _OPENMP
#pragma omp parallel num_threads((int)p->threads) reduction(+:sum,hits) reduction(|:bad)
#endif
    {
        size_t tid=0,team=1;
#ifdef _OPENMP
        tid=(size_t)omp_get_thread_num();
        team=(size_t)omp_get_num_threads();
#pragma omp single nowait
        actual=team;
#endif
        NN *w=&p->workers[tid];nn_zero_grad(w);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for(size_t i=0;i<n;i++) {
            double v=nn_backward(w,x+i*p->input,y[i]);
            if(!isfinite(v))bad=1;
            sum+=v;hits+=nn_argmax(w->layers[w->count-1].a.data,classes)==y[i];
        }
        /* The omp-for barrier completes every private gradient before reduction.
         * Each thread writes only its own contiguous slice of each output. */
        for(size_t l=0;l<net->count;l++) {
            Layer *q=&net->layers[l];
            reduce_matrix(&q->gw,p,l,0,tid,team);
            reduce_matrix(&q->gb,p,l,1,tid,team);
        }
    }
    *loss=sum;*correct=hits;
    return !bad&&actual==p->threads&&isfinite(sum);
}
