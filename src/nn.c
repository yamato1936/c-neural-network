#include "nn.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
int nn_init(NN *net,const size_t *s,size_t n,uint64_t seed) {
    *net=(NN){0};
    if(!s||n<2||!s[0]||n-1>SIZE_MAX/sizeof(Layer)) return 0;
    net->layers=calloc(n-1,sizeof(Layer)); if(!net->layers) return 0;
    net->input=s[0]; net->count=n-1; RNG r={seed};
    for(size_t l=0;l<net->count;l++) {
        Layer *p=&net->layers[l]; size_t in=s[l],out=s[l+1];
        if(!mat_init(&p->w,in,out)||!mat_init(&p->b,1,out)||!mat_init(&p->gw,in,out)||!mat_init(&p->gb,1,out)||!mat_init(&p->a,1,out)||!mat_init(&p->d,1,out)) { nn_free(net); return 0; }
        mat_init_weights(&p->w,&r,l+1<net->count);
    }
    return 1;
}
void nn_free(NN *net) {
    for(size_t l=0;l<net->count;l++) { Layer *p=&net->layers[l]; mat_free(&p->w);mat_free(&p->b);mat_free(&p->gw);mat_free(&p->gb);mat_free(&p->a);mat_free(&p->d); }
    free(net->layers); *net=(NN){0};
}
/* Row-vector affine kernel: contiguous weight rows; no per-sample allocation. */
static void affine(double *restrict a,const double *restrict x,const double *restrict w,const double *restrict b,size_t in,size_t out) {
    memcpy(a,b,out*sizeof(double));
    for(size_t i=0;i<in;i++) { double v=x[i]; if(v==0.0) continue; const double *row=w+i*out; for(size_t j=0;j<out;j++) a[j]+=v*row[j]; }
}
const double *nn_forward(NN *net,const double *x) {
    for(size_t l=0;l<net->count;l++) {
        Layer *p=&net->layers[l]; size_t out=p->w.cols; double *a=p->a.data;
        affine(a,x,p->w.data,p->b.data,p->w.rows,out);
        if(l+1<net->count) { for(size_t j=0;j<out;j++) if(a[j]<0) a[j]=0; }
        else {
            double m=a[0],sum=0; for(size_t j=1;j<out;j++) if(a[j]>m) m=a[j];
            memcpy(p->d.data,a,out*sizeof(double));
            for(size_t j=0;j<out;j++) { a[j]=exp(a[j]-m);sum+=a[j]; }
            for(size_t j=0;j<out;j++) a[j]/=sum;
            net->maxlogit=m;net->logsum=log(sum);
        }
        x=a;
    }
    return x;
}
static double current_loss(const NN *net,size_t y) { const Layer *p=&net->layers[net->count-1]; return y<p->w.cols ? (net->maxlogit-p->d.data[y])+net->logsum : NAN; }
double nn_loss(NN *net,const double *x,size_t y) { nn_forward(net,x);return current_loss(net,y); }
void nn_zero_grad(NN *net) { for(size_t l=0;l<net->count;l++) {mat_zero(&net->layers[l].gw);mat_zero(&net->layers[l].gb);} }
double nn_backward(NN *net,const double *x,size_t y) {
    Layer *last=&net->layers[net->count-1]; if(y>=last->w.cols) return NAN;
    nn_forward(net,x);double loss=current_loss(net,y);
    memcpy(last->d.data,last->a.data,last->w.cols*sizeof(double));last->d.data[y]-=1;
    for(size_t l=net->count;l-->0;) {
        Layer *p=&net->layers[l];size_t in=p->w.rows,out=p->w.cols;
        const double *prev=l?net->layers[l-1].a.data:x;const double *d=p->d.data;
        for(size_t j=0;j<out;j++) p->gb.data[j]+=d[j];
        for(size_t i=0;i<in;i++) { double v=prev[i]; if(v==0.0) continue; double *g=p->gw.data+i*out;for(size_t j=0;j<out;j++) g[j]+=v*d[j]; }
        if(l) { double *pd=net->layers[l-1].d.data;
            for(size_t i=0;i<in;i++) { double sum=0; if(prev[i]>0) { const double *w=p->w.data+i*out;for(size_t j=0;j<out;j++) sum+=w[j]*d[j]; } pd[i]=sum; }
        }
    }
    return loss;
}
void nn_step(NN *net,double lr,size_t batch) { if(!batch)return;double k=lr/(double)batch;
    for(size_t l=0;l<net->count;l++) { Layer *p=&net->layers[l];for(size_t i=0;i<p->w.rows*p->w.cols;i++) p->w.data[i]-=k*p->gw.data[i];for(size_t j=0;j<p->w.cols;j++) p->b.data[j]-=k*p->gb.data[j]; }
}
size_t nn_argmax(const double *p,size_t n) { size_t j=0;for(size_t i=1;i<n;i++) if(p[i]>p[j]) j=i;return j; }
size_t nn_predict(NN *net,const double *x) { return nn_argmax(nn_forward(net,x),net->layers[net->count-1].w.cols); }
size_t nn_parameters(const NN *net) { size_t n=0;for(size_t l=0;l<net->count;l++) n+=net->layers[l].w.rows*net->layers[l].w.cols+net->layers[l].w.cols;return n; }
