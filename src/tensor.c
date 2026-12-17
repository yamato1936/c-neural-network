#include "tensor.h"
#include "kernels.h"
#include "gemm.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef enum { LEAF,ADD,SUB,MUL,DIV,MM,BIAS,RELU,TANH,SUM,MEAN,CE } Op;
struct TDNode { Matrix v,g,aux; TDValue a,b; Op op; int req; };
static int valid(const TDTape *t,TDValue a){return t&&a<t->count;}
static size_t num(const Matrix *m){return m->rows*m->cols;}
static int finite_matrix(const Matrix *m){for(size_t i=0;i<num(m);i++)if(!isfinite(m->data[i]))return 0;return 1;}
static void release(TDTape *t,TDNode *p){td_memory_release(&t->memory,&p->v);td_memory_release(&t->memory,&p->g);td_memory_release(&t->memory,&p->aux);}
int td_configure(TDTape *t,int pool,int profile){if(!t||t->nodes||t->memory.slots||t->count)return 0;t->memory.pool=!!pool;t->memory.profile=!!profile;return 1;}
int td_set_gemm(TDTape *t,int blocked){if(!t||t->nodes||t->count||blocked<0||blocked>2)return 0;t->blocked=blocked;return 1;}
void td_reset(TDTape *t){if(t){double start=t->memory.profile?td_clock():0;if(!t->memory.pool)for(size_t i=0;i<t->count;i++)release(t,&t->nodes[i]);t->count=0;td_memory_reset(&t->memory);if(t->memory.profile)t->memory.stats.reset_seconds+=td_clock()-start;}}
void td_free(TDTape *t){if(t){td_reset(t);td_memory_free(&t->memory);free(t->nodes);*t=(TDTape){0};}}
const Matrix *td_value(const TDTape *t,TDValue a){return valid(t,a)?&t->nodes[a].v:NULL;}
const Matrix *td_grad(const TDTape *t,TDValue a){return valid(t,a)&&t->nodes[a].req?&t->nodes[a].g:NULL;}
static TDValue alloc_node(TDTape *t,size_t r,size_t c,Op op,TDValue a,TDValue b,int req){
    if(!t)return TD_INVALID;
    if(t->count==t->capacity){size_t lim=SIZE_MAX/sizeof(TDNode),cap=t->capacity;if(cap==lim)return TD_INVALID;cap=cap?(cap>lim/2?lim:cap*2):16;TDNode *p=realloc(t->nodes,cap*sizeof(*p));if(!p)return TD_INVALID;t->nodes=p;t->capacity=cap;}
    TDNode p={0};p.op=op;p.a=a;p.b=b;p.req=!!req;
    if(!td_memory_alloc(&t->memory,&p.v,r,c)||(p.req&&!td_memory_alloc(&t->memory,&p.g,r,c))){release(t,&p);return TD_INVALID;}
    TDValue id=t->count++;t->nodes[id]=p;return id;
}
static TDValue finish(TDTape *t,TDValue id){if(!finite_matrix(&t->nodes[id].v)){release(t,&t->nodes[id]);t->count--;return TD_INVALID;}return id;}
TDValue td_leaf(TDTape *t,size_t r,size_t c,const double *data,int req){if(!data)return TD_INVALID;TDValue id=alloc_node(t,r,c,LEAF,TD_INVALID,TD_INVALID,req);if(id==TD_INVALID)return id;Matrix *v=&t->nodes[id].v;double start=t->memory.profile?td_clock():0;memcpy(v->data,data,num(v)*sizeof(double));if(t->memory.profile)t->memory.stats.leaf_copy_seconds+=td_clock()-start;return finish(t,id);}
static TDValue binary(TDTape *t,TDValue a,TDValue b,Op op){
    if(!valid(t,a)||!valid(t,b))return TD_INVALID;
    size_t r=t->nodes[a].v.rows,c=t->nodes[a].v.cols,br=t->nodes[b].v.rows,bc=t->nodes[b].v.cols;
    if(op==MM){if(c!=br)return TD_INVALID;c=bc;}else if(op==BIAS){if(br!=1||bc!=c)return TD_INVALID;}else if(r!=br||c!=bc)return TD_INVALID;
    TDValue id=alloc_node(t,r,c,op,a,b,t->nodes[a].req||t->nodes[b].req);if(id==TD_INVALID)return id;
    Matrix *x=&t->nodes[a].v,*y=&t->nodes[b].v,*z=&t->nodes[id].v;
    if(op==MM){double start=t->memory.profile?td_clock():0;gemm_forward(z->data,x->data,y->data,r,x->cols,c,t->blocked);if(t->memory.profile){t->gemm_forward_seconds+=td_clock()-start;t->gemm_forward_calls++;}}
    else for(size_t i=0;i<num(z);i++){double u=x->data[i],v=y->data[op==BIAS?i%c:i];switch(op){case ADD:case BIAS:z->data[i]=u+v;break;case SUB:z->data[i]=u-v;break;case MUL:z->data[i]=u*v;break;case DIV:z->data[i]=u/v;break;default:break;}}
    return finish(t,id);
}
TDValue td_add(TDTape *t,TDValue a,TDValue b){return binary(t,a,b,ADD);}
TDValue td_sub(TDTape *t,TDValue a,TDValue b){return binary(t,a,b,SUB);}
TDValue td_mul(TDTape *t,TDValue a,TDValue b){return binary(t,a,b,MUL);}
TDValue td_div(TDTape *t,TDValue a,TDValue b){return binary(t,a,b,DIV);}
TDValue td_matmul(TDTape *t,TDValue a,TDValue b){return binary(t,a,b,MM);}
TDValue td_bias(TDTape *t,TDValue a,TDValue b){return binary(t,a,b,BIAS);}
static TDValue unary(TDTape *t,TDValue a,Op op){
    if(!valid(t,a))return TD_INVALID;
    Matrix *x=&t->nodes[a].v;int reduce=op==SUM||op==MEAN;
    TDValue id=alloc_node(t,reduce?1:x->rows,reduce?1:x->cols,op,a,TD_INVALID,t->nodes[a].req);if(id==TD_INVALID)return id;
    x=&t->nodes[a].v;Matrix *z=&t->nodes[id].v;
    if(reduce){for(size_t i=0;i<num(x);i++)z->data[0]+=x->data[i];if(op==MEAN)z->data[0]/=num(x);}
    else for(size_t i=0;i<num(x);i++)z->data[i]=op==RELU?fmax(0,x->data[i]):tanh(x->data[i]);
    return finish(t,id);
}
TDValue td_relu(TDTape *t,TDValue a){return unary(t,a,RELU);}
TDValue td_tanh(TDTape *t,TDValue a){return unary(t,a,TANH);}
TDValue td_sum(TDTape *t,TDValue a){return unary(t,a,SUM);}
TDValue td_mean(TDTape *t,TDValue a){return unary(t,a,MEAN);}
TDValue td_cross_entropy(TDTape *t,TDValue a,const size_t *labels,size_t n){
    if(!valid(t,a)||!labels||n!=t->nodes[a].v.rows)return TD_INVALID;
    size_t c=t->nodes[a].v.cols;for(size_t i=0;i<n;i++)if(labels[i]>=c)return TD_INVALID;
    TDValue id=alloc_node(t,1,1,CE,a,TD_INVALID,t->nodes[a].req);if(id==TD_INVALID)return id;
    TDNode *p=&t->nodes[id];Matrix *x=&t->nodes[a].v;
    if(p->req&&!td_memory_alloc(&t->memory,&p->aux,n,c)){release(t,p);t->count--;return TD_INVALID;}
    for(size_t i=0;i<n;i++){const double *row=x->data+i*c;double m=row[0],s=0;for(size_t j=1;j<c;j++)if(row[j]>m)m=row[j];for(size_t j=0;j<c;j++)s+=exp(row[j]-m);p->v.data[0]+=((m-row[labels[i]])+log(s))/n;
        if(p->req)for(size_t j=0;j<c;j++)p->aux.data[i*c+j]=(exp(row[j]-m)/s-(j==labels[i]))/n;}
    return finish(t,id);
}
int td_backward(TDTape *t,TDValue loss){
    if(!valid(t,loss)||!t->nodes[loss].req||num(&t->nodes[loss].v)!=1)return 0;
    for(size_t i=0;i<t->count;i++)if(t->nodes[i].req)mat_zero(&t->nodes[i].g);
    t->nodes[loss].g.data[0]=1;
    for(size_t i=loss+1;i-->0;){TDNode *p=&t->nodes[i];if(!p->req||p->op==LEAF)continue;
        TDNode *a=&t->nodes[p->a],*b=p->b==TD_INVALID?NULL:&t->nodes[p->b];double *g=p->g.data,*ga=a->g.data,*gb=b?b->g.data:NULL;const double *x=a->v.data,*y=b?b->v.data:NULL;size_t r=p->v.rows,c=p->v.cols;
        if(p->op==MM){double start=t->memory.profile?td_clock():0;gemm_backward(ga,gb,x,y,g,r,a->v.cols,c,t->blocked);if(t->memory.profile){t->gemm_backward_seconds+=td_clock()-start;t->gemm_backward_calls++;}}
        else if(p->op==CE){if(ga)k_axpy(ga,p->aux.data,g[0],num(&a->v));}
        else if(p->op==SUM||p->op==MEAN){if(ga){double v=g[0]/(p->op==MEAN?num(&a->v):1);for(size_t j=0;j<num(&a->v);j++)ga[j]+=v;}}
        else for(size_t j=0;j<num(&p->v);j++){double da=0,db=0;size_t k=p->op==BIAS?j%c:j;if(g[j]==0)continue;switch(p->op){case ADD:case BIAS:da=g[j];db=g[j];break;case SUB:da=g[j];db=-g[j];break;case MUL:da=g[j]*y[k];db=g[j]*x[j];break;case DIV:da=g[j]/y[k];db=-da*(x[j]/y[k]);break;case RELU:da=x[j]>0?g[j]:0;break;case TANH:da=g[j]*(1-p->v.data[j]*p->v.data[j]);break;default:break;}if(ga)ga[j]+=da;if(gb)gb[k]+=db;}
    }
    for(size_t i=0;i<t->count;i++)if(t->nodes[i].req&&!finite_matrix(&t->nodes[i].g))return 0;
    return 1;
}
