#include "autograd.h"
#include <math.h>
#include <stdlib.h>

struct ADNode {
    double value, grad, da, db;
    ADValue a,b;
};
static int valid(const ADTape *t,ADValue a){return t&&a<t->count;}
static ADValue append(ADTape *t,double x,ADValue a,ADValue b,double da,double db){
    if(!t||!isfinite(x)||!isfinite(da)||!isfinite(db))return AD_INVALID;
    if(t->count==t->capacity){
        size_t limit=SIZE_MAX/sizeof(ADNode),cap=t->capacity;
        if(cap==limit)return AD_INVALID;
        cap=cap? (cap>limit/2?limit:cap*2): (limit<64?limit:64);
        ADNode *p=realloc(t->nodes,cap*sizeof(*p));if(!p)return AD_INVALID;
        t->nodes=p;t->capacity=cap;
    }
    ADValue id=t->count++;
    t->nodes[id]=(ADNode){x,0,da,db,a,b};return id;
}
void ad_reset(ADTape *t){if(t)t->count=0;}
void ad_free(ADTape *t){if(t){free(t->nodes);*t=(ADTape){0};}}
double ad_value(const ADTape *t,ADValue a){return valid(t,a)?t->nodes[a].value:NAN;}
double ad_grad(const ADTape *t,ADValue a){return valid(t,a)?t->nodes[a].grad:NAN;}
ADValue ad_leaf(ADTape *t,double x){return append(t,x,AD_INVALID,AD_INVALID,0,0);}
ADValue ad_add(ADTape *t,ADValue a,ADValue b){return append(t,ad_value(t,a)+ad_value(t,b),a,b,1,1);}
ADValue ad_sub(ADTape *t,ADValue a,ADValue b){return append(t,ad_value(t,a)-ad_value(t,b),a,b,1,-1);}
ADValue ad_mul(ADTape *t,ADValue a,ADValue b){double x=ad_value(t,a),y=ad_value(t,b);return append(t,x*y,a,b,y,x);}
ADValue ad_div(ADTape *t,ADValue a,ADValue b){double x=ad_value(t,a),y=ad_value(t,b);if(y==0)return AD_INVALID;double q=x/y;return append(t,q,a,b,1/y,-q/y);}
ADValue ad_neg(ADTape *t,ADValue a){return append(t,-ad_value(t,a),a,AD_INVALID,-1,0);}
ADValue ad_exp(ADTape *t,ADValue a){double y=exp(ad_value(t,a));return append(t,y,a,AD_INVALID,y,0);}
ADValue ad_log(ADTape *t,ADValue a){double x=ad_value(t,a);if(!(x>0))return AD_INVALID;return append(t,log(x),a,AD_INVALID,1/x,0);}
ADValue ad_pow(ADTape *t,ADValue a,double e){
    double x=ad_value(t,a);if(!isfinite(x)||!isfinite(e)||(x==0&&e<=0)||(x<0&&trunc(e)!=e))return AD_INVALID;
    double y=pow(x,e),d=e==0?0:e*pow(x,e-1);
    return append(t,y,a,AD_INVALID,d,0);
}
ADValue ad_relu(ADTape *t,ADValue a){double x=ad_value(t,a);if(!isfinite(x))return AD_INVALID;return append(t,x>0?x:0,a,AD_INVALID,x>0?1:0,0);}
ADValue ad_tanh(ADTape *t,ADValue a){double y=tanh(ad_value(t,a));return append(t,y,a,AD_INVALID,1-y*y,0);}
static int accumulate(ADTape *t,ADValue a,double g,double local){
    if(a==AD_INVALID)return 1;
    double v=t->nodes[a].grad+g*local;
    if(!isfinite(v))return 0;
    t->nodes[a].grad=v;return 1;
}
int ad_backward(ADTape *t,ADValue output){
    if(!valid(t,output))return 0;
    for(size_t i=0;i<t->count;i++)t->nodes[i].grad=0;
    t->nodes[output].grad=1;
    /* Every parent precedes its child: reverse insertion order is topological. */
    for(size_t i=output+1;i-->0;){
        ADNode *n=&t->nodes[i];double g=n->grad;if(g==0)continue;
        if(!accumulate(t,n->a,g,n->da)||!accumulate(t,n->b,g,n->db))return 0;
    }
    return 1;
}
