#include "tensor_memory.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
struct TDSlot { double *data; size_t capacity; };
double td_clock(void){struct timespec t;if(timespec_get(&t,TIME_UTC)!=TIME_UTC)return NAN;return (double)t.tv_sec+1e-9*t.tv_nsec;}
static void add_count(size_t *x,size_t n){*x=n>SIZE_MAX-*x?SIZE_MAX:*x+n;}
static int acquire(TDMemory *m,Matrix *out,size_t r,size_t c){
    if(!r||!c||r>SIZE_MAX/c||r*c>SIZE_MAX/sizeof(double))return 0;
    size_t n=r*c,bytes=n*sizeof(double);
    if(!m->pool){if(!mat_init(out,r,c))return 0;add_count(&m->stats.allocations,1);}
    else {
        if(m->used==m->count){
            if(m->count==m->capacity){size_t lim=SIZE_MAX/sizeof(TDSlot),cap=m->capacity;if(cap==lim)return 0;cap=cap?(cap>lim/2?lim:cap*2):(lim<32?lim:32);TDSlot *p=realloc(m->slots,cap*sizeof(*p));if(!p)return 0;m->slots=p;m->capacity=cap;}
            m->slots[m->count++]=(TDSlot){0};
        }
        TDSlot *s=&m->slots[m->used];
        if(s->capacity<n){
            size_t extra=(n-s->capacity)*sizeof(double);if(extra>SIZE_MAX-m->stats.retained_bytes)return 0;
            double *p=realloc(s->data,bytes);if(!p)return 0;s->data=p;s->capacity=n;m->stats.retained_bytes+=extra;add_count(&m->stats.allocations,1);
        }else add_count(&m->stats.reuses,1);
        memset(s->data,0,bytes);*out=(Matrix){r,c,s->data};m->used++;
    }
    add_count(&m->stats.requests,1);add_count(&m->stats.requested_bytes,bytes);return 1;
}
int td_memory_alloc(TDMemory *m,Matrix *out,size_t r,size_t c){
    *out=(Matrix){0};double start=m->profile?td_clock():0;int ok=acquire(m,out,r,c);if(m->profile)m->stats.allocation_seconds+=td_clock()-start;return ok;
}
void td_memory_release(TDMemory *m,Matrix *out){if(m->pool)*out=(Matrix){0};else mat_free(out);}
void td_memory_reset(TDMemory *m){m->used=0;}
void td_memory_free(TDMemory *m){for(size_t i=0;i<m->count;i++)free(m->slots[i].data);free(m->slots);*m=(TDMemory){0};}
