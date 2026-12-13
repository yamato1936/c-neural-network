#include "tensor.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static void check(int pool){
    TDTape t={0};assert(td_configure(&t,pool,1));
    for(size_t i=0;i<100;i++){
        size_t n=i%2?2:4;double x[]={1,2,3,4};
        TDValue a=td_leaf(&t,1,n,x,1),b=td_mul(&t,a,a),z=td_sum(&t,b);
        assert(td_backward(&t,z));for(size_t j=0;j<n;j++)assert(td_grad(&t,a)->data[j]==2*x[j]);
        assert(td_backward(&t,z));assert(td_grad(&t,a)->data[0]==2);
        assert(td_div(&t,a,td_leaf(&t,1,n,(double[]){0,0,0,0},0))==TD_INVALID);
        td_reset(&t);assert(!td_value(&t,a));
    }
    TDMemoryStats s=t.memory.stats;assert(s.requests==s.allocations+s.reuses);
    if(pool){assert(s.allocations==9&&s.reuses==891&&s.retained_bytes>0);}else assert(s.allocations==900&&s.reuses==0&&s.retained_bytes==0);
    printf("Tensor memory PASS: pool=%d requests=%zu allocations=%zu reuses=%zu retained_bytes=%zu\n",pool,s.requests,s.allocations,s.reuses,s.retained_bytes);
    td_free(&t);td_free(&t);
}
int main(void){check(0);check(1);return 0;}
