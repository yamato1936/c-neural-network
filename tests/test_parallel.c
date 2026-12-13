#include "parallel.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static void check(size_t threads) {
    NN a={0},b={0};NNParallel p={0};Adam aa={0},ab={0};size_t sizes[]={3,7,4,2};
    const double x[]={0.2,-0.4,0.7,0.8,0.1,-0.3,-0.2,0.5,0.9,0.7,-0.3,0.4,0.1,0.2,0.3};
    const size_t y[]={0,1,0,1,0};double maxerr=0;
    assert(nn_init(&a,sizes,4,19)&&nn_init(&b,sizes,4,19));assert(nn_parallel_init(&p,&b,threads));
    assert(adam_init(&aa,&a,0.9,0.999,1e-8)&&adam_init(&ab,&b,0.9,0.999,1e-8));
    for(size_t step=0;step<6;step++) {
        size_t n=step%2?2:5;double la=0,lb=0;size_t ca=0,cb=0;nn_zero_grad(&a);
        for(size_t i=0;i<n;i++){la+=nn_backward(&a,x+3*i,y[i]);ca+=nn_argmax(a.layers[a.count-1].a.data,2)==y[i];}
        assert(nn_parallel_batch(&p,&b,x,y,n,&lb,&cb));assert(fabs(la-lb)<1e-12&&ca==cb);
        for(size_t l=0;l<a.count;l++) {
            Layer *u=&a.layers[l],*v=&b.layers[l];
            for(size_t i=0;i<u->w.rows*u->w.cols;i++)maxerr=fmax(maxerr,fabs(u->gw.data[i]-v->gw.data[i]));
            for(size_t i=0;i<u->b.cols;i++)maxerr=fmax(maxerr,fabs(u->gb.data[i]-v->gb.data[i]));
        }
        assert(maxerr<1e-12);
        if(step<3){nn_step(&a,0.1,n);nn_step(&b,0.1,n);}else{assert(adam_step(&aa,&a,0.001,n)&&adam_step(&ab,&b,0.001,n));}
        for(size_t l=0;l<a.count;l++) {
            Layer *u=&a.layers[l],*v=&b.layers[l];
            for(size_t i=0;i<u->w.rows*u->w.cols;i++)assert(fabs(u->w.data[i]-v->w.data[i])<1e-12);
            for(size_t i=0;i<u->b.cols;i++)assert(fabs(u->b.data[i]-v->b.data[i])<1e-12);
        }
    }
    size_t bad[]={2};double loss;size_t correct;assert(!nn_parallel_batch(&p,&b,x,bad,1,&loss,&correct));
    printf("Parallel gradient test PASS: threads=%zu max_abs_error=%.12e\n",threads,maxerr);
    nn_parallel_free(&p);adam_free(&aa);adam_free(&ab);nn_free(&a);nn_free(&b);
}
int main(void){check(1);
#ifdef _OPENMP
check(2);check(4);
#endif
return 0;}
