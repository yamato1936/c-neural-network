#include "nn.h"
#include "mnist.h"
#include <string.h>

/* Benchmark bridge only. The C training executable does not use Python. */
int bench_initial(size_t hidden, double *w1, double *b1, double *w2, double *b2) {
    NN net={0}; size_t s[]={784,hidden,10};
    if(!nn_init(&net,s,3,42)) return 0;
    memcpy(w1,net.layers[0].w.data,784*hidden*sizeof(double));
    memcpy(b1,net.layers[0].b.data,hidden*sizeof(double));
    memcpy(w2,net.layers[1].w.data,hidden*10*sizeof(double));
    memcpy(b2,net.layers[1].b.data,10*sizeof(double));
    nn_free(&net);return 1;
}
void bench_shuffle(size_t *indices,size_t n,uint64_t *state) {
    RNG rng={*state};shuffle(indices,n,&rng);*state=rng.state;
}
