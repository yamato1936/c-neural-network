#include "nn.h"
#include "mnist.h"
#include <stdio.h>
#include <time.h>
int main(int argc,char **argv) {
    if(argc!=4){fprintf(stderr,"Usage: %s MODEL TEST_IMAGES TEST_LABELS\n",argv[0]);return 1;}
    NN net={0};MNIST data={0};int rc=1;
    if(!nn_load(&net,argv[1])||net.input!=784||net.layers[net.count-1].w.cols!=10){fprintf(stderr,"Invalid MNIST model\n");goto done;}
    if(!mnist_load(&data,argv[2],argv[3])){fprintf(stderr,"Invalid IDX data\n");goto done;}
    struct timespec a,b;double x[784];size_t correct=0;
    if(timespec_get(&a,TIME_UTC)!=TIME_UTC)goto done;
    for(size_t i=0;i<data.count;i++){mnist_normalize(&data,i,x);correct+=nn_predict(&net,x)==data.labels[i];}
    if(timespec_get(&b,TIME_UTC)!=TIME_UTC)goto done;
    double elapsed=(double)(b.tv_sec-a.tv_sec)+1e-9*(double)(b.tv_nsec-a.tv_nsec);
    printf("samples=%zu correct=%zu test_accuracy=%.6f inference_seconds=%.6f inference_us_per_sample=%.3f parameters=%zu\n",data.count,correct,(double)correct/data.count,elapsed,1e6*elapsed/data.count,nn_parameters(&net));rc=0;
 done: mnist_free(&data);nn_free(&net);return rc;
}
