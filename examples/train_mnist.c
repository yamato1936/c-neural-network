#include "nn.h"
#include "mnist.h"
#include "parallel.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <errno.h>
#include <string.h>
static double now(void) { struct timespec t; if(timespec_get(&t,TIME_UTC)!=TIME_UTC)return NAN;return (double)t.tv_sec+1e-9*(double)t.tv_nsec; }
static int number(const char *s,size_t *v) { char *e;errno=0;if(*s<'0'||*s>'9')return 0;unsigned long long x=strtoull(s,&e,10);if(errno||*e||!x||x>SIZE_MAX)return 0;*v=(size_t)x;return 1; }
static double evaluate(NN *net,const MNIST *d,double *seconds) { double x[784],start=now();size_t correct=0;for(size_t i=0;i<d->count;i++){mnist_normalize(d,i,x);correct+=nn_predict(net,x)==d->labels[i];}*seconds=now()-start;return (double)correct/(double)d->count; }
int main(int argc,char **argv) {
    if(argc<5||argc>12){fprintf(stderr,"Usage: %s TRAIN_IMAGES TRAIN_LABELS TEST_IMAGES TEST_LABELS [epochs=10] [batch=64] [lr=0.1] [hidden=128] [model_path|-] [sgd|adam] [threads=1]\n",argv[0]);return 1;}
    size_t epochs=10,batch=64,hidden=128,threads=1;double lr=0.1;char *end;
    if((argc>5&&!number(argv[5],&epochs))||(argc>6&&!number(argv[6],&batch))||(argc>8&&!number(argv[8],&hidden))||(argc>11&&!number(argv[11],&threads)))return 1;
    if(argc>7){lr=strtod(argv[7],&end);if(end==argv[7]||*end||!isfinite(lr)||lr<=0)return 1;}
    const char *optimizer=argc>10?argv[10]:"sgd";int use_adam=!strcmp(optimizer,"adam");
    if(!use_adam&&strcmp(optimizer,"sgd")){fprintf(stderr,"Unknown optimizer\n");return 1;}
    MNIST train={0},test={0};NN net={0};Adam adam={0};NNParallel parallel={0};double *batch_x=NULL;size_t *batch_y=NULL;size_t *indices=NULL;int rc=1;
    if(!mnist_load(&train,argv[1],argv[2])||!mnist_load(&test,argv[3],argv[4])){fprintf(stderr,"Cannot load valid 28x28 IDX data.\n");goto done;}
    size_t sizes[]={784,hidden,10};if(!nn_init(&net,sizes,3,42)||train.count>SIZE_MAX/sizeof(size_t)||(indices=malloc(train.count*sizeof(size_t)))==NULL)goto done;
    if(use_adam&&!adam_init(&adam,&net,0.9,0.999,1e-8))goto done;
    if(threads>1){
        size_t cap=batch<train.count?batch:train.count;
        if(cap>SIZE_MAX/784/sizeof(double)||!nn_parallel_init(&parallel,&net,threads)||(batch_x=malloc(cap*784*sizeof(double)))==NULL||(batch_y=malloc(cap*sizeof(size_t)))==NULL){fprintf(stderr,"Cannot initialize parallel workspace (build with OPENMP=1)\n");goto done;}
    }
    for(size_t i=0;i<train.count;i++)indices[i]=i;
    RNG rng={123};double x[784],train_seconds=0,loss=0,acc=0,eval_seconds=0;
    printf("train_samples=%zu test_samples=%zu parameters=%zu epochs=%zu batch=%zu lr=%.8g hidden=%zu optimizer=%s threads=%zu\n",train.count,test.count,nn_parameters(&net),epochs,batch,lr,hidden,optimizer,threads);
    puts("epoch,train_loss,train_accuracy,test_accuracy,train_seconds,inference_seconds");fflush(stdout);
    for(size_t ep=0;ep<epochs;ep++) {
        double start=now();shuffle(indices,train.count,&rng);loss=0;size_t correct=0;
        for(size_t i=0;i<train.count;) {
            size_t n=batch<train.count-i?batch:train.count-i;
            if(threads>1){
                for(size_t j=0;j<n;j++){size_t k=indices[i+j];mnist_normalize(&train,k,batch_x+j*784);batch_y[j]=train.labels[k];}
                double v;size_t c;
                if(!nn_parallel_batch(&parallel,&net,batch_x,batch_y,n,&v,&c)){fprintf(stderr,"Parallel batch failed (nonfinite loss or unavailable thread count)\n");goto done;}
                loss+=v;correct+=c;
            }else{nn_zero_grad(&net);
            for(size_t j=0;j<n;j++){size_t k=indices[i+j];mnist_normalize(&train,k,x);double v=nn_backward(&net,x,train.labels[k]);if(!isfinite(v)){fprintf(stderr,"Nonfinite loss\n");goto done;}loss+=v;correct+=nn_argmax(net.layers[net.count-1].a.data,10)==train.labels[k];}}
            if(use_adam){if(!adam_step(&adam,&net,lr,n))goto done;}else nn_step(&net,lr,n);
            i+=n;
        }
        double elapsed=now()-start;train_seconds+=elapsed;loss/=train.count;acc=evaluate(&net,&test,&eval_seconds);
        printf("%zu,%.9f,%.6f,%.6f,%.6f,%.6f\n",ep+1,loss,(double)correct/train.count,acc,elapsed,eval_seconds);fflush(stdout);
    }
    printf("final_train_loss=%.9f test_accuracy=%.6f total_train_seconds=%.6f final_inference_seconds=%.6f inference_us_per_sample=%.3f parameters=%zu\n",loss,acc,train_seconds,eval_seconds,1e6*eval_seconds/test.count,nn_parameters(&net));
    if(argc>9&&strcmp(argv[9],"-")&&!nn_save(&net,argv[9])){fprintf(stderr,"Cannot save model\n");goto done;}
    if(argc>9&&strcmp(argv[9],"-"))printf("saved_model=%s\n",argv[9]);
    rc=0;
 done: free(batch_x);free(batch_y);nn_parallel_free(&parallel);adam_free(&adam);free(indices);nn_free(&net);mnist_free(&train);mnist_free(&test);return rc;
}
