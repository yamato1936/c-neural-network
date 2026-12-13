#include "tensor.h"
#include "nn.h"
#include "mnist.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <errno.h>
static double now(void){struct timespec t;if(timespec_get(&t,TIME_UTC)!=TIME_UTC)return NAN;return t.tv_sec+1e-9*t.tv_nsec;}
static size_t number(const char *s){char *e;errno=0;if(*s<'0'||*s>'9')return 0;unsigned long long n=strtoull(s,&e,10);return errno||*e||n>SIZE_MAX?0:(size_t)n;}
/* Only initialization and optimizer updates use NN; all derivatives come from the tape. */
static int batch(TDTape *t,NN *net,const double *x,const size_t *y,size_t n,int train,double *loss,size_t *hits){
    td_reset(t);TDValue a=td_leaf(t,n,net->input,x,0),w[2],b[2];
    for(size_t l=0;l<2;l++){Layer *p=&net->layers[l];w[l]=td_leaf(t,p->w.rows,p->w.cols,p->w.data,train);b[l]=td_leaf(t,1,p->b.cols,p->b.data,train);a=td_bias(t,td_matmul(t,a,w[l]),b[l]);if(!l)a=td_relu(t,a);}
    const Matrix *logits=td_value(t,a);if(!logits)return 0;
    for(size_t i=0;i<n;i++)*hits+=nn_argmax(logits->data+i*10,10)==y[i];
    if(!train)return 1;
    TDValue z=td_cross_entropy(t,a,y,n);if(!td_backward(t,z))return 0;*loss+=td_value(t,z)->data[0]*n;
    for(size_t l=0;l<2;l++){Layer *p=&net->layers[l];memcpy(p->gw.data,td_grad(t,w[l])->data,p->w.rows*p->w.cols*sizeof(double));memcpy(p->gb.data,td_grad(t,b[l])->data,p->b.cols*sizeof(double));}
    return 1;
}
int main(int argc,char **argv){
    if(argc<5||argc>7){fprintf(stderr,"Usage: %s TRAIN_IMAGES TRAIN_LABELS TEST_IMAGES TEST_LABELS [epochs=10] [sgd|adam]\n",argv[0]);return 1;}
    size_t epochs=argc>5?number(argv[5]):10;const char *opt=argc>6?argv[6]:"sgd";int use_adam=!strcmp(opt,"adam");if(!epochs||(!use_adam&&strcmp(opt,"sgd")))return 1;
    MNIST tr={0},te={0};NN net={0};Adam adam={0};TDTape tape={0};size_t *ids=NULL;double *x=NULL;size_t y[64],sizes[]={784,128,10};int rc=1;double lr=use_adam?0.001:0.1,total=0,loss=0,acc=0,infer=0;
    if(!mnist_load(&tr,argv[1],argv[2])||!mnist_load(&te,argv[3],argv[4])||!nn_init(&net,sizes,3,42)||tr.count>SIZE_MAX/sizeof(size_t))goto done;
    ids=malloc(tr.count*sizeof(*ids));x=malloc(64*784*sizeof(*x));if(!ids||!x||(use_adam&&!adam_init(&adam,&net,0.9,0.999,1e-8)))goto done;
    for(size_t i=0;i<tr.count;i++)ids[i]=i;
    RNG rng={123};printf("train_samples=%zu test_samples=%zu parameters=%zu epochs=%zu batch=64 lr=%.8g optimizer=%s backend=tensor\n",tr.count,te.count,nn_parameters(&net),epochs,lr,opt);puts("epoch,train_loss,train_accuracy,test_accuracy,train_seconds,inference_seconds");
    for(size_t ep=0;ep<epochs;ep++){
        double start=now();shuffle(ids,tr.count,&rng);loss=0;size_t hits=0;
        for(size_t i=0;i<tr.count;){size_t n=tr.count-i<64?tr.count-i:64;for(size_t j=0;j<n;j++){mnist_normalize(&tr,ids[i+j],x+j*784);y[j]=tr.labels[ids[i+j]];}if(!batch(&tape,&net,x,y,n,1,&loss,&hits))goto done;
            /* Cross entropy already returns a batch mean: do not divide again. */
            if(use_adam){if(!adam_step(&adam,&net,lr,1))goto done;}else nn_step(&net,lr,1);i+=n;}
        double elapsed=now()-start;total+=elapsed;loss/=tr.count;size_t correct=0;start=now();
        for(size_t i=0;i<te.count;){size_t n=te.count-i<64?te.count-i:64;for(size_t j=0;j<n;j++){mnist_normalize(&te,i+j,x+j*784);y[j]=te.labels[i+j];}if(!batch(&tape,&net,x,y,n,0,&loss,&correct))goto done;i+=n;}
        infer=now()-start;acc=(double)correct/te.count;printf("%zu,%.9f,%.6f,%.6f,%.6f,%.6f\n",ep+1,loss,(double)hits/tr.count,acc,elapsed,infer);fflush(stdout);
    }
    printf("final_train_loss=%.9f test_accuracy=%.6f total_train_seconds=%.6f final_inference_seconds=%.6f inference_us_per_sample=%.3f parameters=%zu\n",loss,acc,total,infer,1e6*infer/te.count,nn_parameters(&net));rc=0;
 done:if(rc)fprintf(stderr,"Tensor training failed\n");td_free(&tape);adam_free(&adam);nn_free(&net);mnist_free(&tr);mnist_free(&te);free(ids);free(x);return rc;
}
