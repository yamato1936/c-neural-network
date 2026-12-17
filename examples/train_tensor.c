#include "tensor.h"
#include "nn.h"
#include "mnist.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <errno.h>
typedef struct { double shuffle,normalize,reset,forward,backward,grad_copy,optimizer; } Profile;
static double stamp(const Profile *p){return p?td_clock():0;}
static void tick(double *v,double start){*v+=td_clock()-start;}
static size_t number(const char *s){char *e;errno=0;if(*s<'0'||*s>'9')return 0;unsigned long long n=strtoull(s,&e,10);return errno||*e||n>SIZE_MAX?0:(size_t)n;}
/* Only initialization and optimizer updates use NN; all derivatives come from the tape. */
static int batch(TDTape *t,NN *net,const double *x,const size_t *y,size_t n,int train,double *loss,size_t *hits,Profile *p){
    double start=stamp(p);td_reset(t);if(p)tick(&p->reset,start);start=stamp(p);
    TDValue a=td_leaf(t,n,net->input,x,0),w[2],b[2];
    for(size_t l=0;l<2;l++){Layer *q=&net->layers[l];w[l]=td_leaf(t,q->w.rows,q->w.cols,q->w.data,train);b[l]=td_leaf(t,1,q->b.cols,q->b.data,train);a=td_bias(t,td_matmul(t,a,w[l]),b[l]);if(!l)a=td_relu(t,a);}
    const Matrix *logits=td_value(t,a);if(!logits)return 0;
    for(size_t i=0;i<n;i++)*hits+=nn_argmax(logits->data+i*10,10)==y[i];
    if(!train)return 1;
    TDValue z=td_cross_entropy(t,a,y,n);if(p)tick(&p->forward,start);start=stamp(p);
    if(!td_backward(t,z))return 0;
    *loss+=td_value(t,z)->data[0]*n;if(p)tick(&p->backward,start);start=stamp(p);
    for(size_t l=0;l<2;l++){Layer *q=&net->layers[l];memcpy(q->gw.data,td_grad(t,w[l])->data,q->w.rows*q->w.cols*sizeof(double));memcpy(q->gb.data,td_grad(t,b[l])->data,q->b.cols*sizeof(double));}
    if(p)tick(&p->grad_copy,start);
    return 1;
}
static void print_profile(const Profile *p,const TDMemoryStats *s,double total){
    double accounted=p->shuffle+p->normalize+p->reset+p->forward+p->backward+p->grad_copy+p->optimizer;
    printf("profile_seconds shuffle=%.6f normalize=%.6f reset=%.6f forward=%.6f backward=%.6f grad_copy=%.6f optimizer=%.6f other=%.6f total=%.6f\n",p->shuffle,p->normalize,p->reset,p->forward,p->backward,p->grad_copy,p->optimizer,total-accounted,total);
    printf("profile_nested_seconds buffer_acquire=%.6f leaf_copy=%.6f tape_reset=%.6f\n",s->allocation_seconds,s->leaf_copy_seconds,s->reset_seconds);
    printf("profile_buffers requests=%zu allocations=%zu reuses=%zu requested_bytes=%zu retained_bytes=%zu\n",s->requests,s->allocations,s->reuses,s->requested_bytes,s->retained_bytes);
}
int main(int argc,char **argv){
    if(argc<5||argc>10){fprintf(stderr,"Usage: %s TRAIN_IMAGES TRAIN_LABELS TEST_IMAGES TEST_LABELS [epochs=10] [sgd|adam] [heap|pool] [off|profile] [plain|blocked|micro]\n",argv[0]);return 1;}
    size_t epochs=argc>5?number(argv[5]):10;const char *opt=argc>6?argv[6]:"sgd",*memory=argc>7?argv[7]:"heap",*profiling=argc>8?argv[8]:"off";const char *gemm=argc>9?argv[9]:"plain";int blocked=!strcmp(gemm,"micro")?2:!strcmp(gemm,"blocked");int use_adam=!strcmp(opt,"adam"),pool=!strcmp(memory,"pool"),profile=!strcmp(profiling,"profile");if((!blocked&&strcmp(gemm,"plain"))||!epochs||(!use_adam&&strcmp(opt,"sgd"))||(!pool&&strcmp(memory,"heap"))||(!profile&&strcmp(profiling,"off")))return 1;
    MNIST tr={0},te={0};NN net={0};Adam adam={0};TDTape tape={0},eval_tape={0};Profile metrics={0},*p=profile?&metrics:NULL;size_t *ids=NULL;double *x=NULL;size_t y[64],sizes[]={784,128,10};int rc=1;double lr=use_adam?0.001:0.1,total=0,loss=0,acc=0,infer=0;
    if(!td_configure(&tape,pool,profile)||!td_configure(&eval_tape,pool,0)||!td_set_gemm(&tape,blocked)||!td_set_gemm(&eval_tape,blocked)||!mnist_load(&tr,argv[1],argv[2])||!mnist_load(&te,argv[3],argv[4])||!nn_init(&net,sizes,3,42)||tr.count>SIZE_MAX/sizeof(size_t))goto done;
    ids=malloc(tr.count*sizeof(*ids));x=malloc(64*784*sizeof(*x));if(!ids||!x||(use_adam&&!adam_init(&adam,&net,0.9,0.999,1e-8)))goto done;
    for(size_t i=0;i<tr.count;i++)ids[i]=i;
    RNG rng={123};printf("train_samples=%zu test_samples=%zu parameters=%zu epochs=%zu batch=64 lr=%.8g optimizer=%s backend=tensor memory=%s profile=%s gemm=%s\n",tr.count,te.count,nn_parameters(&net),epochs,lr,opt,memory,profiling,gemm);puts("epoch,train_loss,train_accuracy,test_accuracy,train_seconds,inference_seconds");
    for(size_t ep=0;ep<epochs;ep++){
        double start=td_clock(),part=stamp(p);shuffle(ids,tr.count,&rng);if(p)tick(&p->shuffle,part);loss=0;size_t hits=0;
        for(size_t i=0;i<tr.count;){size_t n=tr.count-i<64?tr.count-i:64;part=stamp(p);for(size_t j=0;j<n;j++){mnist_normalize(&tr,ids[i+j],x+j*784);y[j]=tr.labels[ids[i+j]];}if(p)tick(&p->normalize,part);if(!batch(&tape,&net,x,y,n,1,&loss,&hits,p))goto done;
            /* Cross entropy already returns a batch mean: do not divide again. */
            part=stamp(p);if(use_adam){if(!adam_step(&adam,&net,lr,1))goto done;}else nn_step(&net,lr,1);if(p)tick(&p->optimizer,part);i+=n;}
        double elapsed=td_clock()-start;total+=elapsed;loss/=tr.count;size_t correct=0;start=td_clock();
        for(size_t i=0;i<te.count;){size_t n=te.count-i<64?te.count-i:64;for(size_t j=0;j<n;j++){mnist_normalize(&te,i+j,x+j*784);y[j]=te.labels[i+j];}if(!batch(&eval_tape,&net,x,y,n,0,&loss,&correct,NULL))goto done;i+=n;}
        infer=td_clock()-start;acc=(double)correct/te.count;printf("%zu,%.9f,%.6f,%.6f,%.6f,%.6f\n",ep+1,loss,(double)hits/tr.count,acc,elapsed,infer);fflush(stdout);
    }
    printf("final_train_loss=%.9f test_accuracy=%.6f total_train_seconds=%.6f final_inference_seconds=%.6f inference_us_per_sample=%.3f parameters=%zu\n",loss,acc,total,infer,1e6*infer/te.count,nn_parameters(&net));
    if(p){print_profile(p,&tape.memory.stats,total);printf("profile_gemm forward_seconds=%.6f backward_seconds=%.6f forward_calls=%zu backward_calls=%zu\n",tape.gemm_forward_seconds,tape.gemm_backward_seconds,tape.gemm_forward_calls,tape.gemm_backward_calls);}
    rc=0;
 done:if(rc)fprintf(stderr,"Tensor training failed\n");td_free(&eval_tape);td_free(&tape);adam_free(&adam);nn_free(&net);mnist_free(&tr);mnist_free(&te);free(ids);free(x);return rc;
}
