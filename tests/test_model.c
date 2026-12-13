#include "nn.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
static void corrupt(const char *path,long offset,const unsigned char *bytes,size_t n){FILE *f=fopen(path,"r+b");assert(f);assert(!fseek(f,offset,SEEK_SET));assert(fwrite(bytes,1,n,f)==n);assert(!fclose(f));}
int main(int argc,char **argv){
    assert(argc==2);const char *path=argv[1];NN a={0},b={0};size_t s[]={2,8,2};
    const double x[4][2]={{0,0},{0,1},{1,0},{1,1}};const size_t y[]={0,1,1,0};
    assert(nn_init(&a,s,3,42));
    for(size_t ep=0;ep<3000;ep++){nn_zero_grad(&a);for(size_t i=0;i<4;i++)nn_backward(&a,x[i],y[i]);nn_step(&a,0.1,4);}
    assert(nn_save(&a,path));assert(nn_load(&b,path));assert(nn_parameters(&a)==nn_parameters(&b));
    for(size_t i=0;i<a.count;i++){Layer *p=&a.layers[i],*q=&b.layers[i];assert(p->w.rows==q->w.rows&&p->w.cols==q->w.cols);assert(!memcmp(p->w.data,q->w.data,p->w.rows*p->w.cols*sizeof(double)));assert(!memcmp(p->b.data,q->b.data,p->b.cols*sizeof(double)));}
    for(size_t i=0;i<4;i++){const double *p=nn_forward(&a,x[i]),*q=nn_forward(&b,x[i]);assert(!memcmp(p,q,2*sizeof(double)));assert(nn_argmax(q,2)==y[i]);}
    unsigned char bad=0xff;corrupt(path,0,&bad,1);assert(!nn_load(&b,path));assert(nn_predict(&b,x[1])==1);
    assert(nn_save(&a,path));unsigned char zero[8]={0};corrupt(path,16,zero,8);assert(!nn_load(&b,path));
    assert(nn_save(&a,path));unsigned char huge[8]={255,255,255,255,255,255,255,255};corrupt(path,16,huge,8);assert(!nn_load(&b,path));
    assert(nn_save(&a,path));unsigned char nan[8]={0,0,0,0,0,0,248,127};corrupt(path,40,nan,8);assert(!nn_load(&b,path));
    assert(nn_save(&a,path));FILE *f=fopen(path,"ab");assert(f);assert(fputc(0,f)!=EOF);assert(!fclose(f));assert(!nn_load(&b,path));
    f=fopen(path,"wb");assert(f);assert(fwrite("CNNMOD1",1,7,f)==7);assert(!fclose(f));assert(!nn_load(&b,path));
    assert(nn_save(&a,path));assert(nn_load(&b,path));nn_free(&a);nn_free(&b);assert(!remove(path));assert(!nn_load(&b,path));
    puts("Model serialization tests PASS: bit-identical weights and predictions, malformed files rejected");return 0;
}
