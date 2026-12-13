#include "mnist.h"
#include <stdio.h>
#include <stdlib.h>
static int u32(FILE *f,uint32_t *v) { unsigned char a[4];if(fread(a,1,4,f)!=4)return 0;*v=((uint32_t)a[0]<<24)|((uint32_t)a[1]<<16)|((uint32_t)a[2]<<8)|a[3];return 1; }
void mnist_free(MNIST *d) { free(d->images);free(d->labels);*d=(MNIST){0}; }
int mnist_load(MNIST *d,const char *ip,const char *lp) {
    *d=(MNIST){0};FILE *i=fopen(ip,"rb"),*l=fopen(lp,"rb");int ok=0;uint32_t im,n,r,c,lm,ln;
    if(!i||!l||!u32(i,&im)||!u32(i,&n)||!u32(i,&r)||!u32(i,&c)||!u32(l,&lm)||!u32(l,&ln))goto done;
    if(im!=2051||lm!=2049||!n||n!=ln||r!=28||c!=28)goto done;
    if (SIZE_MAX / (size_t)n < 784) goto done;
    size_t bytes=(size_t)n*784;d->images=malloc(bytes);d->labels=malloc(n);if(!d->images||!d->labels)goto done;
    if(fread(d->images,1,bytes,i)!=bytes||fread(d->labels,1,n,l)!=n||fgetc(i)!=EOF||fgetc(l)!=EOF||ferror(i)||ferror(l))goto done;
    for(size_t k=0;k<n;k++)if(d->labels[k]>=10)goto done;
    d->count=n;d->rows=r;d->cols=c;ok=1;
 done: if(i)fclose(i);if(l)fclose(l);if(!ok)mnist_free(d);return ok;
}
void mnist_normalize(const MNIST *d,size_t i,double *x) { size_t n=d->rows*d->cols;const unsigned char *p=d->images+i*n;for(size_t j=0;j<n;j++)x[j]=(double)p[j]/255.0; }
void shuffle(size_t *a,size_t n,RNG *r) { for(size_t i=n;i>1;i--) {size_t j=rng_bounded(r,i),t=a[i-1];a[i-1]=a[j];a[j]=t;} }
