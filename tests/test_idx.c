#include "mnist.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
static void be(FILE *f,unsigned x){unsigned char b[]={x>>24,x>>16,x>>8,x};assert(fwrite(b,1,4,f)==4);}
/* Synthetic, deliberately easy 28x28 fixture. NOT MNIST. */
static void fixture(const char *ip,const char *lp,unsigned n,int offset){FILE *i=fopen(ip,"wb"),*l=fopen(lp,"wb");assert(i&&l);be(i,2051);be(i,n);be(i,28);be(i,28);be(l,2049);be(l,n);for(unsigned k=0;k<n;k++){unsigned y=(k+offset)%10;unsigned char pixels[784]={0};for(unsigned j=0;j<20;j++)pixels[y*50+j]=255;pixels[600+(k+offset)%184]=128;assert(fwrite(pixels,1,784,i)==784);assert(fputc(y,l)!=EOF);}assert(!fclose(i));assert(!fclose(l));}
int main(int argc,char **argv){if(argc==5){fixture(argv[1],argv[2],1000,0);fixture(argv[3],argv[4],200,7);return 0;}assert(argc==3);fixture(argv[1],argv[2],10,0);MNIST d;assert(mnist_load(&d,argv[1],argv[2]));assert(d.count==10&&d.rows==28&&d.cols==28);double x[784];mnist_normalize(&d,0,x);assert(x[0]==1&&x[20]==0&&x[600]==128.0/255.0);mnist_free(&d);FILE *f=fopen(argv[2],"ab");assert(f);assert(fputc(0,f)!=EOF);assert(!fclose(f));assert(!mnist_load(&d,argv[1],argv[2]));assert(d.images==NULL&&d.labels==NULL);size_t a[]={0,1,2,3,4,5,6,7,8,9};RNG rng={5};shuffle(a,10,&rng);int seen[10]={0};for(size_t i=0;i<10;i++){assert(a[i]<10);seen[a[i]]++;}for(size_t i=0;i<10;i++)assert(seen[i]==1);remove(argv[1]);remove(argv[2]);puts("IDX/normalization/shuffle tests PASS");return 0;}
