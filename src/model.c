#include "nn.h"
#include <stdio.h>
#include <string.h>
#include <float.h>
#include <limits.h>
#include <math.h>

/* CNNMOD1: 8-byte magic, u64 width count, widths, then weights/biases.
 * All integers and IEEE binary64 payloads are little-endian. */
static const unsigned char magic[8]={'C','N','N','M','O','D','1',0};
#define MAX_WIDTHS 64u
#define MAX_PARAMS 10000000u
static int supported(void) {
    return CHAR_BIT==8 && sizeof(double)==8 && FLT_RADIX==2 && DBL_MANT_DIG==53 && DBL_MAX_EXP==1024;
}
static int put64(FILE *f,uint64_t x) {
    unsigned char b[8]; for(unsigned i=0;i<8;i++) b[i]=(unsigned char)(x>>(8*i));
    return fwrite(b,1,8,f)==8;
}
static int get64(FILE *f,uint64_t *x) {
    unsigned char b[8]; if(fread(b,1,8,f)!=8)return 0;
    *x=0;for(unsigned i=0;i<8;i++) *x|=(uint64_t)b[i]<<(8*i);return 1;
}
static int shape(const size_t *s,size_t n,size_t *params) {
    if(n<2||n>MAX_WIDTHS)return 0;
    size_t total=0;
    for(size_t i=0;i<n;i++) if(!s[i]||s[i]>MAX_PARAMS)return 0;
    for(size_t i=1;i<n;i++) {
        if(s[i-1]+1>(MAX_PARAMS-total)/s[i])return 0;
        total+=(s[i-1]+1)*s[i];
    }
    *params=total;return 1;
}
static int write_matrix(FILE *f,const Matrix *m) {
    for(size_t i=0;i<m->rows*m->cols;i++) {
        uint64_t u; if(!isfinite(m->data[i]))return 0;
        memcpy(&u,&m->data[i],8);if(!put64(f,u))return 0;
    }return 1;
}
static int read_matrix(FILE *f,Matrix *m) {
    for(size_t i=0;i<m->rows*m->cols;i++) {
        uint64_t u;if(!get64(f,&u))return 0;
        memcpy(&m->data[i],&u,8);if(!isfinite(m->data[i]))return 0;
    }return 1;
}
int nn_save(const NN *net,const char *path) {
    if(!net||!path||!supported()||!net->layers||!net->count||net->count>=MAX_WIDTHS)return 0;
    size_t s[MAX_WIDTHS],params;s[0]=net->input;
    for(size_t i=0;i<net->count;i++)s[i+1]=net->layers[i].w.cols;
    if(!shape(s,net->count+1,&params))return 0;
    FILE *f=fopen(path,"wb");if(!f)return 0;
    int ok=fwrite(magic,1,8,f)==8&&put64(f,net->count+1);
    for(size_t i=0;ok&&i<=net->count;i++)ok=put64(f,s[i]);
    for(size_t i=0;ok&&i<net->count;i++)ok=write_matrix(f,&net->layers[i].w)&&write_matrix(f,&net->layers[i].b);
    if(fclose(f)!=0)ok=0;
    return ok;
}
int nn_load(NN *net,const char *path) {
    if(!net||!path||!supported())return 0;
    FILE *f=fopen(path,"rb");if(!f)return 0;
    NN tmp={0};unsigned char b[8];uint64_t n,v;size_t s[MAX_WIDTHS],params;int ok=0;
    if(fread(b,1,8,f)!=8||memcmp(b,magic,8)||!get64(f,&n)||n<2||n>MAX_WIDTHS)goto done;
    for(size_t i=0;i<(size_t)n;i++) {
        if(!get64(f,&v)||!v||v>MAX_PARAMS)goto done;
        s[i]=(size_t)v;
    }
    if(!shape(s,(size_t)n,&params))goto done;
    /* Reject truncated/oversized files before allocating model buffers. */
    long offset=ftell(f);if(offset<0||fseek(f,0,SEEK_END)!=0)goto done;
    long end=ftell(f);if(end<offset||(uint64_t)(end-offset)!=(uint64_t)params*8||fseek(f,offset,SEEK_SET)!=0)goto done;
    if(!nn_init(&tmp,s,(size_t)n,0))goto done;
    for(size_t i=0;i<tmp.count;i++)if(!read_matrix(f,&tmp.layers[i].w)||!read_matrix(f,&tmp.layers[i].b))goto done;
    if(fgetc(f)!=EOF||ferror(f))goto done;
    ok=1;
 done:
    if(fclose(f)!=0)ok=0;
    if(ok){nn_free(net);*net=tmp;}else nn_free(&tmp);
    return ok;
}
