#include "kernels.h"
#include <assert.h>
#include <stdio.h>
/* Reference calculations and guarded unaligned arrays, including all tail lengths. */
static void near(double a,long double b){assert(fabsl((long double)a-b)<1e-12L);}
int main(void){
    for(size_t n=0;n<=33;n++){
        double a[36],b[36],g[36],m[36],v[36];long double dot=0;
        for(size_t i=0;i<36;i++){a[i]=0.125*(double)i-1;b[i]=0.03125*(double)i-0.25;g[i]=a[i];m[i]=0.01;v[i]=0.02;}
        for(size_t i=1;i<=n;i++)dot+=(long double)a[i]*b[i];
        near(k_dot(a+1,b+1,n),dot);
        k_axpy(a+1,b+1,-0.7,n);
        for(size_t i=0;i<36;i++)near(a[i],(long double)g[i]-(i>=1&&i<=n?0.7L*b[i]:0));
        k_add(a+1,b+1,n);
        for(size_t i=0;i<36;i++)near(a[i],(long double)g[i]+(i>=1&&i<=n?0.3L*b[i]:0));
        k_adam(a+1,b+1,m+1,v+1,n,0.001,0.25,0.9,0.999,0.19,0.001999,1e-8);
        for(size_t i=0;i<36;i++){
            int active=i>=1&&i<=n;long double x=(long double)b[i]*0.25L;
            long double em=active?0.9L*0.01L+0.1L*x:0.01L,ev=active?0.999L*0.02L+0.001L*x*x:0.02L;
            near(m[i],em);near(v[i],ev);
            near(a[i],(long double)g[i]+(active?0.3L*b[i]-0.001L*(em/0.19L)/(sqrtl(ev/0.001999L)+1e-8L):0));
        }
    }
    puts("Kernel tests PASS: lengths 0..33, unaligned buffers, tails, guard elements and Adam reference");return 0;
}
