#ifndef CNN_AUTOGRAD_H
#define CNN_AUTOGRAD_H
#include <stddef.h>
#include <stdint.h>

typedef size_t ADValue;
#define AD_INVALID SIZE_MAX
/* Append-only scalar tape. IDs are local to a tape and expire on reset/free.
 * Initialize to zero. Do not copy a live tape or share it across threads. */
typedef struct ADNode ADNode;
typedef struct { ADNode *nodes; size_t count, capacity; } ADTape;
void ad_reset(ADTape *t);
void ad_free(ADTape *t);
ADValue ad_leaf(ADTape *t,double x);
ADValue ad_add(ADTape *t,ADValue a,ADValue b);
ADValue ad_sub(ADTape *t,ADValue a,ADValue b);
ADValue ad_mul(ADTape *t,ADValue a,ADValue b);
ADValue ad_div(ADTape *t,ADValue a,ADValue b);
ADValue ad_neg(ADTape *t,ADValue a);
ADValue ad_exp(ADTape *t,ADValue a);
ADValue ad_log(ADTape *t,ADValue a);
ADValue ad_pow(ADTape *t,ADValue a,double exponent);
ADValue ad_relu(ADTape *t,ADValue a);
ADValue ad_tanh(ADTape *t,ADValue a);
double ad_value(const ADTape *t,ADValue a);
double ad_grad(const ADTape *t,ADValue a);
/* Clears all gradients, seeds output with 1, and runs reverse mode.
 * Returns 0 for invalid output or nonfinite gradients. On failure discard gradients. */
int ad_backward(ADTape *t,ADValue output);
#endif
