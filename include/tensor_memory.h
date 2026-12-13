#ifndef CNN_TENSOR_MEMORY_H
#define CNN_TENSOR_MEMORY_H
#include "matrix.h"
typedef struct TDSlot TDSlot;
typedef struct {
    size_t requests, allocations, reuses, requested_bytes, retained_bytes;
    double allocation_seconds, reset_seconds, leaf_copy_seconds;
} TDMemoryStats;
typedef struct {
    TDSlot *slots;
    size_t used, count, capacity;
    int pool, profile;
    TDMemoryStats stats;
} TDMemory;
/* All times use the C11 wall clock, as in the original trainer. */
double td_clock(void);
int td_memory_alloc(TDMemory *m, Matrix *out, size_t rows, size_t cols);
void td_memory_release(TDMemory *m, Matrix *out);
void td_memory_reset(TDMemory *m);
void td_memory_free(TDMemory *m);
#endif
