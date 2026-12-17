CC = gcc
AR = ar
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
LDLIBS += -lm
OPENMP ?= 0
ifeq ($(OPENMP),1)
OMP_SUFFIX := -omp
override CFLAGS += -fopenmp
override LDFLAGS += -fopenmp
endif
SIMD ?= none
ifneq ($(filter $(SIMD),none auto avx2),$(SIMD))
$(error SIMD must be none, auto or avx2)
endif
ifneq ($(SIMD),none)
SIMD_SUFFIX := -$(SIMD)
override CFLAGS += -mavx2 -mfma
endif
ifeq ($(SIMD),avx2)
override CPPFLAGS += -DNN_EXPLICIT_SIMD
endif
BUILD ?= build$(OMP_SUFFIX)$(SIMD_SUFFIX)
LIB := $(BUILD)/libcnn.a
OBJS := $(addprefix $(BUILD)/,matrix.o nn.o mnist.o model.o adam.o parallel.o autograd.o tensor.o tensor_memory.o gemm.o)
BINS := $(addprefix $(BUILD)/,train_mnist infer_mnist xor test_matrix test_gradient test_idx test_model test_adam test_parallel test_kernels test_autograd autograd_xor test_tensor train_tensor test_tensor_memory test_gemm test_micro)
.PHONY: all test sanitize smoke clean
all: $(BINS)
$(BUILD):
	mkdir -p $@
$(BUILD)/%.o: src/%.c include/matrix.h include/nn.h include/mnist.h include/parallel.h include/kernels.h include/autograd.h include/tensor.h include/tensor_memory.h include/gemm.h include/gemm_micro.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
$(LIB): $(OBJS)
	$(AR) rcs $@ $^
$(BUILD)/%: examples/%.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@
$(BUILD)/%: tests/%.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@
test: all
	$(BUILD)/test_matrix
	$(BUILD)/test_gradient
	$(BUILD)/test_idx $(BUILD)/test-images $(BUILD)/test-labels
	$(BUILD)/xor
	$(BUILD)/test_model $(BUILD)/test-model.bin
	$(BUILD)/test_adam
	$(BUILD)/test_parallel
	$(BUILD)/test_kernels
	$(BUILD)/test_autograd
	$(BUILD)/autograd_xor
	$(BUILD)/test_tensor
	$(BUILD)/test_tensor_memory
	$(BUILD)/test_gemm
	$(BUILD)/test_micro
smoke: all
	$(BUILD)/test_idx $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.1 128 $(BUILD)/synthetic-model.bin
	$(BUILD)/infer_mnist $(BUILD)/synthetic-model.bin $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.001 128 - adam
	$(BUILD)/train_tensor $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 sgd
	$(BUILD)/train_tensor $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 adam
	$(BUILD)/train_tensor $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 sgd pool profile
	$(BUILD)/train_tensor $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 adam pool profile
	$(BUILD)/train_tensor $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 sgd heap profile blocked
	$(BUILD)/train_tensor $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 adam heap profile blocked
	$(BUILD)/train_tensor $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 sgd heap profile micro
	$(BUILD)/train_tensor $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 adam heap profile micro
ifeq ($(OPENMP),1)
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.1 128 - sgd 4
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.001 128 - adam 4
endif
sanitize:
	$(MAKE) BUILD=build-san$(OMP_SUFFIX)$(SIMD_SUFFIX) CFLAGS='-O1 -g -std=c11 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie' LDFLAGS='-fsanitize=address,undefined -no-pie' all
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(MAKE) BUILD=build-san$(OMP_SUFFIX)$(SIMD_SUFFIX) test smoke
clean:
	rm -rf build build-san build-omp build-san-omp build-auto build-avx2 build-omp-auto build-omp-avx2 build-san-auto build-san-avx2 build-san-omp-auto build-san-omp-avx2
