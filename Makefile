CC = gcc
AR = ar
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
LDLIBS += -lm
OPENMP ?= 0
ifeq ($(OPENMP),1)
BUILD ?= build-omp
override CFLAGS += -fopenmp
override LDFLAGS += -fopenmp
else
BUILD ?= build
endif
LIB := $(BUILD)/libcnn.a
OBJS := $(addprefix $(BUILD)/,matrix.o nn.o mnist.o model.o adam.o parallel.o)
BINS := $(addprefix $(BUILD)/,train_mnist infer_mnist xor test_matrix test_gradient test_idx test_model test_adam test_parallel)
.PHONY: all test sanitize smoke clean
all: $(BINS)
$(BUILD):
	mkdir -p $@
$(BUILD)/%.o: src/%.c include/matrix.h include/nn.h include/mnist.h include/parallel.h | $(BUILD)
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
smoke: all
	$(BUILD)/test_idx $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.1 128 $(BUILD)/synthetic-model.bin
	$(BUILD)/infer_mnist $(BUILD)/synthetic-model.bin $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.001 128 - adam
ifeq ($(OPENMP),1)
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.1 128 - sgd 4
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.001 128 - adam 4
endif
sanitize:
	$(MAKE) BUILD=build-san$(if $(filter 1,$(OPENMP)),-omp) CFLAGS='-O1 -g -std=c11 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie' LDFLAGS='-fsanitize=address,undefined -no-pie' all
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(MAKE) BUILD=build-san$(if $(filter 1,$(OPENMP)),-omp) test smoke
clean:
	rm -rf build build-san build-omp build-san-omp
