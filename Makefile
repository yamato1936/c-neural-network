CC = gcc
AR = ar
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
LDLIBS += -lm
BUILD ?= build
LIB := $(BUILD)/libcnn.a
OBJS := $(addprefix $(BUILD)/,matrix.o nn.o mnist.o model.o adam.o)
BINS := $(addprefix $(BUILD)/,train_mnist infer_mnist xor test_matrix test_gradient test_idx test_model test_adam)
.PHONY: all test sanitize smoke clean
all: $(BINS)
$(BUILD):
	mkdir -p $@
$(BUILD)/%.o: src/%.c include/matrix.h include/nn.h include/mnist.h | $(BUILD)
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
smoke: all
	$(BUILD)/test_idx $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.1 128 $(BUILD)/synthetic-model.bin
	$(BUILD)/infer_mnist $(BUILD)/synthetic-model.bin $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels
	$(BUILD)/train_mnist $(BUILD)/synthetic-train-images $(BUILD)/synthetic-train-labels $(BUILD)/synthetic-test-images $(BUILD)/synthetic-test-labels 3 64 0.001 128 - adam
sanitize:
	$(MAKE) BUILD=build-san CFLAGS='-O1 -g -std=c11 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie' LDFLAGS='-fsanitize=address,undefined -no-pie' all
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(MAKE) BUILD=build-san test smoke
clean:
	rm -rf build build-san
