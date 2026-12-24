/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef TENSORFLOW_LITE_MICRO_KERNELS_ALLOCATION_FAILURE_TEST_UTIL_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_ALLOCATION_FAILURE_TEST_UTIL_H_

#include <cstddef>
#include <cstdint>

#include "tensorflow/lite/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "tensorflow/lite/micro/compatibility.h"
#include "tensorflow/lite/micro/fake_micro_context.h"
#include "tensorflow/lite/micro/micro_arena_constants.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/mock_micro_graph.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

namespace tflite {
namespace testing {

// A FakeMicroContext where a single allocation, selected by its position in the
// sequence of allocations made by the kernel, returns nullptr.
class FailingMicroContext : public micro::FakeMicroContext {
 public:
  FailingMicroContext(TfLiteTensor* tensors,
                      SingleArenaBufferAllocator* allocator,
                      micro::MicroGraph* graph, int failing_allocation)
      : FakeMicroContext(tensors, allocator, graph),
        allocations_until_failure_(failing_allocation) {}

  void* AllocatePersistentBuffer(size_t bytes) override {
    return ShouldFail() ? nullptr
                        : FakeMicroContext::AllocatePersistentBuffer(bytes);
  }

  TfLiteTensor* AllocateTempTfLiteTensor(int tensor_index) override {
    return ShouldFail()
               ? nullptr
               : FakeMicroContext::AllocateTempTfLiteTensor(tensor_index);
  }

  uint8_t* AllocateTempBuffer(size_t size, size_t alignment) override {
    return ShouldFail() ? nullptr
                        : FakeMicroContext::AllocateTempBuffer(size, alignment);
  }

  bool has_failed() const { return allocations_until_failure_ < 0; }

 private:
  bool ShouldFail() { return allocations_until_failure_-- == 0; }

  int allocations_until_failure_;

  TF_LITE_REMOVE_VIRTUAL_DELETE
};

// Runs Init and Prepare once for every allocation made by the kernel, failing a
// different allocation each time, and expects Prepare to return an error rather
// than succeed or crash.
inline void ExpectPrepareFailsOnAnyAllocationFailure(
    const TFLMRegistration& registration, TfLiteTensor* tensors,
    TfLiteIntArray* inputs, TfLiteIntArray* outputs, const void* builtin_data) {
  constexpr size_t kArenaSize = 10000;
  alignas(MicroArenaBufferAlignment()) static uint8_t arena[kArenaSize];

  for (int failing_allocation = 0;; ++failing_allocation) {
    SingleArenaBufferAllocator* allocator =
        SingleArenaBufferAllocator::Create(arena, kArenaSize);
    micro::MockMicroGraph graph(allocator);
    FailingMicroContext micro_context(tensors, allocator, &graph,
                                      failing_allocation);
    TfLiteContext context = {};
    micro_context.InitTfLiteContext(&context);

    TfLiteNode node = {};
    node.inputs = inputs;
    node.outputs = outputs;
    node.builtin_data = const_cast<void*>(builtin_data);
    node.user_data = registration.init(
        &context, static_cast<const char*>(builtin_data), /*length=*/0);

    const TfLiteStatus status = registration.prepare(&context, &node);
    if (!micro_context.has_failed()) {
      // Every allocation has been covered.
      EXPECT_EQ(status, kTfLiteOk);
      EXPECT_GT(failing_allocation, 0);
      return;
    }
    EXPECT_EQ(status, kTfLiteError);
  }
}

}  // namespace testing
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_ALLOCATION_FAILURE_TEST_UTIL_H_
