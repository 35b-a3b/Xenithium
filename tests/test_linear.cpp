// Host gate for kernels::LinearWeights (one matrix, one format) and the store's DeviceTensor::linear.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "xenithium/kernels/gemm/linear.hpp"
#include "xenithium/load/dense_store.hpp"

namespace k = xenithium::kernels;
using Store = xenithium::model::DenseSpec::Store;

namespace {
int g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
}  // namespace

int main() {
  alignas(64) static uint8_t codes[64] = {};
  static uint16_t scale16[8] = {};
  static float scale[8] = {};

  const k::LinearWeights none;
  expect(!none.valid() && none.n() == 0 && none.k() == 0 && !none.w4_codes() && !none.dense(), "no matrix: not valid, 0 x 0, no codes of either format");

  xenithium::load::DeviceTensor t;
  t.ptr = codes, t.scale16 = scale16, t.rows = 250, t.cols = 256, t.store = Store::w4;
  const k::LinearWeights w4 = t.linear();
  expect(w4.valid() && w4.w4() && !w4.dense() && w4.w4_codes() == codes && w4.n() == 256 && w4.k() == 256, "a w4 tensor: the W4 matrix, n padded to 16");
  expect(w4.w4()->scales == reinterpret_cast<const sycl::half *>(scale16), "a w4 tensor: its fp16 group scales");

  t.store = Store::i8, t.scale16 = nullptr, t.scale = scale;
  const k::LinearWeights i8 = t.linear();
  expect(i8.valid() && !i8.w4() && i8.dense() && i8.dense()->kind == k::DenseKind::i8 && i8.dense()->scale == scale && i8.n() == 256 && i8.k() == 256,
         "an int8 tensor: the dense matrix and its row scales");
  expect(!i8.w4_codes(), "an int8 tensor has no W4 codes: the W4-only lists (W4A8 decode, KV lending, the keep list) skip it");

  t.store = Store::bf16, t.scale = nullptr;
  const k::LinearWeights b16 = t.linear();
  expect(b16.valid() && !b16.w4() && b16.dense() && b16.dense()->kind == k::DenseKind::bf16, "a bf16 tensor: the dense matrix");

  t.store = Store::raw;
  bool threw = false;
  try {
    (void)t.linear();
  } catch (const std::exception &) {
    threw = true;
  }
  expect(threw, "a raw tensor is no Linear: refused");

  k::LinearWeights w = i8;
  w = *w4.w4();
  expect(w.w4() && !w.dense(), "assigning another format replaces the matrix: never two at once");

  std::printf("linear: %d failed\n", g_fail);
  return g_fail ? 1 : 0;
}
