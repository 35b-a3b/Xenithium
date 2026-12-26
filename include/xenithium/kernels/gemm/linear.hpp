// Xenithium · one Linear's weights on one card in the format they are held in, and the two GEMMs that read either
// format. A matrix holds exactly one format, so a caller neither keeps a field per format nor asks a model-wide switch
// which one is filled; a format added to the variant fails to compile here until both GEMMs serve it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>
#include <type_traits>
#include <utility>
#include <variant>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"

namespace xenithium::kernels {

class LinearWeights {
 public:
  LinearWeights() = default;  // no matrix: valid() is false, n() and k() are 0
  LinearWeights(const W4Mat &m) : m_(m) {}
  LinearWeights(const DenseWeights &m) : m_(m) {}

  // f(const W4Mat &) or f(const DenseWeights &), whichever is held.
  template <class F>
  decltype(auto) visit(F &&f) const { return std::visit(std::forward<F>(f), m_); }

  // The matrix in its own format, for the paths only one format has (the fused gate | up epilogue, the W4A8 lists);
  // null when it is held in another one.
  const W4Mat *w4() const { return std::get_if<W4Mat>(&m_); }
  const DenseWeights *dense() const { return std::get_if<DenseWeights>(&m_); }
  const uint8_t *w4_codes() const { return w4() ? w4()->w : nullptr; }

  int n() const { return visit([](const auto &m) { return m.n; }); }
  int k() const { return visit([](const auto &m) { return m.k; }); }
  size_t bytes() const { return visit([](const auto &m) { return m.bytes(); }); }
  bool valid() const { return visit([](const auto &m) { return m.valid(); }); }

 private:
  std::variant<W4Mat, DenseWeights> m_;
};

template <class>
inline constexpr bool kNoLinearGemm = false;

// A decode step's GEMM: y [rows][n] fp32 = x [rows][k] bf16 . W^T (w4a16_gemm_rows / dense_gemm). ksplit 0 = the
// format's own auto split; a caller that passes one computes it for the format it holds.
inline sycl::event linear_gemm(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, const LinearWeights &w, float *y, int ksplit = 0) {
  return w.visit([&](const auto &m) {
    using M = std::decay_t<decltype(m)>;
    if constexpr (std::is_same_v<M, W4Mat>) return w4a16_gemm_rows(q, rows, x, m.w, m.scales, y, m.n, m.k, ksplit);
    else if constexpr (std::is_same_v<M, DenseWeights>) return dense_gemm(q, rows, x, m, y, ksplit);
    else static_assert(kNoLinearGemm<M>, "linear_gemm: a weight format without a decode GEMM");
  });
}

// The many-row (prompt) GEMM: y [m][ldy] fp32 = x [m][ldx] bf16 . W^T (w4a16_gemm_pf / pf_dense).
inline sycl::event linear_gemm_pf(sycl::queue &q, int m, const sycl::ext::oneapi::bfloat16 *x, int ldx, const LinearWeights &w, float *y, int ldy) {
  return w.visit([&](const auto &mat) {
    using M = std::decay_t<decltype(mat)>;
    if constexpr (std::is_same_v<M, W4Mat>) return w4a16_gemm_pf(q, m, x, ldx, mat.w, mat.scales, y, ldy, mat.n, mat.k);
    else if constexpr (std::is_same_v<M, DenseWeights>) return pf_dense(q, m, mat, x, ldx, PfOut{y, nullptr, ldy});
    else static_assert(kNoLinearGemm<M>, "linear_gemm_pf: a weight format without a prompt GEMM");
  });
}

}  // namespace xenithium::kernels
