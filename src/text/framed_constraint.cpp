#include "xenithium/text/framed_constraint.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace xenithium::text {

namespace {

class FramedConstraint final : public core::TokenConstraint {
 public:
  FramedConstraint(std::shared_ptr<const MessageFrame> frame, std::unique_ptr<core::TokenConstraint> inner)
      : frame_(std::move(frame)), inner_(std::move(inner)) {}

  const uint64_t *allowed() override {
    if (failed_ || phase_ == Phase::thinking) return nullptr;
    if (phase_ == Phase::answer) return inner_->allowed();
    mask_.assign(static_cast<size_t>((frame_->vocab + 63) / 64), 0);
    for (const std::vector<int32_t> *h : headers())
      if (const auto t = static_cast<size_t>((*h)[at_]); t / 64 < mask_.size()) mask_[t / 64] |= uint64_t{1} << (t % 64);
    return mask_.data();
  }

  void accept(int32_t token) override {
    if (failed_) return;
    if (phase_ == Phase::answer) return inner_->accept(token);
    if (phase_ == Phase::thinking) {
      if (token == frame_->end) phase_ = Phase::next, at_ = 0;
      return;
    }
    // the headers this token goes on with; one that is complete opens its message
    const std::vector<int32_t> *taken = nullptr;
    think_ = think_ && phase_ == Phase::start && at_ < frame_->think.size() && frame_->think[at_] == token;
    if (phase_ == Phase::start) answer_ = answer_ && at_ < frame_->answer.size() && frame_->answer[at_] == token;
    if (phase_ == Phase::start) taken = think_ ? &frame_->think : answer_ ? &frame_->answer : nullptr;
    else if (frame_->next[at_] == token) taken = &frame_->next;
    if (!taken) {
      failed_ = true;
      return;
    }
    if (++at_ < taken->size()) return;
    phase_ = taken == &frame_->think ? Phase::thinking : Phase::answer;
  }

  bool try_accept(int32_t token) override {
    return phase_ == Phase::answer && !failed_ ? inner_->try_accept(token) : core::TokenConstraint::try_accept(token);
  }

  int32_t waiting_for() const override {
    if (failed_) return -1;
    return phase_ == Phase::thinking ? frame_->end : phase_ == Phase::answer ? inner_->waiting_for() : -1;
  }
  bool starts_at(int32_t token) const override {
    return phase_ == Phase::answer ? inner_->starts_at(token) : core::TokenConstraint::starts_at(token);
  }
  bool failed() const override { return failed_ || inner_->failed(); }
  std::string failure() const override { return failed_ ? std::string("the reply left the chat format's message headers") : inner_->failure(); }

  void forced(std::vector<int32_t> &out, int max) override {
    out.clear();
    if (failed_ || max <= 0) return;
    if (phase_ == Phase::answer) return inner_->forced(out, max);
    if (phase_ != Phase::next) return;
    const auto from = frame_->next.begin() + static_cast<std::ptrdiff_t>(at_);
    out.assign(from, from + std::min<std::ptrdiff_t>(max, frame_->next.end() - from));
  }

  std::unique_ptr<core::TokenConstraint> clone() const override {
    std::unique_ptr<core::TokenConstraint> inner = inner_->clone();
    if (!inner) return nullptr;
    auto c = std::make_unique<FramedConstraint>(frame_, std::move(inner));
    c->phase_ = phase_, c->at_ = at_, c->think_ = think_, c->answer_ = answer_, c->failed_ = failed_;
    return c;
  }

 private:
  enum class Phase { start, thinking, next, answer };

  // the headers the tokens so far may still be
  std::vector<const std::vector<int32_t> *> headers() const {
    if (phase_ == Phase::next) return {&frame_->next};
    std::vector<const std::vector<int32_t> *> h;
    if (think_) h.push_back(&frame_->think);
    if (answer_) h.push_back(&frame_->answer);
    return h;
  }

  std::shared_ptr<const MessageFrame> frame_;
  std::unique_ptr<core::TokenConstraint> inner_;
  Phase phase_ = Phase::start;
  size_t at_ = 0;                      // the header's tokens accepted
  bool think_ = true, answer_ = true;  // Phase::start: the header may still be this one
  bool failed_ = false;
  std::vector<uint64_t> mask_;
};

class FramedSpec final : public core::ConstraintSpec {
 public:
  FramedSpec(std::shared_ptr<const core::ConstraintSpec> inner, std::shared_ptr<const MessageFrame> frame)
      : inner_(std::move(inner)), frame_(std::move(frame)) {}
  std::unique_ptr<core::TokenConstraint> start() const override { return std::make_unique<FramedConstraint>(frame_, inner_->start()); }

 private:
  std::shared_ptr<const core::ConstraintSpec> inner_;
  std::shared_ptr<const MessageFrame> frame_;
};

}  // namespace

std::shared_ptr<const core::ConstraintSpec> frame_constraint(std::shared_ptr<const core::ConstraintSpec> inner,
                                                             std::shared_ptr<const MessageFrame> frame) {
  if (!inner || !frame || !frame->valid()) return inner;
  return std::make_shared<FramedSpec>(std::move(inner), std::move(frame));
}

}  // namespace xenithium::text
