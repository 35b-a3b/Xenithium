// Xenithium · NemoChonk image-row store: virtual ids, a projected-row pool on every card, leases,
// LRU eviction and cooperative encode-ahead for the model's prefill loop.
#include "xenithium/arch/nemochonk/vision_device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

#include "xenithium/model/vision.hpp"

namespace xenithium::arch::nemochonk {

using Clock = std::chrono::steady_clock;
namespace {

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

NemoVisionStore::Lease::~Lease() {
  if (store && key) store->release(key);
}

NemoVisionStore::NemoVisionStore(Fabric &fab, std::unique_ptr<NemoVisionTower> tower, const VisionConfig &vc, int64_t vocab,
                                 int64_t rows)
    : fab_(fab), tower_(std::move(tower)), vc_(vc), vocab_(vocab), rows_(rows) {
  if (rows <= 0) throw std::invalid_argument("nemochonk vision store: no image rows");
  if (tower_->out_dim() != vc_.out_hidden)
    throw std::runtime_error("nemochonk vision store: projected width differs from the text hidden size");
  next_base_ = vocab_;
  for (size_t c = 0; c < fab_.size(); ++c) {
    void *p = fab_.alloc(c, pool_bytes(vc_, rows_));
    if (!p) {
      for (void *q : pool_) fab_.release(q);
      throw std::runtime_error("nemochonk vision store: out of device memory for image rows on card " + std::to_string(c));
    }
    pool_.push_back(p);
  }
  try {
    if (fab_.size() > 1)
      for (size_t c = 0; c < fab_.size(); ++c) fab_.ready_for_peer_copies(c, pool_[c]);
  } catch (...) {
    for (size_t c = 0; c < fab_.size(); ++c) fab_.compute(c).wait();
    for (void *p : pool_) fab_.release(p);
    throw;
  }
}

NemoVisionStore::~NemoVisionStore() {
  for (size_t c = 0; c < pool_.size(); ++c) fab_.compute(c).wait();
  for (void *p : pool_) fab_.release(p);
}

int64_t NemoVisionStore::alloc_rows(int tokens) const {
  std::vector<std::pair<int64_t, int>> used;
  for (const auto &kv : by_key_) used.push_back({kv.second.row, kv.second.tokens});
  std::sort(used.begin(), used.end());
  int64_t at = 0;
  for (const auto &u : used) {
    if (u.first - at >= tokens) return at;
    at = std::max(at, u.first + u.second);
  }
  return rows_ - at >= tokens ? at : -1;
}

uint64_t NemoVisionStore::key_of(int64_t id) const {
  if (id < vocab_) return 0;
  auto it = by_base_.upper_bound(id);
  if (it == by_base_.begin()) return 0;
  --it;
  const auto &e = by_key_.at(it->second);
  return id < e.base + e.tokens ? it->second : 0;
}

void NemoVisionStore::release(uint64_t key) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = by_key_.find(key);
  if (it != by_key_.end() && it->second.refs > 0) --it->second.refs;
}

std::vector<void *> NemoVisionStore::rows_of(int64_t row) const {
  std::vector<void *> out;
  const size_t stride = static_cast<size_t>(vc_.out_hidden) * 2;
  for (void *p : pool_) out.push_back(static_cast<char *>(p) + static_cast<size_t>(row) * stride);
  return out;
}

std::shared_ptr<NemoVisionStore::Lease> NemoVisionStore::add(VisionInput &&in, std::string &err, const util::ImageHostMs &host) {
  if (in.gh <= 0 || in.gw <= 0 || in.gh % vc_.merge || in.gw % vc_.merge ||
      in.patches.size() != static_cast<size_t>(in.patches_n()) * static_cast<size_t>(vc_.patch_dim())) {
    err = "nemochonk vision: invalid image grid";
    return nullptr;
  }
  const int tokens = in.tokens(vc_.merge);
  if (in.patches_n() > tower_->max_patches()) {
    err = "the image needs " + std::to_string(in.patches_n()) + " patches, more than the tower's " + std::to_string(tower_->max_patches());
    return nullptr;
  }
  const auto hash0 = Clock::now();
  const uint64_t key = std::max<uint64_t>(
      model::content_hash(std::span<const uint16_t>(in.patches.data(), in.patches.size()), in.gh, in.gw, false), 1);
  util::ImageHostMs spent = host;
  spent.hash_ms = ms_between(hash0, Clock::now());
  std::lock_guard<std::mutex> lk(mu_);
  ++stats_.images;
  stats_.host += spent;
  auto it = by_key_.find(key);
  if (it != by_key_.end()) {
    ++stats_.hits;
  } else {
    if (tokens > rows_) {
      err = "the image needs " + std::to_string(tokens) + " tokens, more than the server's image rows (" + std::to_string(rows_) + ")";
      return nullptr;
    }
    int64_t row = alloc_rows(tokens);
    while (row < 0) {
      auto victim = by_key_.end();
      for (auto e = by_key_.begin(); e != by_key_.end(); ++e)
        if (e->second.refs == 0 && (victim == by_key_.end() || e->second.used < victim->second.used)) victim = e;
      if (victim == by_key_.end()) {
        err = "the server's image rows are all held by running requests; retry later";
        return nullptr;
      }
      by_base_.erase(victim->second.base);
      by_key_.erase(victim);
      ++stats_.evicted;
      row = alloc_rows(tokens);
    }
    if (next_base_ + tokens > INT32_MAX) {
      err = "the server ran out of image token ids (restart it)";
      return nullptr;
    }
    Entry e;
    e.base = next_base_, e.row = row, e.tokens = tokens;
    e.input = std::make_unique<VisionInput>(std::move(in));
    e.host = spent;
    next_base_ += tokens;
    by_base_[e.base] = key;
    it = by_key_.emplace(key, std::move(e)).first;
  }
  Entry &e = it->second;
  ++e.refs;
  e.used = ++tick_;
  auto lease = std::make_shared<Lease>();
  lease->base = e.base, lease->tokens = e.tokens, lease->store = this, lease->key = key;
  return lease;
}

int32_t NemoVisionStore::pad_token(int64_t id) const {
  if (id < vocab_) return static_cast<int32_t>(id);
  return vc_.image_token;
}

void NemoVisionStore::collect_unencoded(const int32_t *tokens, int m) {
  std::lock_guard<std::mutex> lk(mu_);
  for (int i = 0; i < m; ++i) {
    const uint64_t key = key_of(tokens[i]);
    if (!key) continue;
    if (key == in_tower_ || std::find(queue_.begin(), queue_.end(), key) != queue_.end()) continue;
    Entry &e = by_key_.at(key);
    if (e.encoded) continue;
    ++e.refs;
    queue_.push_back(key);
  }
}

bool NemoVisionStore::encode_ahead(const int32_t *tokens, int m) {
  collect_unencoded(tokens, m);
  return !queue_.empty() || in_tower_ != 0 || tower_->encoding();
}

void NemoVisionStore::begin_encode(uint64_t key) {
  const VisionInput *in;
  int64_t row;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const Entry &e = by_key_.at(key);
    in = e.input.get(), row = e.row;
  }
  tower_->encode_begin(*in, rows_of(row), key);
  in_tower_ = key;
}

void NemoVisionStore::encoded(uint64_t key, const EncodeTimes &times) {
  std::lock_guard<std::mutex> lk(mu_);
  Entry &e = by_key_.at(key);
  stats_.encoded++;
  stats_.encode_ms += times.total_ms;
  stats_.build_ms += times.build_ms;
  const int tokens = e.tokens;
  const util::ImageHostMs host = e.host;
  e.encoded = true;
  e.input.reset();
  --e.refs;
  std::fprintf(stderr,
               "vision: encoded 1 image (%d tokens) in %.1f ms%s on %d card%s; oneDNN builds %.1f of it; on the host before: %.1f ms "
               "(fetch %.1f, decode %.1f, resize %.1f, patchify %.1f, hash %.1f)\n",
               tokens, times.total_ms, times.parts > 1 ? " in parts" : "", times.cards, times.cards == 1 ? "" : "s",
               times.build_ms, host.total_ms(), host.fetch_ms, host.decode_ms, host.resize_ms, host.patchify_ms, host.hash_ms);
}

bool NemoVisionStore::run_queue(double budget_ms) {
  const auto t0 = Clock::now();
  for (;;) {
    if (!tower_->encoding()) {
      if (queue_.empty()) break;
      uint64_t key;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (queue_.empty()) break;
        key = queue_.front();
        queue_.erase(queue_.begin());
      }
      begin_encode(key);
    }
    const double left = budget_ms <= 0 ? 0 : budget_ms - ms_between(t0, Clock::now());
    if (budget_ms > 0 && left <= 0) return false;  // the part is spent; the encode waits for the next call
    if (!tower_->encode_advance(left)) return false;  // an encode under way used the part
    auto fin = tower_->take_finished();
    if (fin.size() != 1) throw std::logic_error("nemochonk vision store: unexpected tower completion");
    encoded(in_tower_, fin[0].times);
    in_tower_ = 0;
  }
  return true;
}

bool NemoVisionStore::encode_advance(double budget_ms) {
  if (queue_.empty() && in_tower_ == 0 && !tower_->encoding()) return true;
  return run_queue(budget_ms);
}

void NemoVisionStore::encode_drop() {
  tower_->encode_drop();
  std::lock_guard<std::mutex> lk(mu_);
  for (uint64_t key : queue_) --by_key_.at(key).refs;
  if (in_tower_) --by_key_.at(in_tower_).refs;
  queue_.clear();
  in_tower_ = 0;
}

void NemoVisionStore::prepare(const int32_t *tokens, int m, int32_t *out) {
  if ((!queue_.empty() || in_tower_ != 0 || tower_->encoding()) && !encode_advance(0))
    throw std::logic_error("nemochonk vision store: an encode run whole stopped early");
  collect_unencoded(tokens, m);
  if (!encode_advance(0)) throw std::logic_error("nemochonk vision store: an encode run whole stopped early");
  std::lock_guard<std::mutex> lk(mu_);
  for (int i = 0; i < m; ++i) {
    const int32_t t = tokens[i];
    if (t < vocab_) {
      out[i] = t;
      continue;
    }
    const uint64_t key = key_of(t);
    const Entry *e = key ? &by_key_.at(key) : nullptr;
    out[i] = e && e->encoded ? static_cast<int32_t>(vocab_ + e->row + (t - e->base)) : vc_.image_token;
  }
}

NemoVisionStore::Stats NemoVisionStore::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

}  // namespace xenithium::arch::nemochonk
