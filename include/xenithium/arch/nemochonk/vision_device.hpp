// Xenithium · NemoChonk Pixtral vision tower and image-row store on the cards.
// The tower shards whole transformer layers over the fabric (card weights ~1/TP) and encodes one image
// at a time; encode_advance runs it in budgeted stages between other requests' steps. The store keeps
// the projected rows on every card, hands out virtual ids and maps prompt ids for the model gather.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::arch::nemochonk {

using kBf16 = kernels::vit_bf16;

struct EncodeTimes {
  double total_ms = 0;
  int cards = 0;
  int parts = 0;
  double exchange_ms = 0;
  double gather_ms = 0;
  double build_ms = 0;
};

class NemoVisionTower {
 public:
  NemoVisionTower(Fabric &fab, const model::Checkpoint &ck, const VisionConfig &vc, int max_patches);
  NemoVisionTower(const NemoVisionTower &) = delete;
  NemoVisionTower &operator=(const NemoVisionTower &) = delete;
  ~NemoVisionTower();

  static size_t bytes_on(const VisionConfig &vc, int max_patches, int cards, int c);
  size_t bytes(int c) const { return bytes_on(vc_, max_patches_, static_cast<int>(fab_.size()), c); }
  int max_patches() const { return max_patches_; }
  const VisionConfig &config() const { return vc_; }
  int out_dim() const { return vc_.out_hidden; }

  void encode_begin(const VisionInput &in, const std::vector<void *> &dst, uint64_t tag);
  [[nodiscard]] bool encode_advance(double budget_ms);
  struct Finished {
    uint64_t tag = 0;
    EncodeTimes times{};
  };
  [[nodiscard]] std::vector<Finished> take_finished();
  void encode_drop();
  [[nodiscard]] bool encoding() const { return job_ != nullptr; }

 private:
  struct Card;
  struct Job;
  void load_weights(const model::Checkpoint &ck);
  void alloc_scratch();
  void prepare_linears();
  void *device_alloc(int c, size_t bytes);
  void wait(int c) const;
  void wait_all() const;
  void transfer(int from, int to, int src_idx, Job &j, double &exchange_ms);
  void run_unit(Job &j);

  Fabric &fab_;
  VisionConfig vc_;
  int max_patches_ = 0;
  std::vector<std::unique_ptr<Card>> cards_;
  std::vector<void *> owned_;
  std::unique_ptr<Job> job_;
  std::vector<Finished> finished_;
};

class NemoVisionStore {
 public:
  NemoVisionStore(Fabric &fab, std::unique_ptr<NemoVisionTower> tower, const VisionConfig &vc, int64_t vocab, int64_t rows);
  NemoVisionStore(const NemoVisionStore &) = delete;
  NemoVisionStore &operator=(const NemoVisionStore &) = delete;
  ~NemoVisionStore();

  static size_t pool_bytes(const VisionConfig &vc, int64_t rows) {
    return static_cast<size_t>(rows) * static_cast<size_t>(vc.out_hidden) * 2 + 4096;
  }

  struct Lease {
    int64_t base = 0;
    int tokens = 0;
    NemoVisionStore *store = nullptr;
    uint64_t key = 0;
    ~Lease();
  };

  // Any thread. The image under its content hash; nullptr + err when the pool cannot hold it now.
  std::shared_ptr<Lease> add(VisionInput &&in, std::string &err, const util::ImageHostMs &host = {});
  // Engine thread: encodes the images tokens[0, m) name ahead of prefill in parts, then prepare maps the ids.
  bool encode_ahead(const int32_t *tokens, int m);
  [[nodiscard]] bool encode_advance(double budget_ms);
  void encode_drop();
  void prepare(const int32_t *tokens, int m, int32_t *out);
  // The token an id-based input reads at an image position: the image marker for virtual ids, the id itself otherwise.
  int32_t pad_token(int64_t id) const;
  int32_t image_token() const { return vc_.image_token; }
  int64_t vocab() const { return vocab_; }
  const void *pool(int c) const { return pool_.at(static_cast<size_t>(c)); }
  int cards() const { return static_cast<int>(pool_.size()); }
  int64_t rows() const { return rows_; }
  const VisionConfig &config() const { return vc_; }
  int64_t max_pixels = 0;

  struct Stats {
    uint64_t images = 0, encoded = 0, hits = 0, evicted = 0;
    double encode_ms = 0, build_ms = 0;
    util::ImageHostMs host{};
  };
  Stats stats() const;

 private:
  struct Entry {
    int64_t base = 0, row = -1;
    int tokens = 0;
    int refs = 0;
    bool encoded = false;
    uint64_t used = 0;
    std::unique_ptr<VisionInput> input;
    util::ImageHostMs host{};
  };
  int64_t alloc_rows(int tokens) const;
  uint64_t key_of(int64_t id) const;  // mu_ held; 0 = none
  void collect_unencoded(const int32_t *tokens, int m);
  void release(uint64_t key);
  std::vector<void *> rows_of(int64_t row) const;
  void begin_encode(uint64_t key);
  void encoded(uint64_t key, const EncodeTimes &times);
  bool run_queue(double budget_ms);

  Fabric &fab_;
  std::unique_ptr<NemoVisionTower> tower_;
  VisionConfig vc_;
  int64_t vocab_ = 0, rows_ = 0;
  std::vector<void *> pool_;
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, Entry> by_key_;
  std::map<int64_t, uint64_t> by_base_;
  int64_t next_base_ = 0;
  uint64_t tick_ = 0;
  Stats stats_;
  std::vector<uint64_t> queue_;  // queued encodes, each holding a reference
  uint64_t in_tower_ = 0;        // under way in the tower, holding a reference
};

}  // namespace xenithium::arch::nemochonk
