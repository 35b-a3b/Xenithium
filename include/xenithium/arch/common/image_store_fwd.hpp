// Xenithium · the image store by name, for headers that only hold a pointer to one (image_store.hpp has the store).
// An arch with its own tower names its store beside that tower (`using XStore = ImageStore<XTower>;`).
#pragma once

namespace xenithium::arch {

template <class Tower>
class ImageStore;

class VisionTower;
using VisionStore = ImageStore<VisionTower>;  // the Qwen3-VL-family tower's (common/vision.hpp)

}  // namespace xenithium::arch
