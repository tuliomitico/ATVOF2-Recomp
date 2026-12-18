// Per-frame JSONL snapshot of guest RAM (game/camera/vehicles/CRCs) and
// scripted controller input for the oracle run.
#pragma once

#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace oracle {

constexpr uint32_t kEeRamSize = 0x02000000;  // 32 MiB PS2 EE RAM

struct InputSpan {
  uint32_t start_frame;
  uint32_t end_frame;
  uint32_t mask;
};

std::vector<InputSpan> load_inputs(const std::string& path);
uint32_t mask_for_frame(const std::vector<InputSpan>& spans, uint32_t frame);
void dump_frame_jsonl(std::ostream& out, uint32_t frame, uint32_t input_mask,
                      const uint8_t* ram);

}  // namespace oracle
