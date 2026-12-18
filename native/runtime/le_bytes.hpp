// Little-endian load/store helpers shared by guest/IOP memory patchers.
#pragma once

#include <cstdint>
#include <cstring>

namespace atv2::runtime {

inline uint32_t read_le32(const uint8_t* ptr) noexcept {
  uint32_t val = 0u;
  std::memcpy(&val, ptr, sizeof(val));
  return val;
}

inline void write_le32(uint8_t* ptr, uint32_t val) noexcept {
  std::memcpy(ptr, &val, sizeof(val));
}

}  // namespace atv2::runtime
