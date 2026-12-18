#include "oracle_frame_dump.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace oracle {

namespace {

constexpr uint32_t kElfEntryInsnAddr = 0x00100008;
constexpr uint32_t kExpectedEntryWord = 0x70000c28;
constexpr uint32_t kAddrGamePtr = 0x00404818;
constexpr uint32_t kAddrGameRunning = 0x00488f30;
constexpr uint32_t kAddrTimerTickCount = 0x00488f38;
constexpr uint32_t kAddrImpurePtr = 0x004124b8;
constexpr uint32_t kDataBssStart = 0x00404800;
constexpr uint32_t kDataBssEnd = 0x00525900;

inline bool valid_ee_ptr(uint32_t addr, uint32_t size = 4) {
  return addr >= 0x00100000U && (addr & 3U) == 0 && (addr + size) <= kEeRamSize;
}

inline uint32_t read_u32(const uint8_t* ram, uint32_t addr) {
  if (addr + 4 > kEeRamSize) return 0;
  uint32_t v = 0;
  std::memcpy(&v, ram + addr, 4);
  return v;
}

inline uint64_t read_u64(const uint8_t* ram, uint32_t addr) {
  if (addr + 8 > kEeRamSize) return 0;
  uint64_t v = 0;
  std::memcpy(&v, ram + addr, 8);
  return v;
}

inline float read_f32(const uint8_t* ram, uint32_t addr) {
  if (addr + 4 > kEeRamSize) return 0.0f;
  float v = 0.0f;
  std::memcpy(&v, ram + addr, 4);
  return v;
}

uint32_t crc32_range(const uint8_t* data, size_t len) {
  uint32_t crc = 0xffffffffU;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc >> 1) ^ (0xedb88320U & static_cast<uint32_t>(
                                            -static_cast<int32_t>(crc & 1U)));
    }
  }
  return ~crc;
}

std::string fmt_f32(float v) {
  char buf[64];
  if (!(v == v)) return "null";
  std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(v));
  return std::string(buf);
}

std::string fmt_hex32(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", v);
  return std::string(buf);
}

std::string fmt_hex64(uint64_t v) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "0x%016llx",
                static_cast<unsigned long long>(v));
  return std::string(buf);
}

void dump_vehicle_json(std::ostream& out, const uint8_t* ram, uint32_t veh_ptr,
                       int slot) {
  if (!valid_ee_ptr(veh_ptr, 0xa00)) {
    out << "null";
    return;
  }
  uint32_t info_ptr = read_u32(ram, veh_ptr + 0x30);
  uint64_t state_flags =
      valid_ee_ptr(info_ptr, 0x10) ? read_u64(ram, info_ptr + 0x8) : 0;
  uint32_t rb_ptr = read_u32(ram, veh_ptr + 0x150);
  uint32_t xform_ptr =
      valid_ee_ptr(rb_ptr, 0x280) ? read_u32(ram, rb_ptr + 0x264) : 0;

  float x = valid_ee_ptr(xform_ptr, 0x100) ? read_f32(ram, xform_ptr + 0xf0)
                                           : read_f32(ram, veh_ptr + 0x720);
  float y = valid_ee_ptr(xform_ptr, 0x100) ? read_f32(ram, xform_ptr + 0xf4)
                                           : read_f32(ram, veh_ptr + 0x724);
  float z = valid_ee_ptr(xform_ptr, 0x100) ? read_f32(ram, xform_ptr + 0xf8)
                                           : read_f32(ram, veh_ptr + 0x728);
  float vx = read_f32(ram, veh_ptr + 0x740);
  float vy = read_f32(ram, veh_ptr + 0x744);
  float vz = read_f32(ram, veh_ptr + 0x748);
  float speed = read_f32(ram, veh_ptr + 0x9e0);
  uint32_t wreck_state = read_u32(ram, veh_ptr + 0x7f0);
  uint32_t race_flag = read_u32(ram, veh_ptr + 0x854);
  uint32_t airborne = read_u32(ram, veh_ptr + 0x908);

  uint32_t rider_ptr = read_u32(ram, veh_ptr + 0x884);
  uint32_t stunt_anim = 0xff;
  uint32_t sec_anim = 0xff;
  float stunt_time = 0.0f;
  uint32_t ragdoll = 0;
  if (valid_ee_ptr(rider_ptr, 0x500)) {
    stunt_anim = read_u32(ram, rider_ptr + 0x4e4);
    sec_anim = read_u32(ram, rider_ptr + 0x40c);
    stunt_time = read_f32(ram, rider_ptr + 0x3fc);
    uint32_t wrecker_ptr = read_u32(ram, rider_ptr + 0x24c);
    if (valid_ee_ptr(wrecker_ptr, 0xe0)) {
      ragdoll = read_u32(ram, wrecker_ptr + 0xd0);
    }
  }

  out << "{"
      << "\"slot\":" << slot << ",\"ptr\":\"" << fmt_hex32(veh_ptr) << "\""
      << ",\"x\":" << fmt_f32(x) << ",\"y\":" << fmt_f32(y)
      << ",\"z\":" << fmt_f32(z) << ",\"vx\":" << fmt_f32(vx)
      << ",\"vy\":" << fmt_f32(vy) << ",\"vz\":" << fmt_f32(vz)
      << ",\"speed\":" << fmt_f32(speed) << ",\"state_flags\":\""
      << fmt_hex64(state_flags) << "\""
      << ",\"race_flag\":" << race_flag
      << ",\"wreck_state_hp_equiv\":" << wreck_state
      << ",\"ragdoll\":" << ragdoll << ",\"airborne\":" << airborne
      << ",\"anim\":{\"stunt_id\":" << stunt_anim
      << ",\"secondary_id\":" << sec_anim
      << ",\"stunt_time\":" << fmt_f32(stunt_time) << "}"
      << "}";
}

}  // namespace

std::vector<InputSpan> load_inputs(const std::string& path) {
  std::vector<InputSpan> spans;
  if (path.empty()) return spans;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    auto hash_pos = line.find('#');
    if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);
    std::istringstream iss(line);
    uint32_t s = 0, e = 0;
    std::string mask_str;
    if (iss >> s >> e >> mask_str) {
      uint32_t m =
          static_cast<uint32_t>(std::strtoul(mask_str.c_str(), nullptr, 0));
      spans.push_back({s, e, m});
    }
  }
  return spans;
}

uint32_t mask_for_frame(const std::vector<InputSpan>& spans, uint32_t frame) {
  uint32_t mask = 0;
  for (const auto& sp : spans) {
    if (frame >= sp.start_frame && frame <= sp.end_frame) {
      mask |= sp.mask;
    }
  }
  return mask;
}

void dump_frame_jsonl(std::ostream& out, uint32_t frame, uint32_t input_mask,
                      const uint8_t* ram) {
  bool elf_loaded = (read_u32(ram, kElfEntryInsnAddr) == kExpectedEntryWord);
  uint32_t timer_ticks = read_u32(ram, kAddrTimerTickCount);
  uint32_t game_running = read_u32(ram, kAddrGameRunning);
  uint32_t game_ptr = read_u32(ram, kAddrGamePtr);
  uint32_t impure_ptr = read_u32(ram, kAddrImpurePtr);
  uint64_t rng_state =
      valid_ee_ptr(impure_ptr, 0xb0) ? read_u64(ram, impure_ptr + 0xa8) : 0;

  uint32_t paused = 0;
  float frame_dt = 0.0f;
  uint32_t event_ptr = 0;
  uint32_t racers_ptr = 0;
  int32_t racer_count = 0;
  uint32_t cam_ptr = 0;

  if (valid_ee_ptr(game_ptr, 0x300)) {
    paused = read_u32(ram, game_ptr + 0x120);
    frame_dt = read_f32(ram, game_ptr + 0x258);
    event_ptr = read_u32(ram, game_ptr + 0x29c);
  }
  if (valid_ee_ptr(event_ptr, 0xd0)) {
    racers_ptr = read_u32(ram, event_ptr + 0x40);
    uint32_t cam_mgr = read_u32(ram, event_ptr + 0xc0);
    if (valid_ee_ptr(cam_mgr, 0x2c0)) {
      uint32_t cam_ctrl = read_u32(ram, cam_mgr + 0x2b0);
      if (valid_ee_ptr(cam_ctrl, 0x70)) {
        cam_ptr = read_u32(ram, cam_ctrl + 0x60);
      }
    }
  }

  uint32_t veh_arr_ptr = 0;
  if (valid_ee_ptr(racers_ptr, 0xb0)) {
    veh_arr_ptr = read_u32(ram, racers_ptr + 0x34);
    racer_count = static_cast<int32_t>(read_u32(ram, racers_ptr + 0x88));
    if (racer_count < 0 || racer_count > 16) racer_count = 0;
  }

  uint32_t bss_crc =
      crc32_range(ram + kDataBssStart, kDataBssEnd - kDataBssStart);
  uint32_t ram_crc = crc32_range(ram, kEeRamSize);

  out << "{"
      << "\"frame\":" << frame
      << ",\"elf_loaded\":" << (elf_loaded ? "true" : "false")
      << ",\"input_mask\":\"" << fmt_hex32(input_mask) << "\""
      << ",\"timer_ticks\":" << timer_ticks << ",\"rng_state\":\""
      << fmt_hex64(rng_state) << "\""
      << ",\"game\":{\"ptr\":\"" << fmt_hex32(game_ptr) << "\""
      << ",\"running\":" << game_running << ",\"paused\":" << paused
      << ",\"frame_dt\":" << fmt_f32(frame_dt) << ",\"event_ptr\":\""
      << fmt_hex32(event_ptr) << "\""
      << ",\"racers_ptr\":\"" << fmt_hex32(racers_ptr) << "\""
      << ",\"racer_count\":" << racer_count << "}";

  if (valid_ee_ptr(cam_ptr, 0x260)) {
    out << ",\"camera\":{\"ptr\":\"" << fmt_hex32(cam_ptr) << "\""
        << ",\"x\":" << fmt_f32(read_f32(ram, cam_ptr + 0x180))
        << ",\"y\":" << fmt_f32(read_f32(ram, cam_ptr + 0x184))
        << ",\"z\":" << fmt_f32(read_f32(ram, cam_ptr + 0x188))
        << ",\"speed\":" << fmt_f32(read_f32(ram, cam_ptr + 0x250)) << "}";
  } else {
    out << ",\"camera\":null";
  }

  out << ",\"player\":";
  if (racer_count >= 1 && valid_ee_ptr(veh_arr_ptr, 4)) {
    dump_vehicle_json(out, ram, read_u32(ram, veh_arr_ptr), 0);
  } else {
    out << "null";
  }

  out << ",\"opponents\":[";
  bool first_opp = true;
  if (racer_count > 1 &&
      valid_ee_ptr(veh_arr_ptr, static_cast<uint32_t>(racer_count * 4))) {
    for (int i = 1; i < racer_count; ++i) {
      if (!first_opp) out << ",";
      first_opp = false;
      dump_vehicle_json(
          out, ram, read_u32(ram, veh_arr_ptr + static_cast<uint32_t>(i * 4)),
          i);
    }
  }
  out << "]"
      << ",\"data_bss_crc32\":\"" << fmt_hex32(bss_crc) << "\""
      << ",\"ram_crc32\":\"" << fmt_hex32(ram_crc) << "\""
      << "}\n";
}

}  // namespace oracle
