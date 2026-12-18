// Internal helpers for FastVU1Interpreter: static per-instruction register
// usage / latency decoding used by the dual-issue pair scheduler.
// Included ONLY by vu1_fast.cpp (anonymous namespace, see vu1_fast_math.hpp).
#pragma once

#include <cstdint>

#include "runtime/vu1_fast_math.hpp"

namespace atv2::runtime {
namespace {

struct TempUsage {
  struct VfAccess {
    uint8_t reg = 0;
    uint8_t lanes = 0;
  };
  VfAccess vf_read[2]{};
  VfAccess vf_write{};
  uint8_t vf_read_count = 0;
  uint16_t vi_read = 0;
  uint16_t vi_write = 0;
  uint8_t latency = 0;
  uint8_t vf_latency = 0;
  uint8_t vi_latency = 0;
  uint8_t pipeline = 0;
  bool wait_q = false;
  bool wait_p = false;
  bool delays_next_branch_read = false;
  bool reserved = false;
  bool is_nop = false;
};

void add_vf_read(TempUsage& usage, uint8_t reg, uint8_t lanes) {
  if (lanes == 0u) return;
  for (uint32_t i = 0; i < usage.vf_read_count; ++i) {
    if (usage.vf_read[i].reg == reg) {
      usage.vf_read[i].lanes |= lanes;
      return;
    }
  }
  if (usage.vf_read_count < 2u) {
    usage.vf_read[usage.vf_read_count++] = {reg, lanes};
  }
}

void add_vf_write(TempUsage& usage, uint8_t reg, uint8_t lanes) {
  if (reg == 0u || lanes == 0u) return;
  if (usage.vf_write.reg == 0u)
    usage.vf_write = {reg, lanes};
  else if (usage.vf_write.reg == reg)
    usage.vf_write.lanes |= lanes;
}

uint8_t vf_read_lanes(const TempUsage& usage, uint8_t reg) {
  for (uint32_t i = 0; i < usage.vf_read_count; ++i) {
    if (usage.vf_read[i].reg == reg) return usage.vf_read[i].lanes;
  }
  return 0u;
}

TempUsage decode_upper_usage(uint32_t upper) {
  TempUsage usage{};
  usage.pipeline = 1;
  usage.latency = 4u;

  const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
  const uint8_t dest = vu_dest(upper);
  const uint8_t fs = vu_fs(upper);
  const uint8_t ft = vu_ft(upper);
  const uint8_t fd = vu_fd(upper);

  if (op <= 0x2Fu) {
    add_vf_read(usage, fs, dest);
    add_vf_write(usage, fd, dest);
    if (op <= 0x1Bu)
      add_vf_read(usage, ft, lane_for_component(op & 3u));
    else if (op >= 0x28u)
      add_vf_read(usage, ft, op == 0x2Eu ? 0xEu : dest);
    return usage;
  }

  if (op >= 0x3Cu) {
    const uint8_t special =
        static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu));
    const bool writes_acc =
        special <= 0x0Fu || (special >= 0x18u && special <= 0x1Cu) ||
        special == 0x1Eu || (special >= 0x20u && special <= 0x2Au) ||
        (special >= 0x2Cu && special <= 0x2Eu);
    if (writes_acc) {
      add_vf_read(usage, fs, dest);
      if (special <= 0x1Bu)
        add_vf_read(usage, ft, lane_for_component(special & 3u));
      else if (special >= 0x28u && special <= 0x2Eu)
        add_vf_read(usage, ft, special == 0x2Eu ? 0xEu : dest);
    } else if (special >= 0x10u && special <= 0x17u) {
      add_vf_read(usage, fs, dest);
      add_vf_write(usage, ft, dest);
    } else if (special == 0x1Du) {
      add_vf_read(usage, fs, dest);
      add_vf_write(usage, ft, dest);
    } else if (special == 0x1Fu) {
      add_vf_read(usage, fs, 0xEu);
      add_vf_read(usage, ft, 0x1u);
    } else if (special == 0x2Fu || special == 0x30u) {
      usage.is_nop = true;
    } else {
      usage.reserved = true;
    }
    return usage;
  }

  usage.reserved = true;
  return usage;
}

TempUsage decode_lower_usage(uint32_t lower) {
  TempUsage usage{};
  if (lower == 0u || lower == 0x8000033Cu) {
    usage.is_nop = true;
    return usage;
  }

  const uint8_t op_hi = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
  const uint8_t vf_t = vu_ft(lower);
  const uint8_t vf_s = vu_fs(lower);
  const uint8_t vi_t = vu_vit(lower);
  const uint8_t vi_s = vu_vis(lower);
  const uint8_t vi_d = vu_vid(lower);
  const uint8_t dest = vu_dest(lower);
  auto read_vi = [&](uint8_t reg) {
    if (reg != 0u) usage.vi_read |= static_cast<uint16_t>(1u << reg);
  };
  auto write_vi = [&](uint8_t reg) {
    if (reg != 0u) usage.vi_write |= static_cast<uint16_t>(1u << reg);
  };

  switch (op_hi) {
    case 0x00:
      usage.pipeline = 2;
      usage.latency = 4u;
      read_vi(vi_s);
      add_vf_write(usage, vf_t, dest);
      return usage;
    case 0x01:
      usage.pipeline = 2;
      usage.latency = 1u;
      read_vi(vi_t);
      add_vf_read(usage, vf_s, dest);
      return usage;
    case 0x04:
      usage.pipeline = 2;
      usage.latency = 4u;
      read_vi(vi_s);
      write_vi(vi_t);
      return usage;
    case 0x05:
      usage.pipeline = 2;
      usage.latency = 1u;
      read_vi(vi_s);
      read_vi(vi_t);
      return usage;
    case 0x08:
    case 0x09:
      usage.pipeline = 5;
      usage.latency = 1u;
      usage.delays_next_branch_read = true;
      read_vi(vi_s);
      write_vi(vi_t);
      return usage;
    case 0x10:
    case 0x12:
    case 0x13:
      usage.pipeline = 5;
      usage.latency = 1u;
      write_vi(1u);
      return usage;
    case 0x11:
      usage.pipeline = 1;
      usage.latency = 4u;
      return usage;
    case 0x14:
    case 0x16:
    case 0x17:
      usage.pipeline = 5;
      usage.latency = 1u;
      write_vi(vi_t);
      return usage;
    case 0x15:
      usage.pipeline = 1;
      usage.latency = 4u;
      return usage;
    case 0x18:
    case 0x1A:
    case 0x1B:
      usage.pipeline = 5;
      usage.latency = 1u;
      read_vi(vi_s);
      write_vi(vi_t);
      return usage;
    case 0x1C:
      usage.pipeline = 5;
      usage.latency = 1u;
      write_vi(vi_t);
      return usage;
    case 0x20:
      usage.pipeline = 6;
      return usage;
    case 0x21:
      usage.pipeline = 6;
      usage.latency = 1u;
      write_vi(vi_t);
      return usage;
    case 0x24:
      usage.pipeline = 6;
      read_vi(vi_s);
      return usage;
    case 0x25:
      usage.pipeline = 6;
      usage.latency = 1u;
      read_vi(vi_s);
      write_vi(vi_t);
      return usage;
    case 0x28:
    case 0x29:
      usage.pipeline = 6;
      read_vi(vi_s);
      read_vi(vi_t);
      return usage;
    case 0x2C:
    case 0x2D:
    case 0x2E:
    case 0x2F:
      usage.pipeline = 6;
      read_vi(vi_s);
      return usage;
    case 0x40:
      break;
    default:
      usage.reserved = true;
      return usage;
  }

  const uint8_t direct = static_cast<uint8_t>(lower & 0x3Fu);
  if (direct == 0x30u || direct == 0x31u || direct == 0x34u ||
      direct == 0x35u) {
    usage.pipeline = 5;
    usage.latency = 1u;
    usage.delays_next_branch_read = true;
    read_vi(vi_s);
    read_vi(vi_t);
    write_vi(vi_d);
    return usage;
  }
  if (direct == 0x32u) {
    usage.pipeline = 5;
    usage.latency = 1u;
    usage.delays_next_branch_read = true;
    read_vi(vi_s);
    write_vi(vi_t);
    return usage;
  }
  if (direct < 0x3Cu) {
    usage.reserved = true;
    return usage;
  }

  const uint8_t special =
      static_cast<uint8_t>((lower & 3u) | ((lower >> 4) & 0x7Cu));
  switch (special) {
    case 0x30:
    case 0x31:
      usage.pipeline = 1;
      usage.latency = 4u;
      add_vf_read(usage, vf_s, special == 0x31u ? 0xFu : dest);
      add_vf_write(usage, vf_t, dest);
      break;
    case 0x34:
    case 0x36:
      usage.pipeline = 2;
      usage.latency = 4u;
      usage.vi_latency = 1u;
      usage.delays_next_branch_read = true;
      read_vi(vi_s);
      write_vi(vi_s);
      add_vf_write(usage, vf_t, dest);
      break;
    case 0x35:
    case 0x37:
      usage.pipeline = 2;
      usage.latency = 1u;
      usage.delays_next_branch_read = true;
      read_vi(vi_t);
      write_vi(vi_t);
      add_vf_read(usage, vf_s, dest);
      break;
    case 0x38:
      usage.pipeline = 3;
      usage.latency = 7u;
      add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
      add_vf_read(usage, vf_t, lane_for_component((lower >> 23) & 3u));
      break;
    case 0x39:
      usage.pipeline = 3;
      usage.latency = 7u;
      add_vf_read(usage, vf_t, lane_for_component((lower >> 23) & 3u));
      break;
    case 0x3A:
      usage.pipeline = 3;
      usage.latency = 13u;
      add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
      add_vf_read(usage, vf_t, lane_for_component((lower >> 23) & 3u));
      break;
    case 0x3B:
      usage.pipeline = 3;
      usage.wait_q = true;
      break;
    case 0x3C:
      usage.pipeline = 5;
      usage.latency = 1u;
      usage.delays_next_branch_read = true;
      add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
      write_vi(vi_t);
      break;
    case 0x3D:
      usage.pipeline = 1;
      usage.latency = 4u;
      read_vi(vi_s);
      add_vf_write(usage, vf_t, dest);
      break;
    case 0x3E:
      usage.pipeline = 2;
      usage.latency = 4u;
      read_vi(vi_s);
      write_vi(vi_t);
      break;
    case 0x3F:
      usage.pipeline = 2;
      usage.latency = 1u;
      read_vi(vi_s);
      read_vi(vi_t);
      break;
    case 0x40:
    case 0x41:
      usage.pipeline = 1;
      usage.latency = 4u;
      add_vf_write(usage, vf_t, dest);
      break;
    case 0x42:
    case 0x43:
      usage.pipeline = 5;
      usage.latency = 1u;
      add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
      break;
    case 0x64:
      usage.pipeline = 1;
      usage.latency = 4u;
      add_vf_write(usage, vf_t, dest);
      break;
    case 0x68:
    case 0x69:
      usage.pipeline = 5;
      usage.latency = 1u;
      write_vi(vi_t);
      break;
    case 0x6C:
      usage.pipeline = 7;
      usage.latency = 2u;
      read_vi(vi_s);
      break;
    case 0x70:
    case 0x71:
    case 0x72:
    case 0x73:
    case 0x74:
    case 0x75:
    case 0x76:
    case 0x78:
    case 0x79:
    case 0x7A:
    case 0x7C:
    case 0x7D:
    case 0x7E:
      usage.pipeline = 4;
      switch (special) {
        case 0x70:
          usage.latency = 11u;
          break;
        case 0x71:
        case 0x72:
        case 0x79:
          usage.latency = 18u;
          break;
        case 0x73:
          usage.latency = 24u;
          break;
        case 0x74:
        case 0x75:
        case 0x7D:
          usage.latency = 54u;
          break;
        case 0x76:
        case 0x78:
        case 0x7A:
          usage.latency = 12u;
          break;
        case 0x7C:
          usage.latency = 29u;
          break;
        case 0x7E:
          usage.latency = 44u;
          break;
        default:
          break;
      }
      if (special >= 0x70u && special <= 0x73u)
        add_vf_read(usage, vf_s, 0xEu);
      else if (special == 0x74u)
        add_vf_read(usage, vf_s, 0xCu);
      else if (special == 0x75u)
        add_vf_read(usage, vf_s, 0xAu);
      else if (special == 0x76u)
        add_vf_read(usage, vf_s, 0xFu);
      else
        add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
      break;
    case 0x7B:
      usage.pipeline = 4;
      usage.wait_p = true;
      break;
    default:
      usage.reserved = true;
      break;
  }
  return usage;
}

}  // namespace
}  // namespace atv2::runtime
