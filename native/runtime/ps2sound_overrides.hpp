#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>

class PS2Runtime;

namespace atv2::runtime {

// Installs play-mode overrides for ATV2's PS2SOUND.IRX audio pipeline without
// modifying third_party/PS2Recomp:
//   1. Patches PS2SOUND.IRX's 13 WaitEventFlag(gEventFlag, 0, 0, &res) call
//      sites in IOP RAM to `addiu $v0, $zero, -423` (KE_EVF_ILPAT), matching
//      Sony's IOPRP255 THREADMAN so ps2xIOP does not permanently deadlock
//      SoundEntry/StreamEntry threads on bits == 0.
//   2. Wraps ATV2's EE PS2SOUND RPC senders (0x002F0150 Normal, 0x002F01F0
//      Batch) to translate EE CD.cpp pseudo-LBNs (0x00100000+) into the LBN
//      space read by ps2xIOP's IopCdvd (virtual ISO from cdRoot, or real
//      ISO9660 LSNs when cdImage is configured) for LoadSoundCD (RPC 0x05)
//      and batched LoadStreamCD (cmd 0x07).
void install_ps2sound_overrides(PS2Runtime& runtime);

// Exposed for deterministic unit/smoke testing.
bool build_iop_virtual_iso_lbn_map(const std::filesystem::path& cd_root,
                                   std::unordered_map<std::string, uint32_t>& out_rel_to_lbn);
bool build_iso9660_lbn_map(const std::filesystem::path& iso_path,
                           std::unordered_map<std::string, uint32_t>& out_rel_to_lbn);
uint32_t patch_ps2sound_wait_event_in_ram(uint8_t* iop_ram, size_t iop_ram_size, uint32_t* out_base = nullptr);

}  // namespace atv2::runtime
