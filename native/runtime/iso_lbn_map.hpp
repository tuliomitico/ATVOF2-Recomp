#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>

namespace atv2::runtime {

// Uppercases, flattens separators and strips ";version" so host paths and
// ISO9660 identifiers compare equal. Example: "snd\\a.bin;1" -> "SND/A.BIN".
std::string normalize_rel_path(std::string_view raw);

// Builds the relative-path -> LBN table ps2xIOP's IopCdvd would serve for a
// host directory (virtual ISO layout).
bool build_iop_virtual_iso_lbn_map(
    const std::filesystem::path& cd_root,
    std::unordered_map<std::string, uint32_t>& out_rel_to_lbn);

// Same table read from a real ISO9660 image's directory tree.
bool build_iso9660_lbn_map(
    const std::filesystem::path& iso_path,
    std::unordered_map<std::string, uint32_t>& out_rel_to_lbn);

}  // namespace atv2::runtime
