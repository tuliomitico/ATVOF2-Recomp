#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>

namespace ps2_cd {

// Uppercases, flattens separators and strips ";version" so host paths and
// ISO9660 identifiers compare equal. Example: "snd\\a.bin;1" -> "SND/A.BIN".
std::string normalizeRelPath(std::string_view raw);

// Builds the relative-path -> LBN table that ps2xIOP's IopCdvd serves for a
// host directory (virtual ISO layout).
bool buildIopVirtualIsoLbnMap(
    const std::filesystem::path& cdRoot,
    std::unordered_map<std::string, uint32_t>& outRelToLbn);

// Builds the relative-path -> LBN table from a real ISO9660 image directory tree.
bool buildIso9660LbnMap(
    const std::filesystem::path& isoPath,
    std::unordered_map<std::string, uint32_t>& outRelToLbn);

// Resolves the shared EE/IOP LBN for a file under cdRoot (preferring cdImage's
// ISO9660 tree, falling back to the IOP virtual ISO layout). Cached per
// (cdRoot, cdImage) pair and thread-safe across all stub TUs.
bool resolveSharedCdLbn(const std::filesystem::path& cdRoot,
                        const std::filesystem::path& cdImage,
                        const std::filesystem::path& hostPath,
                        std::string_view fallbackKey, uint32_t& outLbn);

}  // namespace ps2_cd
