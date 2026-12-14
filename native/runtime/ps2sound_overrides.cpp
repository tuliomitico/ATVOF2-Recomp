#include "runtime/ps2sound_overrides.hpp"

#include "Stubs/CD.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace atv2::runtime {
namespace {

constexpr uint32_t kAddrPs2SoundNormalRpc = 0x002F0150u;
constexpr uint32_t kAddrPs2SoundBatchRpc = 0x002F01F0u;
constexpr uint32_t kAddrSceSifLoadModuleBuffer = 0x00361720u;
constexpr uint32_t kAddrSceSifLoadModule = 0x00361D30u;

constexpr uint32_t kRpcIdLoadSoundCd = 5u;
constexpr uint32_t kBatchCmdLoadStreamCd = 7u;
constexpr uint32_t kBatchEntryStride = 0x114u;
constexpr uint32_t kMaxBatchEntries = 64u;
constexpr uint32_t kBatchBuf1Offset = 0x0E40u;
constexpr uint32_t kBatchBuf2Offset = 0x5380u;

constexpr uint32_t kSectorSize = 2048u;
constexpr uint32_t kIopRamSize = 2u * 1024u * 1024u;
constexpr uint32_t kFirstDirectoryLsn = 20u;

// Verified against extracted/disc/MODULES/PS2SOUND.IRX (.text/.data):
//   - "sound_driver\0" at base + 0xBCAC
//   - "PS2SOUND : NumSectors %d" at base + 0xBCCC
//   - WaitEventFlag import stub at base + 0xBB6C
//   - All 13 WaitEventFlag(gEventFlag, 0, 0, &res) call sites below.
constexpr uint32_t kPs2SoundMarkerDriverOff = 0xBCACu;
constexpr uint32_t kPs2SoundMarkerSectorsOff = 0xBCCCu;
constexpr uint32_t kPs2SoundWaitEventStubOff = 0xBB6Cu;
constexpr std::string_view kPs2SoundMarkerDriver = "sound_driver";
constexpr std::string_view kPs2SoundMarkerSectors = "PS2SOUND : NumSectors %d";

constexpr uint32_t kMipsMoveA1Zero = 0x00002821u;       // addu $a1, $zero, $zero
constexpr uint32_t kMipsMoveA2Zero = 0x00003021u;       // addu $a2, $zero, $zero
constexpr uint32_t kMipsReturnKeEvfIlpat = 0x2402FE59u; // addiu $v0, $zero, -423 (KE_EVF_ILPAT)

constexpr std::array<uint32_t, 13> kPs2SoundWaitEventCallOffsets = {
    0x0868u, 0x0A0Cu, 0x0B68u,  // StreamEntry
    0x1328u, 0x1398u, 0x14ACu,  // PrivateStopVoice
    0x6E98u,                    // StopAllVoices
    0x9DE4u, 0x9E54u, 0x9ED4u,  // PlayStream
    0xA620u, 0xA690u, 0xA710u,  // PlaySound
};

struct VirtualIsoNode {
    std::filesystem::path host_path;
    std::string identifier;
    size_t parent = 0u;
    bool directory = false;
    uint32_t lsn = 0u;
    uint32_t size = 0u;
    uint32_t sectors = 0u;
    std::vector<size_t> children;
};

std::mutex g_ps2sound_mutex;
PS2Runtime::RecompiledFunction g_orig_normal_rpc = nullptr;
PS2Runtime::RecompiledFunction g_orig_batch_rpc = nullptr;
PS2Runtime::RecompiledFunction g_orig_load_module = nullptr;
PS2Runtime::RecompiledFunction g_orig_load_module_buffer = nullptr;

uint32_t g_patched_ps2sound_base = 0u;
std::filesystem::path g_cached_cd_root;
std::filesystem::path g_cached_cd_image;
bool g_iop_lbn_map_built = false;
std::unordered_map<std::string, uint32_t> g_rel_path_to_iop_lbn;

uint32_t read_le32(const uint8_t* ptr) noexcept {
    uint32_t val = 0u;
    std::memcpy(&val, ptr, sizeof(val));
    return val;
}

void write_le32(uint8_t* ptr, uint32_t val) noexcept {
    std::memcpy(ptr, &val, sizeof(val));
}

bool read_guest_u32(const uint8_t* rdram, uint32_t addr, uint32_t& out) noexcept {
    const uint32_t phys = addr & PS2_RAM_MASK;
    if (!rdram || phys + 4u > PS2_RAM_SIZE) {
        return false;
    }
    out = read_le32(rdram + phys);
    return true;
}

bool write_guest_u32(uint8_t* rdram, uint32_t addr, uint32_t val) noexcept {
    const uint32_t phys = addr & PS2_RAM_MASK;
    if (!rdram || phys + 4u > PS2_RAM_SIZE) {
        return false;
    }
    write_le32(rdram + phys, val);
    return true;
}

bool read_guest_u8(const uint8_t* rdram, uint32_t addr, uint8_t& out) noexcept {
    const uint32_t phys = addr & PS2_RAM_MASK;
    if (!rdram || phys >= PS2_RAM_SIZE) {
        return false;
    }
    out = rdram[phys];
    return true;
}

uint32_t align_sectors(uint64_t bytes) noexcept {
    return static_cast<uint32_t>((bytes + kSectorSize - 1u) / kSectorSize);
}

// Mirrors third_party/PS2Recomp/ps2xIOP/src/emulator/imports/iop_cdvd.cpp:isoName()
std::string iso_name(const std::filesystem::path& path, bool directory) {
    std::string name = path.filename().string();
    for (char& ch : name) {
        const unsigned char byte = static_cast<unsigned char>(ch);
        ch = byte < 0x80u ? static_cast<char>(std::toupper(byte)) : '_';
    }
    if (name.size() > 200u) {
        name.resize(200u);
    }
    if (!directory && name.find(';') == std::string::npos) {
        name += ";1";
    }
    return name;
}

size_t directory_record_size(size_t identifier_size) noexcept {
    const size_t unpadded = 33u + identifier_size;
    return unpadded + (unpadded & 1u);
}

uint32_t directory_bytes_for(const std::vector<size_t>& identifier_sizes) {
    uint64_t cursor = 0u;
    for (const size_t identifier_size : identifier_sizes) {
        const uint64_t record_size = directory_record_size(identifier_size);
        const uint64_t sector_offset = cursor % kSectorSize;
        if (sector_offset + record_size > kSectorSize) {
            cursor += kSectorSize - sector_offset;
        }
        cursor += record_size;
    }
    return static_cast<uint32_t>(std::max<uint64_t>(kSectorSize, static_cast<uint64_t>(align_sectors(cursor)) * kSectorSize));
}

std::string normalize_rel_path(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
        if (ch == '\\') {
            ch = '/';
        }
        if (ch == '/' && (out.empty() || out.back() == '/')) {
            continue;
        }
        const unsigned char byte = static_cast<unsigned char>(ch);
        out.push_back(byte < 0x80u ? static_cast<char>(std::toupper(byte)) : '_');
    }
    while (!out.empty() && out.back() == '/') {
        out.pop_back();
    }
    const size_t semi = out.rfind(';');
    if (semi != std::string::npos && semi + 1u < out.size() &&
        std::all_of(out.begin() + static_cast<std::ptrdiff_t>(semi + 1u), out.end(),
                    [](unsigned char c) { return std::isdigit(c) != 0; })) {
        out.resize(semi);
    }
    return out;
}

bool add_virtual_directory(std::vector<VirtualIsoNode>& nodes,
                           size_t parent,
                           const std::filesystem::path& dir_path) {
    std::error_code ec;
    std::vector<std::filesystem::directory_entry> entries;
    for (std::filesystem::directory_iterator it(dir_path, std::filesystem::directory_options::skip_permission_denied, ec), end;
         !ec && it != end;
         it.increment(ec)) {
        const auto& entry = *it;
        if (entry.is_symlink(ec)) {
            ec.clear();
            continue;
        }
        ec.clear();
        if (entry.is_directory(ec) || entry.is_regular_file(ec)) {
            entries.push_back(entry);
        }
        ec.clear();
    }

    std::sort(entries.begin(), entries.end(),
              [](const auto& lhs, const auto& rhs) {
                  return iso_name(lhs.path(), lhs.is_directory()) < iso_name(rhs.path(), rhs.is_directory());
              });

    for (const auto& entry : entries) {
        ec.clear();
        const bool is_dir = entry.is_directory(ec);
        if (ec) {
            continue;
        }
        VirtualIsoNode node{};
        node.host_path = entry.path();
        node.identifier = iso_name(entry.path(), is_dir);
        node.parent = parent;
        node.directory = is_dir;
        if (!is_dir) {
            const uint64_t fsize = entry.file_size(ec);
            if (ec) {
                continue;
            }
            node.size = static_cast<uint32_t>(std::min<uint64_t>(fsize, 0xFFFFFFFFu));
        }
        const size_t idx = nodes.size();
        nodes.push_back(std::move(node));
        nodes[parent].children.push_back(idx);
        if (is_dir && !add_virtual_directory(nodes, idx, entry.path())) {
            return false;
        }
    }
    return true;
}

void walk_iso9660_dir(std::ifstream& iso,
                      uint32_t dir_lsn,
                      uint32_t dir_size,
                      const std::string& prefix,
                      std::unordered_map<std::string, uint32_t>& out_rel_to_lbn) {
    if (dir_size == 0u || dir_size > 16u * 1024u * 1024u) {
        return;
    }
    std::vector<uint8_t> buf(dir_size, 0u);
    iso.seekg(static_cast<std::streamoff>(static_cast<uint64_t>(dir_lsn) * kSectorSize), std::ios::beg);
    if (!iso.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(dir_size))) {
        return;
    }

    size_t pos = 0u;
    while (pos < buf.size()) {
        const uint8_t rec_len = buf[pos];
        if (rec_len == 0u) {
            const size_t next_sector = ((pos / kSectorSize) + 1u) * kSectorSize;
            if (next_sector <= pos || next_sector >= buf.size()) {
                break;
            }
            pos = next_sector;
            continue;
        }
        if (rec_len < 34u || pos + rec_len > buf.size()) {
            break;
        }
        const uint32_t extent_lsn = read_le32(buf.data() + pos + 2u);
        const uint32_t data_len = read_le32(buf.data() + pos + 10u);
        const uint8_t flags = buf[pos + 25u];
        const uint8_t id_len = buf[pos + 32u];
        if (33u + id_len <= rec_len && id_len > 0u) {
            const bool is_special = (id_len == 1u && (buf[pos + 33u] == 0u || buf[pos + 33u] == 1u));
            if (!is_special) {
                std::string name(reinterpret_cast<const char*>(buf.data() + pos + 33u), id_len);
                const std::string norm_name = normalize_rel_path(name);
                const std::string full_rel = prefix.empty() ? norm_name : (prefix + "/" + norm_name);
                if ((flags & 0x02u) != 0u) {
                    walk_iso9660_dir(iso, extent_lsn, data_len, full_rel, out_rel_to_lbn);
                } else if (!full_rel.empty()) {
                    out_rel_to_lbn[full_rel] = extent_lsn;
                }
            }
        }
        pos += rec_len;
    }
}

void ensure_iop_lbn_map_locked() {
    const PS2Runtime::IoPaths io_paths = PS2Runtime::getIoPaths();
    if (g_iop_lbn_map_built &&
        g_cached_cd_root == io_paths.cdRoot &&
        g_cached_cd_image == io_paths.cdImage) {
        return;
    }
    g_cached_cd_root = io_paths.cdRoot;
    g_cached_cd_image = io_paths.cdImage;
    g_rel_path_to_iop_lbn.clear();
    g_iop_lbn_map_built = true;

    if (!io_paths.cdImage.empty() && build_iso9660_lbn_map(io_paths.cdImage, g_rel_path_to_iop_lbn)) {
        return;
    }
    if (!io_paths.cdRoot.empty()) {
        (void)build_iop_virtual_iso_lbn_map(io_paths.cdRoot, g_rel_path_to_iop_lbn);
    }
}

bool translate_ee_lbn_to_iop(uint32_t ee_lbn, uint32_t& out_iop_lbn) {
    const ps2_stubs::CdDebugSnapshot snap = ps2_stubs::getCdDebugSnapshot();
    const ps2_stubs::CdDebugFileEntry* matched = nullptr;
    for (const auto& entry : snap.files) {
        if (ee_lbn >= entry.baseLbn && ee_lbn < entry.baseLbn + entry.sectors) {
            matched = &entry;
            break;
        }
    }
    if (matched == nullptr) {
        return false;
    }

    const uint32_t rel_sector = ee_lbn - matched->baseLbn;
    std::lock_guard<std::mutex> lock(g_ps2sound_mutex);
    ensure_iop_lbn_map_locked();

    std::string rel_key;
    if (!g_cached_cd_root.empty()) {
        std::error_code ec;
        const std::filesystem::path rel = std::filesystem::relative(matched->hostPath, g_cached_cd_root, ec);
        if (!ec && !rel.empty()) {
            rel_key = normalize_rel_path(rel.generic_string());
        }
    }
    if (rel_key.empty()) {
        rel_key = normalize_rel_path(matched->key);
    }

    auto it = g_rel_path_to_iop_lbn.find(rel_key);
    if (it == g_rel_path_to_iop_lbn.end()) {
        const std::string fallback_key = normalize_rel_path(matched->key);
        it = g_rel_path_to_iop_lbn.find(fallback_key);
        if (it == g_rel_path_to_iop_lbn.end()) {
            return false;
        }
    }

    out_iop_lbn = it->second + rel_sector;
    return true;
}

void ensure_ps2sound_wait_event_patched(PS2Runtime* runtime) {
    if (!runtime) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_ps2sound_mutex);
    if (g_patched_ps2sound_base != 0u) {
        uint32_t check_word = 0u;
        if (runtime->readIopMemory(g_patched_ps2sound_base + kPs2SoundWaitEventCallOffsets.back(),
                                   &check_word,
                                   sizeof(check_word)) &&
            check_word == kMipsReturnKeEvfIlpat) {
            return;
        }
        g_patched_ps2sound_base = 0u;
    }

    std::vector<uint8_t> iop_ram(kIopRamSize, 0u);
    if (!runtime->readIopMemory(0u, iop_ram.data(), iop_ram.size())) {
        return;
    }

    uint32_t found_base = 0u;
    const uint32_t patched_count = patch_ps2sound_wait_event_in_ram(iop_ram.data(), iop_ram.size(), &found_base);
    if (patched_count == 0u || found_base == 0u) {
        return;
    }

    for (const uint32_t off : kPs2SoundWaitEventCallOffsets) {
        const uint32_t addr = found_base + off;
        const uint32_t instr = read_le32(iop_ram.data() + addr);
        if (instr == kMipsReturnKeEvfIlpat) {
            (void)runtime->writeIopMemory(addr, &instr, sizeof(instr));
        }
    }
    g_patched_ps2sound_base = found_base;
}

void patch_load_sound_cd_payload(uint8_t* rdram, uint32_t payload_addr, uint32_t payload_size) {
    if (payload_size < 0x18u) {
        return;
    }
    uint8_t skip_flag = 0u;
    if (!read_guest_u8(rdram, payload_addr + 0x04u, skip_flag) || skip_flag == 1u) {
        return;
    }

    uint32_t lbn_l = 0u;
    uint32_t iop_lbn_l = 0u;
    if (read_guest_u32(rdram, payload_addr + 0x10u, lbn_l) &&
        translate_ee_lbn_to_iop(lbn_l, iop_lbn_l)) {
        (void)write_guest_u32(rdram, payload_addr + 0x10u, iop_lbn_l);
    }

    uint8_t stereo_flag = 0u;
    if (read_guest_u8(rdram, payload_addr + 0x0Cu, stereo_flag) && stereo_flag == static_cast<uint8_t>('S')) {
        uint32_t lbn_r = 0u;
        uint32_t iop_lbn_r = 0u;
        if (read_guest_u32(rdram, payload_addr + 0x14u, lbn_r) &&
            translate_ee_lbn_to_iop(lbn_r, iop_lbn_r)) {
            (void)write_guest_u32(rdram, payload_addr + 0x14u, iop_lbn_r);
        }
    }
}

void patch_batch_load_stream_cd(uint8_t* rdram, uint32_t sound_iface_addr) {
    uint32_t batch_sel = 0u;
    if (!read_guest_u32(rdram, sound_iface_addr + 0x78u, batch_sel)) {
        return;
    }
    uint32_t batch_buf = 0u;
    if (batch_sel == 1u) {
        batch_buf = sound_iface_addr + kBatchBuf1Offset;
    } else if (batch_sel == 2u) {
        batch_buf = sound_iface_addr + kBatchBuf2Offset;
    } else {
        return;
    }

    uint32_t count_raw = 0u;
    if (!read_guest_u32(rdram, batch_buf, count_raw)) {
        return;
    }
    const int32_t count = static_cast<int32_t>(count_raw);
    if (count <= 0) {
        return;
    }
    const uint32_t clamped_count = std::min<uint32_t>(static_cast<uint32_t>(count), kMaxBatchEntries);

    for (uint32_t i = 0u; i < clamped_count; ++i) {
        const uint32_t entry = batch_buf + i * kBatchEntryStride;
        uint32_t cmd_id = 0u;
        if (!read_guest_u32(rdram, entry + 0x08u, cmd_id) || cmd_id != kBatchCmdLoadStreamCd) {
            continue;
        }
        const uint32_t payload = entry + 0x0Cu;
        uint8_t enabled = 0u;
        if (!read_guest_u8(rdram, payload + 0x04u, enabled) || enabled == 0u) {
            continue;
        }
        uint32_t start_lbn = 0u;
        uint32_t end_lbn = 0u;
        uint32_t iop_start_lbn = 0u;
        if (read_guest_u32(rdram, payload + 0x10u, start_lbn) &&
            translate_ee_lbn_to_iop(start_lbn, iop_start_lbn)) {
            (void)write_guest_u32(rdram, payload + 0x10u, iop_start_lbn);
            if (read_guest_u32(rdram, payload + 0x18u, end_lbn) && end_lbn >= start_lbn) {
                (void)write_guest_u32(rdram, payload + 0x18u, iop_start_lbn + (end_lbn - start_lbn));
            }
        }
    }
}

void atv2_ps2sound_normal_rpc_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    if (ctx->pc == kAddrPs2SoundNormalRpc) {
        ensure_ps2sound_wait_event_patched(runtime);
        const uint32_t rpc_id = getRegU32(ctx, 5);
        const uint32_t src_buf = getRegU32(ctx, 6);
        const uint32_t src_size = getRegU32(ctx, 7);
        if (rpc_id == kRpcIdLoadSoundCd) {
            patch_load_sound_cd_payload(rdram, src_buf, src_size);
        }
    }
    if (g_orig_normal_rpc != nullptr) {
        g_orig_normal_rpc(rdram, ctx, runtime);
    }
}

void atv2_ps2sound_batch_rpc_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    if (ctx->pc == kAddrPs2SoundBatchRpc) {
        ensure_ps2sound_wait_event_patched(runtime);
        const uint32_t sound_iface_addr = getRegU32(ctx, 4);
        patch_batch_load_stream_cd(rdram, sound_iface_addr);
    }
    if (g_orig_batch_rpc != nullptr) {
        g_orig_batch_rpc(rdram, ctx, runtime);
    }
}

void atv2_sif_load_module_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    if (g_orig_load_module != nullptr) {
        g_orig_load_module(rdram, ctx, runtime);
    }
    ensure_ps2sound_wait_event_patched(runtime);
}

void atv2_sif_load_module_buffer_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    if (g_orig_load_module_buffer != nullptr) {
        g_orig_load_module_buffer(rdram, ctx, runtime);
    }
    ensure_ps2sound_wait_event_patched(runtime);
}

}  // namespace

bool build_iop_virtual_iso_lbn_map(const std::filesystem::path& cd_root,
                                   std::unordered_map<std::string, uint32_t>& out_rel_to_lbn) {
    out_rel_to_lbn.clear();
    std::error_code ec;
    if (cd_root.empty() || !std::filesystem::is_directory(cd_root, ec) || ec) {
        return false;
    }

    std::vector<VirtualIsoNode> nodes;
    VirtualIsoNode root{};
    root.host_path = cd_root;
    root.parent = 0u;
    root.directory = true;
    nodes.push_back(std::move(root));
    if (!add_virtual_directory(nodes, 0u, cd_root)) {
        return false;
    }

    for (VirtualIsoNode& node : nodes) {
        if (!node.directory) {
            continue;
        }
        std::vector<size_t> id_sizes = {1u, 1u};
        id_sizes.reserve(node.children.size() + 2u);
        for (const size_t child : node.children) {
            id_sizes.push_back(nodes[child].identifier.size());
        }
        node.size = directory_bytes_for(id_sizes);
        node.sectors = node.size / kSectorSize;
    }

    uint32_t cursor = kFirstDirectoryLsn;
    for (VirtualIsoNode& node : nodes) {
        if (!node.directory) {
            continue;
        }
        node.lsn = cursor;
        cursor += node.sectors;
    }
    for (VirtualIsoNode& node : nodes) {
        if (node.directory) {
            continue;
        }
        node.lsn = cursor;
        node.sectors = align_sectors(node.size);
        cursor += node.sectors;

        ec.clear();
        const std::filesystem::path rel = std::filesystem::relative(node.host_path, cd_root, ec);
        if (!ec && !rel.empty()) {
            out_rel_to_lbn[normalize_rel_path(rel.generic_string())] = node.lsn;
        }
    }
    return true;
}

bool build_iso9660_lbn_map(const std::filesystem::path& iso_path,
                           std::unordered_map<std::string, uint32_t>& out_rel_to_lbn) {
    out_rel_to_lbn.clear();
    std::ifstream iso(iso_path, std::ios::binary);
    if (!iso.is_open()) {
        return false;
    }
    std::array<uint8_t, kSectorSize> pvd{};
    iso.seekg(static_cast<std::streamoff>(16u * kSectorSize), std::ios::beg);
    if (!iso.read(reinterpret_cast<char*>(pvd.data()), static_cast<std::streamsize>(pvd.size()))) {
        return false;
    }
    if (pvd[0] != 1u || std::memcmp(pvd.data() + 1u, "CD001", 5u) != 0) {
        return false;
    }
    const uint32_t root_lsn = read_le32(pvd.data() + 156u + 2u);
    const uint32_t root_size = read_le32(pvd.data() + 156u + 10u);
    walk_iso9660_dir(iso, root_lsn, root_size, "", out_rel_to_lbn);
    return !out_rel_to_lbn.empty();
}

uint32_t patch_ps2sound_wait_event_in_ram(uint8_t* iop_ram, size_t iop_ram_size, uint32_t* out_base) {
    if (out_base != nullptr) {
        *out_base = 0u;
    }
    if (!iop_ram || iop_ram_size < kPs2SoundMarkerSectorsOff + kPs2SoundMarkerSectors.size()) {
        return 0u;
    }

    const uint8_t* begin = iop_ram;
    const uint8_t* end = iop_ram + iop_ram_size;
    const uint8_t* cur = begin;
    while (cur < end) {
        const uint8_t* hit = std::search(
            cur,
            end,
            reinterpret_cast<const uint8_t*>(kPs2SoundMarkerSectors.data()),
            reinterpret_cast<const uint8_t*>(kPs2SoundMarkerSectors.data() + kPs2SoundMarkerSectors.size()));
        if (hit == end) {
            return 0u;
        }
        const size_t hit_off = static_cast<size_t>(hit - begin);
        cur = hit + 1u;
        if (hit_off < kPs2SoundMarkerSectorsOff) {
            continue;
        }
        const uint32_t base = static_cast<uint32_t>(hit_off - kPs2SoundMarkerSectorsOff);
        if ((base & 0xFu) != 0u) {
            continue;
        }
        if (static_cast<size_t>(base) + kPs2SoundMarkerDriverOff + kPs2SoundMarkerDriver.size() + 1u > iop_ram_size) {
            continue;
        }
        if (std::memcmp(iop_ram + base + kPs2SoundMarkerDriverOff,
                        kPs2SoundMarkerDriver.data(),
                        kPs2SoundMarkerDriver.size() + 1u) != 0) {
            continue;
        }

        const uint32_t expected_jal = 0x0C000000u | (((base + kPs2SoundWaitEventStubOff) >> 2u) & 0x03FFFFFFu);
        uint32_t patched = 0u;
        for (const uint32_t off : kPs2SoundWaitEventCallOffsets) {
            if (static_cast<size_t>(base) + off + 4u > iop_ram_size || off < 8u) {
                continue;
            }
            const uint32_t w_a1 = read_le32(iop_ram + base + off - 8u);
            const uint32_t w_a2 = read_le32(iop_ram + base + off - 4u);
            const uint32_t w_jal = read_le32(iop_ram + base + off);
            if (w_a1 == kMipsMoveA1Zero && w_a2 == kMipsMoveA2Zero &&
                (w_jal == expected_jal || w_jal == kMipsReturnKeEvfIlpat)) {
                write_le32(iop_ram + base + off, kMipsReturnKeEvfIlpat);
                ++patched;
            }
        }
        if (patched > 0u) {
            if (out_base != nullptr) {
                *out_base = base;
            }
            return patched;
        }
    }
    return 0u;
}

void install_ps2sound_overrides(PS2Runtime& runtime) {
    {
        std::lock_guard<std::mutex> lock(g_ps2sound_mutex);
        g_patched_ps2sound_base = 0u;
        g_iop_lbn_map_built = false;
        g_rel_path_to_iop_lbn.clear();
    }

    auto wrap_fn = [&](uint32_t addr,
                       PS2Runtime::RecompiledFunction& orig_slot,
                       PS2Runtime::RecompiledFunction hook) {
        const PS2Runtime::RecompiledFunction cur = runtime.lookupFunction(addr);
        if (cur != nullptr && cur != hook) {
            orig_slot = cur;
            runtime.replaceFunction(addr, hook);
        }
    };

    wrap_fn(kAddrPs2SoundNormalRpc, g_orig_normal_rpc, atv2_ps2sound_normal_rpc_hle);
    wrap_fn(kAddrPs2SoundBatchRpc, g_orig_batch_rpc, atv2_ps2sound_batch_rpc_hle);
    wrap_fn(kAddrSceSifLoadModule, g_orig_load_module, atv2_sif_load_module_hle);
    wrap_fn(kAddrSceSifLoadModuleBuffer, g_orig_load_module_buffer, atv2_sif_load_module_buffer_hle);
}

}  // namespace atv2::runtime
