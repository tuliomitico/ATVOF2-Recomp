#include "runtime/iso_lbn_map.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <vector>

#include "runtime/le_bytes.hpp"

namespace atv2::runtime {
namespace {

constexpr uint32_t kSectorSize = 2048u;
constexpr uint32_t kFirstDirectoryLsn = 20u;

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

uint32_t align_sectors(uint64_t bytes) noexcept {
  return static_cast<uint32_t>((bytes + kSectorSize - 1u) / kSectorSize);
}

// Mirrors
// third_party/PS2Recomp/ps2xIOP/src/emulator/imports/iop_cdvd.cpp:isoName()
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
  return static_cast<uint32_t>(std::max<uint64_t>(
      kSectorSize, static_cast<uint64_t>(align_sectors(cursor)) * kSectorSize));
}

}  // namespace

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
      std::all_of(out.begin() + static_cast<std::ptrdiff_t>(semi + 1u),
                  out.end(),
                  [](unsigned char c) { return std::isdigit(c) != 0; })) {
    out.resize(semi);
  }
  return out;
}

namespace {

bool add_virtual_directory(std::vector<VirtualIsoNode>& nodes, size_t parent,
                           const std::filesystem::path& dir_path) {
  std::error_code ec;
  std::vector<std::filesystem::directory_entry> entries;
  for (std::filesystem::directory_iterator
           it(dir_path,
              std::filesystem::directory_options::skip_permission_denied, ec),
       end;
       !ec && it != end; it.increment(ec)) {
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
              return iso_name(lhs.path(), lhs.is_directory()) <
                     iso_name(rhs.path(), rhs.is_directory());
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

void walk_iso9660_dir(
    std::ifstream& iso, uint32_t dir_lsn, uint32_t dir_size,
    const std::string& prefix,
    std::unordered_map<std::string, uint32_t>& out_rel_to_lbn) {
  if (dir_size == 0u || dir_size > 16u * 1024u * 1024u) {
    return;
  }
  std::vector<uint8_t> buf(dir_size, 0u);
  iso.seekg(
      static_cast<std::streamoff>(static_cast<uint64_t>(dir_lsn) * kSectorSize),
      std::ios::beg);
  if (!iso.read(reinterpret_cast<char*>(buf.data()),
                static_cast<std::streamsize>(dir_size))) {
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
      const bool is_special =
          (id_len == 1u && (buf[pos + 33u] == 0u || buf[pos + 33u] == 1u));
      if (!is_special) {
        std::string name(reinterpret_cast<const char*>(buf.data() + pos + 33u),
                         id_len);
        const std::string norm_name = normalize_rel_path(name);
        const std::string full_rel =
            prefix.empty() ? norm_name : (prefix + "/" + norm_name);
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

}  // namespace

bool build_iop_virtual_iso_lbn_map(
    const std::filesystem::path& cd_root,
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
    const std::filesystem::path rel =
        std::filesystem::relative(node.host_path, cd_root, ec);
    if (!ec && !rel.empty()) {
      out_rel_to_lbn[normalize_rel_path(rel.generic_string())] = node.lsn;
    }
  }
  return true;
}

bool build_iso9660_lbn_map(
    const std::filesystem::path& iso_path,
    std::unordered_map<std::string, uint32_t>& out_rel_to_lbn) {
  out_rel_to_lbn.clear();
  std::ifstream iso(iso_path, std::ios::binary);
  if (!iso.is_open()) {
    return false;
  }
  std::array<uint8_t, kSectorSize> pvd{};
  iso.seekg(static_cast<std::streamoff>(16u * kSectorSize), std::ios::beg);
  if (!iso.read(reinterpret_cast<char*>(pvd.data()),
                static_cast<std::streamsize>(pvd.size()))) {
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

}  // namespace atv2::runtime
