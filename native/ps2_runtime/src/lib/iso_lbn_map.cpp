#include "runtime/iso_lbn_map.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <mutex>
#include <vector>

namespace ps2_cd {
namespace {

constexpr uint32_t kSectorSize = 2048u;
constexpr uint32_t kFirstDirectoryLsn = 20u;

struct VirtualIsoNode {
  std::filesystem::path hostPath;
  std::string identifier;
  size_t parent = 0u;
  bool directory = false;
  uint32_t lsn = 0u;
  uint32_t size = 0u;
  uint32_t sectors = 0u;
  std::vector<size_t> children;
};

uint32_t readLe32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) |
         (static_cast<uint32_t>(p[3]) << 24u);
}

uint32_t alignSectors(uint64_t bytes) noexcept {
  return static_cast<uint32_t>((bytes + kSectorSize - 1u) / kSectorSize);
}

// Mirrors native/ps2_iop/src/emulator/imports/iop_cdvd.cpp:isoName()
std::string isoName(const std::filesystem::path& path, bool directory) {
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

size_t directoryRecordSize(size_t identifierSize) noexcept {
  const size_t unpadded = 33u + identifierSize;
  return unpadded + (unpadded & 1u);
}

uint32_t directoryBytesFor(const std::vector<size_t>& identifierSizes) {
  uint64_t cursor = 0u;
  for (const size_t identifierSize : identifierSizes) {
    const uint64_t recordSize = directoryRecordSize(identifierSize);
    const uint64_t sectorOffset = cursor % kSectorSize;
    if (sectorOffset + recordSize > kSectorSize) {
      cursor += kSectorSize - sectorOffset;
    }
    cursor += recordSize;
  }
  return static_cast<uint32_t>(std::max<uint64_t>(
      kSectorSize, static_cast<uint64_t>(alignSectors(cursor)) * kSectorSize));
}

bool addVirtualDirectory(std::vector<VirtualIsoNode>& nodes, size_t parent,
                         const std::filesystem::path& dirPath) {
  std::error_code ec;
  std::vector<std::filesystem::directory_entry> entries;
  for (std::filesystem::directory_iterator
           it(dirPath,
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
              return isoName(lhs.path(), lhs.is_directory()) <
                     isoName(rhs.path(), rhs.is_directory());
            });

  for (const auto& entry : entries) {
    ec.clear();
    const bool isDir = entry.is_directory(ec);
    if (ec) {
      continue;
    }
    VirtualIsoNode node{};
    node.hostPath = entry.path();
    node.identifier = isoName(entry.path(), isDir);
    node.parent = parent;
    node.directory = isDir;
    if (!isDir) {
      const uint64_t fsize = entry.file_size(ec);
      if (ec) {
        continue;
      }
      node.size = static_cast<uint32_t>(std::min<uint64_t>(fsize, 0xFFFFFFFFu));
    }
    const size_t idx = nodes.size();
    nodes.push_back(std::move(node));
    nodes[parent].children.push_back(idx);
    if (isDir && !addVirtualDirectory(nodes, idx, entry.path())) {
      return false;
    }
  }
  return true;
}

void walkIso9660Dir(std::ifstream& iso, uint32_t dirLsn, uint32_t dirSize,
                    const std::string& prefix,
                    std::unordered_map<std::string, uint32_t>& outRelToLbn) {
  if (dirSize == 0u || dirSize > 16u * 1024u * 1024u) {
    return;
  }
  std::vector<uint8_t> buf(dirSize, 0u);
  iso.seekg(
      static_cast<std::streamoff>(static_cast<uint64_t>(dirLsn) * kSectorSize),
      std::ios::beg);
  if (!iso.read(reinterpret_cast<char*>(buf.data()),
                static_cast<std::streamsize>(dirSize))) {
    return;
  }

  size_t pos = 0u;
  while (pos < buf.size()) {
    const uint8_t recLen = buf[pos];
    if (recLen == 0u) {
      const size_t nextSector = ((pos / kSectorSize) + 1u) * kSectorSize;
      if (nextSector <= pos || nextSector >= buf.size()) {
        break;
      }
      pos = nextSector;
      continue;
    }
    if (recLen < 34u || pos + recLen > buf.size()) {
      break;
    }
    const uint32_t extentLsn = readLe32(buf.data() + pos + 2u);
    const uint32_t dataLen = readLe32(buf.data() + pos + 10u);
    const uint8_t flags = buf[pos + 25u];
    const uint8_t idLen = buf[pos + 32u];
    if (33u + idLen <= recLen && idLen > 0u) {
      const bool isSpecial =
          (idLen == 1u && (buf[pos + 33u] == 0u || buf[pos + 33u] == 1u));
      if (!isSpecial) {
        std::string name(reinterpret_cast<const char*>(buf.data() + pos + 33u),
                         idLen);
        const std::string normName = normalizeRelPath(name);
        const std::string fullRel =
            prefix.empty() ? normName : (prefix + "/" + normName);
        if ((flags & 0x02u) != 0u) {
          walkIso9660Dir(iso, extentLsn, dataLen, fullRel, outRelToLbn);
        } else if (!fullRel.empty()) {
          outRelToLbn[fullRel] = extentLsn;
        }
      }
    }
    pos += recLen;
  }
}

std::mutex g_cacheMutex;
std::filesystem::path g_cachedCdRoot;
std::filesystem::path g_cachedCdImage;
bool g_cacheBuilt = false;
std::unordered_map<std::string, uint32_t> g_cachedRelToLbn;

}  // namespace

std::string normalizeRelPath(std::string_view raw) {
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

bool buildIopVirtualIsoLbnMap(
    const std::filesystem::path& cdRoot,
    std::unordered_map<std::string, uint32_t>& outRelToLbn) {
  outRelToLbn.clear();
  std::error_code ec;
  if (cdRoot.empty() || !std::filesystem::is_directory(cdRoot, ec) || ec) {
    return false;
  }

  std::vector<VirtualIsoNode> nodes;
  VirtualIsoNode root{};
  root.hostPath = cdRoot;
  root.parent = 0u;
  root.directory = true;
  nodes.push_back(std::move(root));
  if (!addVirtualDirectory(nodes, 0u, cdRoot)) {
    return false;
  }

  for (VirtualIsoNode& node : nodes) {
    if (!node.directory) {
      continue;
    }
    std::vector<size_t> idSizes = {1u, 1u};
    idSizes.reserve(node.children.size() + 2u);
    for (const size_t child : node.children) {
      idSizes.push_back(nodes[child].identifier.size());
    }
    node.size = directoryBytesFor(idSizes);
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
    node.sectors = alignSectors(node.size);
    cursor += node.sectors;

    ec.clear();
    const std::filesystem::path rel =
        std::filesystem::relative(node.hostPath, cdRoot, ec);
    if (!ec && !rel.empty()) {
      outRelToLbn[normalizeRelPath(rel.generic_string())] = node.lsn;
    }
  }
  return true;
}

bool buildIso9660LbnMap(
    const std::filesystem::path& isoPath,
    std::unordered_map<std::string, uint32_t>& outRelToLbn) {
  outRelToLbn.clear();
  std::ifstream iso(isoPath, std::ios::binary);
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
  const uint32_t rootLsn = readLe32(pvd.data() + 156u + 2u);
  const uint32_t rootSize = readLe32(pvd.data() + 156u + 10u);
  walkIso9660Dir(iso, rootLsn, rootSize, "", outRelToLbn);
  return !outRelToLbn.empty();
}

bool resolveSharedCdLbn(const std::filesystem::path& cdRoot,
                        const std::filesystem::path& cdImage,
                        const std::filesystem::path& hostPath,
                        std::string_view fallbackKey, uint32_t& outLbn) {
  std::lock_guard<std::mutex> lock(g_cacheMutex);
  if (!g_cacheBuilt || g_cachedCdRoot != cdRoot || g_cachedCdImage != cdImage) {
    g_cachedCdRoot = cdRoot;
    g_cachedCdImage = cdImage;
    g_cachedRelToLbn.clear();
    g_cacheBuilt = true;
    const bool builtIso =
        !cdImage.empty() && buildIso9660LbnMap(cdImage, g_cachedRelToLbn);
    if (!builtIso && !cdRoot.empty()) {
      (void)buildIopVirtualIsoLbnMap(cdRoot, g_cachedRelToLbn);
    }
  }

  std::string relKey;
  if (!cdRoot.empty()) {
    std::error_code ec;
    const std::filesystem::path rel =
        std::filesystem::relative(hostPath, cdRoot, ec);
    if (!ec && !rel.empty()) {
      relKey = normalizeRelPath(rel.generic_string());
    }
  }
  if (relKey.empty()) {
    relKey = normalizeRelPath(fallbackKey);
  }

  auto it = g_cachedRelToLbn.find(relKey);
  if (it == g_cachedRelToLbn.end()) {
    const std::string fallbackNorm = normalizeRelPath(fallbackKey);
    it = g_cachedRelToLbn.find(fallbackNorm);
    if (it == g_cachedRelToLbn.end()) {
      return false;
    }
  }
  outLbn = it->second;
  return true;
}

}  // namespace ps2_cd
