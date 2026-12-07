#include "artifacts.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <zlib.h>

namespace battery::job {
std::string read_bytes(const std::filesystem::path& path, std::uintmax_t maximum) {
    if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("Not a regular file: " + path.string());
    const auto size = std::filesystem::file_size(path);
    if (size > maximum)
        throw std::runtime_error("Input file exceeds size limit: " + path.string());
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    std::string result(static_cast<std::size_t>(size), '\0');
    if (size)
        input.read(result.data(), static_cast<std::streamsize>(size));
    return result;
}
nlohmann::json read_json(const std::filesystem::path& path, std::uintmax_t maximum) {
    return nlohmann::json::parse(read_bytes(path, maximum));
}
void atomic_write(const std::filesystem::path& path, const std::string& bytes) {
    auto temporary = path;
    temporary += ".tmp";
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(temporary, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    output.close();
    std::filesystem::rename(temporary, path);
}
void atomic_json(const std::filesystem::path& path, const nlohmann::json& value) {
    atomic_write(path, value.dump(2) + "\n");
}
std::string checksum(const std::string& bytes) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << checkpoint::checksum(bytes.data(), bytes.size());
    return out.str();
}
std::vector<std::uint8_t> zlib_compress(const std::vector<std::uint8_t>& raw) {
    uLongf dest_len = compressBound(static_cast<uLong>(raw.size()));
    std::vector<std::uint8_t> out(dest_len);
    const int rc = compress2(out.data(), &dest_len, raw.data(), static_cast<uLong>(raw.size()), Z_DEFAULT_COMPRESSION);
    if (rc != Z_OK)
        throw std::runtime_error("zlib compression failed");
    out.resize(dest_len);
    return out;
}
std::vector<std::uint8_t> zlib_decompress(const std::vector<std::uint8_t>& compressed, std::size_t max_bytes) {
    z_stream zs{};
    if (inflateInit(&zs) != Z_OK)
        throw std::runtime_error("zlib inflateInit failed");
    zs.next_in = const_cast<Bytef*>(compressed.data());
    zs.avail_in = static_cast<uInt>(compressed.size());
    std::vector<std::uint8_t> out;
    std::uint8_t chunk[32768];
    int rc = Z_OK;
    while (rc == Z_OK) {
        zs.next_out = chunk;
        zs.avail_out = sizeof(chunk);
        rc = inflate(&zs, Z_NO_FLUSH);
        if (rc != Z_OK && rc != Z_STREAM_END) {
            inflateEnd(&zs);
            throw std::runtime_error("zlib decompression failed");
        }
        const std::size_t produced = sizeof(chunk) - zs.avail_out;
        if (out.size() + produced > max_bytes) {
            inflateEnd(&zs);
            throw std::runtime_error("zlib payload exceeds size limit");
        }
        out.insert(out.end(), chunk, chunk + produced);
    }
    inflateEnd(&zs);
    return out;
}
} // namespace battery::job
