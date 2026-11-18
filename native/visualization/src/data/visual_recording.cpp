#include "battery_native/data/visual_recording.hpp"
#include "visual_frame_codec.hpp"
#include <fstream>
namespace battery {
using Json = nlohmann::json;
namespace fs = std::filesystem;
RecordedFrames::RecordedFrames(const fs::path& manifest, const Json& j)
    : file_(manifest.parent_path() / "frames.cbor.z"), offsets_(j.at("offsets").get<std::vector<std::uint64_t>>()) {
    if (j.value("frame_codec", "") != "cbor-zlib" || std::endian::native != std::endian::little || offsets_.size() != j.at("time_s").size() + 1 ||
        offsets_.empty() || offsets_.front() != 0)
        throw std::runtime_error("Invalid recording frame index");
    if (j.at("field_layouts") != recording_field_layouts())
        throw std::runtime_error("Unsupported recording field layout");
    const auto bytes = fs::file_size(file_);
    if (offsets_.back() > bytes || (!j.value("partial", false) && offsets_.back() != bytes))
        throw std::runtime_error("Truncated visual recording");
    for (std::size_t i = 1; i < offsets_.size(); ++i)
        if (offsets_[i] <= offsets_[i-1] || offsets_[i] - offsets_[i-1] > 512*1024*1024)
            throw std::runtime_error("Invalid recording frame extent");
}
VisualFrame RecordedFrames::sample(std::size_t index) const {
    if (cached_index_ != index) {
        std::vector<std::uint8_t> bytes(offsets_.at(index+1) - offsets_.at(index));
        std::ifstream stream(file_, std::ios::binary);
        stream.seekg(offsets_.at(index));
        stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
        if (!stream) throw std::runtime_error("Cannot read recorded frame");
        auto next = decode_frame(Json::from_cbor(decompress_frame(bytes)));
        cached_ = std::move(next); cached_index_ = index;
    }
    return cached_;
}
} // namespace battery
