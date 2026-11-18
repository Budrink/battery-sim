#pragma once
#include "battery_native/data/visual_frame.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>

namespace battery {
// Portable presentation archive, not a solver checkpoint. Frames own all data.
// Only accepted observations are recorded; this service never advances physics.
class VisualRecorder {
  public:
    VisualRecorder(const std::filesystem::path& directory, const nlohmann::json& document,
                   const std::string& label, int mesh_scale = 1, bool isothermal = false,
                   const ThermalMesh* compact_mesh = nullptr);
    ~VisualRecorder();
    // Enqueue only: no serialization, compression or disk I/O on the caller.
    void append(const VisualFrame&, const std::vector<EventRecord>&, bool force = false);
    void check() const;
    void flush(); // explicit durable prefix, normally only tests/tools need this
    void finish();
    std::string manifest_path() const { return (directory_ / "manifest.json").string(); }
  private:
    struct Impl;
    std::filesystem::path directory_;
    std::unique_ptr<Impl> impl_;
};
// Lazy indexed reader: memory use does not grow with recording duration.
class RecordedFrames {
  public:
    RecordedFrames(const std::filesystem::path& manifest, const nlohmann::json&);
    VisualFrame sample(std::size_t index) const;
  private:
    std::filesystem::path file_;
    std::vector<std::uint64_t> offsets_;
    mutable std::size_t cached_index_ = std::size_t(-1);
    mutable VisualFrame cached_;
};
} // namespace battery
