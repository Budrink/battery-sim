#pragma once
// Read-only calibration data adapter. No solver, CUDA or UI dependencies.
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include "speed.hpp"

namespace calibration_monitor {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Series = std::map<std::string, std::vector<double>>;
inline constexpr double missing = std::numeric_limits<double>::quiet_NaN();

inline Json read_object(const fs::path& path) {
    std::ifstream input(path);
    if (!input) return Json::object();
    auto value = Json::parse(input, nullptr, false);
    return value.is_object() ? value : Json::object();
}
inline double number(const Json& object, const char* key, double fallback = missing) {
    auto it = object.find(key);
    return it != object.end() && it->is_number() ? it->get<double>() : fallback;
}
inline std::string string(const Json& object, const char* key, std::string fallback = {}) {
    auto it = object.find(key);
    return it != object.end() && it->is_string() ? it->get<std::string>() : fallback;
}
inline Json object(const Json& parent, const char* key) {
    auto it = parent.find(key);
    return it != parent.end() && it->is_object() ? *it : Json::object();
}
inline std::vector<double> values(const Json& parent, const std::string& key) {
    std::vector<double> result;
    auto it = parent.find(key);
    if (it != parent.end() && it->is_array())
        for (const auto& value : *it)
            result.push_back(value.is_number() ? value.get<double>() : missing);
    return result;
}

struct Curves {
    std::vector<double> time;
    Series shell, contents, diagnostics;
};

// Append-only JSONL reader. Partial last lines are retried, never treated as a failed run.
class TrajectoryReader {
    fs::path path_;
    std::uintmax_t offset_ = 0;
public:
    Curves curves;
    SpeedHistory speed;
    Json latest = Json::object(), terminal = Json::object();
    std::string warning;
    bool poll(const fs::path& path) {
        std::error_code ec;
        const auto size = fs::file_size(path, ec);
        if (path != path_ || (!ec && size < offset_)) {
            path_ = path; offset_ = 0; curves = {}; speed = {};
            latest = terminal = Json::object(); warning.clear();
        }
        if (ec) { warning = "Waiting for trajectory.jsonl"; return false; }
        if (size == offset_) return false;
        std::ifstream input(path, std::ios::binary);
        input.seekg(static_cast<std::streamoff>(offset_));
        bool changed = false;
        std::string line;
        warning.clear();
        while (std::getline(input, line)) {
            if (input.eof()) break; // writer has not committed the newline yet
            offset_ += line.size() + 1;
            auto row = Json::parse(line, nullptr, false);
            if (!row.is_object()) { warning = "Skipped malformed complete JSONL record"; continue; }
            if (!row.contains("batteries")) { terminal = row; continue; }
            double t = number(row, "time_s");
            if (!std::isfinite(t) || (!curves.time.empty() && t <= curves.time.back())) continue;
            const auto batteries = object(row, "batteries");
            const auto shells = object(row, "shells_c");
            const auto count = curves.time.size();
            for (auto& [key, ys] : curves.shell) ys.push_back(missing);
            for (auto& [key, ys] : curves.contents) ys.push_back(missing);
            for (const auto& [key, value] : batteries.items()) {
                auto& solid = curves.contents[key];
                solid.resize(count + 1, missing);
                solid.back() = number(value, "observed_c", number(value, "c"));
                auto& surface = curves.shell[key];
                surface.resize(count + 1, missing);
                const auto sensor = key + ":case:+x";
                // No silent substitution of contents for a missing shell sensor.
                surface.back() = number(shells, sensor.c_str());
            }
            double heater = 0., r2 = 0., internal_short = 0.;
            const auto heaters = object(row, "heaters");
            for (const auto& [key, value] : heaters.items())
                heater += number(value, "power_w", 0.);
            for (const auto& [key, value] : batteries.items()) {
                r2 += number(value, "R2_w", 0.);
                internal_short += number(value, "internal_short_w", 0.);
            }
            curves.diagnostics["Heater W"].push_back(heater);
            curves.diagnostics["R2 total W"].push_back(r2);
            curves.diagnostics["Internal short total W"].push_back(internal_short);
            curves.diagnostics["Maximum gas pressure kPa (absolute)"].push_back(number(row,"max_pressure_pa")/1000.);
            speed.add(number(row,"wall_s"),t);
            curves.time.push_back(t); latest = std::move(row); changed = true;
        }
        return changed;
    }
};

struct Experiment {
    std::vector<double> time;
    Series temperatures;
    std::string error;
};
inline Experiment read_experiment(const fs::path& csv) {
    Experiment result;
    std::ifstream input(csv);
    if (!input) { result.error = "Cannot open experiment CSV: " + csv.string(); return result; }
    std::string line, field;
    if (!std::getline(input, line)) { result.error = "Empty experiment CSV"; return result; }
    std::vector<std::string> names;
    std::istringstream header(line);
    while (std::getline(header, field, ',')) {
        if (!field.empty() && field.back() == '\r') field.pop_back();
        names.push_back(field);
    }
    if (names.empty() || names[0] != "time_s") {
        result.error = "Expected time_s,T1_c,... CSV header"; return result;
    }
    while (std::getline(input, line)) {
        std::istringstream record(line);
        std::vector<double> row;
        while (std::getline(record, field, ',')) {
            try { row.push_back(std::stod(field)); }
            catch (...) { row.push_back(missing); }
        }
        if (row.size() != names.size() || !std::isfinite(row[0])) continue;
        result.time.push_back(row[0]);
        for (std::size_t i = 1; i < names.size(); ++i) {
            auto key = names[i];
            if (key.size() > 2 && key.substr(key.size()-2) == "_c") key.resize(key.size()-2);
            result.temperatures[key].push_back(row[i]);
        }
    }
    return result;
}
inline double interpolate(const std::vector<double>& x, const std::vector<double>& y, double t) {
    if (x.empty() || x.size()!=y.size() || t<x.front() || t>x.back()) return missing;
    auto hi = std::lower_bound(x.begin(), x.end(), t);
    auto i = static_cast<std::size_t>(hi-x.begin());
    if (i == 0 || *hi == t) return y[i];
    return y[i-1]+(y[i]-y[i-1])*(t-x[i-1])/(x[i]-x[i-1]);
}
inline std::vector<fs::path> trials(const fs::path& folder) {
    std::vector<fs::path> result;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(folder, ec))
        if (entry.is_directory() && entry.path().filename().string().rfind("trial-",0)==0)
            result.push_back(entry.path());
    std::sort(result.begin(),result.end());
    return result;
}
inline fs::path automatic_trial(const fs::path& folder, const Json& status,
                                const std::vector<fs::path>& candidates) {
    auto active = string(status,"active_trial");
    if (!active.empty()) {
        fs::path path(active);
        if (path.is_absolute() && fs::exists(path)) return path;
        // Status writers may record a repository-relative path.
        for (const auto& candidate : candidates)
            if (candidate.filename() == path.filename()) return candidate;
    }
    auto best = read_object(folder/"best.json");
    if (best.contains("trial") && best["trial"].is_number_integer()) {
        char name[40]; std::snprintf(name,sizeof name,"trial-%03d",best["trial"].get<int>());
        auto path = folder/name;
        if (fs::exists(path)) return path;
    }
    if (!candidates.empty()) return candidates.back();
    return folder;
}
} // namespace calibration_monitor

