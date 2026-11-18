#pragma once
#include <cmath>
#include <deque>
#include <utility>
#include <limits>

namespace calibration_monitor {
// Compute timestamps come from telemetry, not GUI polling or file read time.
// Keep a completed interval spanning at least the requested wall-time window.
class SpeedHistory {
    std::deque<std::pair<double, double>> samples_; // wall, simulated
    std::pair<double, double> first_{};
public:
    void add(double wall, double simulated) {
        if (!std::isfinite(wall) || !std::isfinite(simulated)) return;
        if (!samples_.empty() && (wall <= samples_.back().first || simulated < samples_.back().second))
            return;
        if (samples_.empty()) first_ = {wall, simulated};
        samples_.emplace_back(wall, simulated);
        while (samples_.size() > 2 && samples_[1].first <= wall - 5.) samples_.pop_front();
    }
    double recent_span() const {
        return samples_.size() < 2 ? 0. : samples_.back().first - samples_.front().first;
    }
    double recent() const {
        return recent_span() > 0. ? (samples_.back().second - samples_.front().second) / recent_span()
                                 : std::numeric_limits<double>::quiet_NaN();
    }
    double average() const {
        if (samples_.size() < 2 || samples_.back().first <= first_.first)
            return std::numeric_limits<double>::quiet_NaN();
        return (samples_.back().second - first_.second) / (samples_.back().first - first_.first);
    }
};
}
