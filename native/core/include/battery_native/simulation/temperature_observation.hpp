#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <vector>

namespace battery {
// Observation only. Integrates the piecewise-linear temperature trace over
// [max(start,t-1s),t]. Never changes solver energy, pressure, or reaction rates.
// Physical-time weighting makes the result independent of UI/output cadence.
class TemperatureObservation {
    struct Sample { double time; std::vector<double> value; };
    std::deque<Sample> samples_;
    std::vector<double> integral_, mean_;
    static void valid(double time, const std::vector<double>& values) {
        if (!std::isfinite(time)) throw std::invalid_argument("Invalid observation time");
        for (double t : values)
            if (!std::isfinite(t) || t <= 0.) throw std::invalid_argument("Invalid observed temperature");
    }
    void integrate(const Sample& a, const Sample& b, double sign) {
        const double weight=sign*.5*(b.time-a.time);
        for (std::size_t i=0;i<integral_.size();++i)
            integral_[i]+=weight*(a.value[i]+b.value[i]);
    }
  public:
    static constexpr double window_s=1.;
    void reset(double time, const std::vector<double>& values) {
        valid(time,values);
        samples_.clear();samples_.push_back({time,values});
        integral_.assign(values.size(),0.);mean_=values;
    }
    void push(double time, const std::vector<double>& values) {
        valid(time,values);
        if(samples_.empty()){reset(time,values);return;}
        if(values.size()!=mean_.size() || time<samples_.back().time)
            throw std::invalid_argument("Observation topology/time changed without reset");
        if(time==samples_.back().time) {
            if(values!=samples_.back().value) throw std::invalid_argument("Conflicting observation at same time");
            return;
        }
        Sample next{time,values};integrate(samples_.back(),next,1.);
        samples_.push_back(std::move(next));
        const double begin=time-window_s;
        while(samples_.size()>1 && samples_[1].time<=begin) {
            integrate(samples_[0],samples_[1],-1.);samples_.pop_front();
        }
        if(samples_.front().time<begin) {
            const auto& a=samples_[0];const auto& b=samples_[1];
            Sample cut{begin,a.value};
            const double f=(begin-a.time)/(b.time-a.time);
            for(std::size_t i=0;i<cut.value.size();++i) cut.value[i]+=f*(b.value[i]-a.value[i]);
            integrate(a,cut,-1.);samples_.front()=std::move(cut);
        }
        const double duration=coverage_s();
        for(std::size_t i=0;i<mean_.size();++i) mean_[i]=integral_[i]/duration;
    }
    const std::vector<double>& mean_k() const {return mean_;}
    double coverage_s() const {return samples_.empty()?0.:samples_.back().time-samples_.front().time;}
    double time_s() const {return samples_.empty()?0.:samples_.back().time;}
    template<class Writer> void save(Writer& w) const {
        w.pod(static_cast<std::uint64_t>(samples_.size()));
        for(const auto& s:samples_){w.pod(s.time);w.vector(s.value);}
        w.vector(integral_);
    }
    template<class Reader> static TemperatureObservation load(Reader& r,std::size_t channels,double time) {
        TemperatureObservation result;
        const auto count=r.template pod<std::uint64_t>();
        if(!count || count>1000000) throw std::runtime_error("Invalid observation history length");
        for(std::uint64_t i=0;i<count;++i){
            const double at=r.template pod<double>();
            auto values=r.template vector<double>(channels);
            if(i && at<=result.time_s())throw std::runtime_error("Invalid observation history order");
            result.push(at,values);
        }
        auto integral=r.template vector<double>(channels);
        if(result.time_s()!=time) throw std::runtime_error("Observation checkpoint time mismatch");
        for(std::size_t i=0;i<channels;++i){
            if(!std::isfinite(integral[i]) || std::abs(integral[i]-result.integral_[i])>
                1e-8*std::max(1.,std::abs(integral[i])))
                throw std::runtime_error("Invalid observation integral");
            // Preserve accumulated roundoff exactly across restart.
            result.integral_[i]=integral[i];
            if(result.coverage_s()>0.)result.mean_[i]=integral[i]/result.coverage_s();
        }
        return result;
    }
};
} // namespace battery
