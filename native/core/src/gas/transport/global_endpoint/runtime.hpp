#pragma once
#include <cstdint>
#include <memory>
#include <vector>
namespace battery {
namespace kawasaki {struct Node;struct Edge;struct Settings;}
struct GasChannelState;
struct GlobalGasResult {
    const double *traffic, *mechanical, *mixed;
    double mass_reference;
    unsigned long long iterations;
    int stages;
};
// Host-owned controller; all physical numerical work remains on CUDA. The
// implementation is a separate translation unit from the ordinary MC adapter.
class GlobalGasRuntime {
public:
    GlobalGasRuntime(const char* symbolic,const kawasaki::Settings&,
                     const std::vector<kawasaki::Edge>&,double molecular,double entrainment);
    ~GlobalGasRuntime();
    static const char* method_revision();
    GlobalGasResult advance(const kawasaki::Node* initial,kawasaki::Node* next,
        const kawasaki::Edge* topology,const GasChannelState* channels,double interval,
        int maximum_stages,int strata,double accuracy,std::uint64_t seed,std::uint64_t epoch);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
