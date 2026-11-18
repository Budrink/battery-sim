#include "finite_time_pair.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace battery::one_sweep_probe;
namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct PairCase { double a, b, ab, ba, dt; };
struct PairResult { double a, b; };
__global__ void pairs(const PairCase* cases, PairResult* result, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto c = cases[i];
    double a = c.a, b = c.b;
    finite_time_pair(c.ab, c.ba, c.dt).apply(a, b);
    result[i] = {a, b};
}

// Independent eigenmode solution for a four-volume, equal-volume path.
// The transported scalar may be tracer mass, oxygen, fuel, or sensible energy
// at fixed heat capacities. It is NOT the nonlinear pressure/enthalpy system.
using State = std::array<double, 4>;
State path_reference(const State& initial, double rate_dt) {
    State result{};
    constexpr double pi = 3.14159265358979323846;
    for (int k = 0; k < 4; ++k) {
        const double normalization = k == 0 ? .5 : std::sqrt(.5);
        State mode{};
        double coefficient = 0.;
        for (int i = 0; i < 4; ++i) {
            mode[i] = normalization * std::cos(pi * k * (i + .5) / 4.);
            coefficient += mode[i] * initial[i];
        }
        const double decay = std::exp(-2. * (1. - std::cos(pi * k / 4.)) * rate_dt);
        for (int i = 0; i < 4; ++i) result[i] += coefficient * decay * mode[i];
    }
    return result;
}

// Two proper Kawasaki matchings on a path: {01,23} and {12}.
// Enumerate both shuffle orders exactly: no sampling error masks splitting.
__global__ void path_sweep(double rate_dt, State initial, State* output) {
    const int order = threadIdx.x;
    if (order >= 2) return;
    // std::array member functions need relaxed constexpr on some NVCC versions;
    // use plain arrays inside the CUDA kernel instead.
    const auto* source = reinterpret_cast<const double*>(&initial);
    double x[4]{source[0],source[1],source[2],source[3]};
    const auto p = finite_time_pair(1., 1., rate_dt);
    for (int visit = 0; visit < 2; ++visit) {
        if ((visit + order) % 2 == 0) {
            p.apply(x[0], x[1]); p.apply(x[2], x[3]);
        } else p.apply(x[1], x[2]);
    }
    auto* target = reinterpret_cast<double*>(output + order);
    for (int i = 0; i < 4; ++i) target[i] = x[i];
}

void check_pairs() {
    std::vector<PairCase> cases;
    for (double scale : {1e-12, 1e-6, 1., 1e6})
        for (double ratio : {.01, .5, 1., 20.})
            for (double ab : {0., .01, 1., 1000.})
                for (double ba : {0., .02, 2., 500.})
                    for (double dt : {1e-6, .005, .025, .2, 10.})
                        cases.push_back({scale, scale * ratio, ab, ba, dt});
    PairCase* device_in;
    PairResult* device_out;
    cuda_check(cudaMalloc(&device_in, cases.size()*sizeof(PairCase)));
    cuda_check(cudaMalloc(&device_out, cases.size()*sizeof(PairResult)));
    cuda_check(cudaMemcpy(device_in,cases.data(),cases.size()*sizeof(PairCase),cudaMemcpyHostToDevice));
    pairs<<<(cases.size()+127)/128,128>>>(device_in,device_out,int(cases.size()));
    cuda_check(cudaGetLastError());
    std::vector<PairResult> result(cases.size());
    cuda_check(cudaMemcpy(result.data(),device_out,result.size()*sizeof(PairResult),cudaMemcpyDeviceToHost));
    double maximum_error=0., maximum_balance=0., maximum_partition=0.;
    for (std::size_t i=0;i<cases.size();++i) {
        const auto c=cases[i]; const auto r=result[i];
        const long double total=static_cast<long double>(c.a)+c.b, rate=c.ab+c.ba;
        const long double equilibrium=rate>0.?total*c.ba/rate:c.a;
        const long double expected=equilibrium+(c.a-equilibrium)*std::exp(-rate*c.dt);
        maximum_error=std::max(maximum_error,double(std::abs(r.a-expected)/total));
        maximum_balance=std::max(maximum_balance,double(std::abs(r.a+r.b-total)/total));
        require(r.a>=0. && r.b>=0.,"Finite-time pair lost positivity");
        double a=c.a,b=c.b;
        // Reference partitioning is test-only, NEVER extra production sweeps.
        for (int k=0;k<17;++k) finite_time_pair(c.ab,c.ba,c.dt/17.).apply(a,b);
        maximum_partition=std::max(maximum_partition,std::abs(a-r.a)/double(total));
    }
    require(maximum_error<1e-13 && maximum_balance<1e-13 && maximum_partition<1e-13,
            "Pair exponential differs from analytical solution/partition/balance");
    std::cout<<"{\"test\":\"CUDA_frozen_pair\",\"cases\":"<<cases.size()
             <<",\"max_inventory_relative_error\":"<<maximum_error
             <<",\"max_balance_error\":"<<maximum_balance
             <<",\"max_time_partition_error\":"<<maximum_partition<<"}\n";
    cuda_check(cudaFree(device_in));cuda_check(cudaFree(device_out));
}

void check_path() {
    State* device;cuda_check(cudaMalloc(&device,2*sizeof(State)));
    bool stiff_failed=false;
    for (const State initial : {State{1.,0.,0.,0.}, State{873.15,298.15,298.15,298.15}}) {
        for (double rate_dt : {.001,.01,.1,1.,10.,100.}) {
            path_sweep<<<1,2>>>(rate_dt,initial,device);
            cuda_check(cudaGetLastError());
            State out[2];cuda_check(cudaMemcpy(out,device,sizeof(out),cudaMemcpyDeviceToHost));
            const auto expected=path_reference(initial,rate_dt);
            double total=0.;for(double x:initial)total+=x;
            double error=0., maximum_relative=0., balance=0.;
            for(int i=0;i<4;++i) {
                const double mean=.5*(out[0][i]+out[1][i]);
                error=std::max(error,std::abs(mean-expected[i])/total);
                maximum_relative=std::max(maximum_relative,std::abs(mean-expected[i])/std::max(1e-30,expected[i]));
                balance+=mean;
            }
            require(std::abs(balance-total)<1e-12*total,"Path lost inventory");
            if(rate_dt<=.01)require(error<1e-6,"Weak-link shuffle has wrong leading moments");
            if(rate_dt>=10. && initial[1]==0.) {
                require(error>.01,"Expected stiff path counterexample disappeared: inspect test");
                stiff_failed=true;
            }
            std::cout<<"{\"test\":\"CUDA_one_shuffled_sweep\",\"field\":\""
                     <<(initial[1]==0.?"tracer":"temperature_K")<<"\",\"rate_dt\":"<<rate_dt
                     <<",\"max_error_over_total\":"<<error
                     <<",\"max_cell_relative_error\":"<<maximum_relative
                     <<",\"mean_last_cell\":"<<.5*(out[0][3]+out[1][3])
                     <<",\"exact_last_cell\":"<<expected[3]<<"}\n";
        }
    }
    require(stiff_failed,"Missing stiff-path coverage");
    cuda_check(cudaFree(device));
}

// A second, deliberately isolated candidate: sample the ENDPOINT of an
// integrated path, not its individual hops. Fixed generator, four equal
// volumes, no chemistry/pressure change. The transition matrix is computed
// analytically below. No extra Kawasaki sweeps or physical substeps occur.
// This is not yet a production implementation: applying such a closure to
// state-dependent pressure and overlapping neighbourhoods remains unqualified.
struct PathTransition { double probability[4][4]; };
struct Inventories { double field[6][4]; }; // mass, heat, fuel, oxygen, vapor, latent
__device__ double endpoint_uniform(unsigned long long key) {
    key += 0x9e3779b97f4a7c15ULL;
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    key ^= key >> 31;
    return (double(key >> 12) + .5) * 0x1p-52;
}
__global__ void path_endpoint(PathTransition transition, Inventories initial,
                              Inventories* output, int replicas) {
    const int replica=blockIdx.x*blockDim.x+threadIdx.x;
    if(replica>=replicas)return;
    Inventories result{};
    constexpr int packets=32;
    // Randomly shifted strata reduce variance; every inventory uses the SAME
    // destination/weight, preserving the composition and all extensive ledgers.
    // These are fixed parcel quadrature samples, NOT timesteps or pair retries.
    for(int source=0;source<4;++source) {
        const double shift=endpoint_uniform((static_cast<unsigned long long>(replica)*4+source)^0x773fee13ULL);
        for(int packet=0;packet<packets;++packet) {
            const double u=(packet+shift)/packets;
            double cdf=transition.probability[source][0];int destination=0;
            while(destination<3 && u>=cdf)cdf+=transition.probability[source][++destination];
            for(int f=0;f<6;++f)result.field[f][destination]+=initial.field[f][source]/packets;
        }
    }
    output[replica]=result;
}

void check_endpoint() {
    constexpr int replicas=65536;
    const Inventories initial{{{1.,1.,1.,1.}, {873.15,298.15,298.15,298.15},
        {1.,0.,0.,0.}, {.1,.2,.3,.4}, {.2,0.,.1,0.}, {3.,0.,1.,0.}}};
    Inventories* device;cuda_check(cudaMalloc(&device,replicas*sizeof(Inventories)));
    std::vector<Inventories> result(replicas);
    for(double rate_dt : {.01,.1,1.,10.,100.}) {
        PathTransition transition{};
        for(int source=0;source<4;++source) {
            State basis{};basis[source]=1.;const auto column=path_reference(basis,rate_dt);
            double sum=0.;
            for(int dest=0;dest<4;++dest) {
                require(column[dest]>=-1e-14,"Transition lost positivity");
                transition.probability[source][dest]=std::max(0.,column[dest]);sum+=column[dest];
            }
            require(std::abs(sum-1.)<1e-13,"Transition lost normalization");
        }
        path_endpoint<<<(replicas+127)/128,128>>>(transition,initial,device,replicas);
        cuda_check(cudaGetLastError());
        cuda_check(cudaMemcpy(result.data(),device,replicas*sizeof(Inventories),cudaMemcpyDeviceToHost));
        double maximum_mean_error=0.,maximum_balance=0.,max_sample_error=0.;
        Inventories means{};
        for(int f=0;f<6;++f) {
            State x{};double total=0.;
            for(int i=0;i<4;++i){x[i]=initial.field[f][i];total+=x[i];}
            const auto expected=path_reference(x,rate_dt);
            for(const auto& sample:result) {
                double sum=0.;
                for(int i=0;i<4;++i) {
                    require(sample.field[f][i]>=0.,"Endpoint transport lost positivity");
                    means.field[f][i]+=sample.field[f][i]/replicas;
                    sum+=sample.field[f][i];
                    max_sample_error=std::max(max_sample_error,std::abs(sample.field[f][i]-expected[i])/total);
                }
                maximum_balance=std::max(maximum_balance,std::abs(sum-total)/total);
            }
            for(int i=0;i<4;++i)
                maximum_mean_error=std::max(maximum_mean_error,std::abs(means.field[f][i]-expected[i])/total);
        }
        require(maximum_balance<1e-12,"Endpoint path inventory ledger failed");
        require(maximum_mean_error<.001,"Endpoint ensemble differs from path analytic solution");
        // Ratio of ensemble means is meaningful for heat/mass; mean(E/m) is
        // a different nonlinear observable. Report it too, without hiding bias.
        double mean_temperature[4]{},minimum_mass=1e30;
        for(const auto& sample:result) {
            for(int i=0;i<4;++i) {
                minimum_mass=std::min(minimum_mass,sample.field[0][i]);
                require(sample.field[0][i]>0.,"Endpoint test created a vacuum");
                mean_temperature[i]+=sample.field[1][i]/sample.field[0][i]/replicas;
            }
        }
        const auto heat=path_reference({873.15,298.15,298.15,298.15},rate_dt);
        double temperature_error=0.;
        for(int i=0;i<4;++i)
            temperature_error=std::max(temperature_error,std::abs(mean_temperature[i]-heat[i])/heat[i]);
        require(temperature_error<.01,"Endpoint temperature ratio bias exceeds 1 percent");
        std::cout<<"{\"test\":\"CUDA_single_endpoint_scatter\",\"replicas\":"<<replicas
                 <<",\"rate_dt\":"<<rate_dt<<",\"max_mean_error_over_inventory\":"<<maximum_mean_error
                 <<",\"max_sample_error_over_inventory\":"<<max_sample_error
                 <<",\"max_balance_error\":"<<maximum_balance
                 <<",\"max_temperature_mean_relative_error\":"<<temperature_error
                 <<",\"last_temperature_mean_K\":"<<mean_temperature[3]
                 <<",\"last_temperature_exact_K\":"<<heat[3]
                 <<",\"minimum_cell_mass\":"<<minimum_mass<<"}\n";
    }
    // A barrier in the middle MUST remove every path across it. Sampling an
    // endpoint is not permission to jump through an impermeable shell.
    PathTransition blocked{};
    const auto p=finite_time_pair(1.,1.,100.);
    for(int source=0;source<4;++source) {
        blocked.probability[source][source]=1.-p.ab;
        blocked.probability[source][source^1]=p.ab;
    }
    path_endpoint<<<(replicas+127)/128,128>>>(blocked,initial,device,replicas);
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpy(result.data(),device,replicas*sizeof(Inventories),cudaMemcpyDeviceToHost));
    for(const auto& sample:result) {
        require(sample.field[2][2]==0. && sample.field[2][3]==0.,"Integrated path crossed a blocked face");
        require(std::abs(sample.field[1][2]-298.15)<1e-10 &&
                std::abs(sample.field[1][3]-298.15)<1e-10,"Integrated heat crossed a blocked face");
    }
    std::cout<<"{\"test\":\"CUDA_endpoint_blocked_face\",\"replicas\":"<<replicas
             <<",\"leaked_fuel\":0,\"cross_barrier_heat\":0}\n";
    cuda_check(cudaFree(device));
}
} // namespace

int main() {
    try {
        std::cout<<std::setprecision(17);
        check_pairs();check_path();check_endpoint();
        std::cout<<"{\"production_enabled\":false,\"reason\":\"pair closure rejected; endpoint kernel only qualified for fixed linear four-volume graph\"}\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
