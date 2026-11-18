#include "battery_native/chemistry/mixture_volume.hpp"
#include "battery_native/chemistry/conversion.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool x, const char* why) { if (!x) throw std::runtime_error(why); }
void near(double a, double b, const char* why) { require(std::abs(a-b) < 1e-19, why); }
__global__ void evaluate(MassBinding b, ThermalState s, double pore, double* result) {
    *result = mixture_free_volume(b, s, pore);
}
int main() { try {
    MassBinding b;
    b.initial_reactant_kg = .00046875;
    b.reactant_density = 2300.; b.residue_density = 2000.;
    b.initial_liquid_kg = .0001171875; b.liquid_density = 1200.;
    const double pore = 1.171875e-8;
    ThermalState s; s.reactant_kg=b.initial_reactant_kg; s.liquid_kg=b.initial_liquid_kg;
    near(mixture_free_volume(b,s,pore), pore, "Initial pore changed");
    // R1 alone can convert the entire stock to inert material without swelling.
    s.reactant_kg=0.; s.residue_kg=b.initial_reactant_kg;
    near(mixture_free_volume(b,s,pore), pore, "R1 consumed pore volume");
    // Protected charging also leaves occupied volume unchanged.
    s.residue_kg=0.; s.activated_kg=s.healthy_charged_kg=b.initial_reactant_kg;
    near(mixture_free_volume(b,s,pore), pore, "Charging changed pore volume");
    // Closed form for complete R1->R2 conversion, with a retained R1 fraction.
    const double phi=.42, yield=.17325;
    s.activated_kg=s.healthy_charged_kg=0.;
    s.r2_reacted_kg=phi*b.initial_reactant_kg;
    s.r2_generated_gas_kg=yield*s.r2_reacted_kg;
    s.residue_kg=b.initial_reactant_kg-s.r2_generated_gas_kg;
    const double analytic=pore+s.r2_reacted_kg/b.reactant_density
                           -(1-yield)*s.r2_reacted_kg/b.residue_density;
    near(mixture_free_volume(b,s,pore), analytic, "R2 volume differs from mass/density sum");
    require(analytic>pore, "This gas yield must free volume");
    s.liquid_kg-=1e-6;
    near(mixture_free_volume(b,s,pore),analytic+1e-6/b.liquid_density,"Evaporation volume missing");
    double* result=nullptr;
    require(cudaMalloc(&result,sizeof(double))==cudaSuccess,"Allocate CUDA result");
    evaluate<<<1,1>>>(b,s,pore,result); double gpu=0.;
    require(cudaMemcpy(&gpu,result,sizeof(double),cudaMemcpyDeviceToHost)==cudaSuccess,"CUDA closure failed");
    cudaFree(result);
    near(gpu,mixture_free_volume(b,s,pore),"CPU/CUDA volume mismatch");
    // Exact prior failed inventory: R1 yield was constant .42, A=0 at failure.
    s={}; s.activated_kg=2.4928144020083046e-5; s.residue_kg=.0004115621025264863;
    s.liquid_kg=.00011588115935033638;
    s.r2_reacted_kg=phi*b.initial_reactant_kg-s.activated_kg;
    s.r2_generated_gas_kg=b.initial_reactant_kg-s.activated_kg-s.residue_kg;
    const double legacy=pore+(b.initial_reactant_kg-s.activated_kg)/b.reactant_density
        -s.residue_kg/b.residue_density+(b.initial_liquid_kg-s.liquid_kg)/b.liquid_density;
    require(legacy<0. && mixture_free_volume(b,s,pore)>0.,"Captured failure not corrected");
    std::cout<<"captured: legacy="<<legacy<<" corrected="<<mixture_free_volume(b,s,pore)<<" m3\n";
    // Real overpacking remains an error, not silently clamped away.
    b.residue_density=100.;
    require(mixture_free_volume(b,s,pore)<0.,"Impossible packing was hidden by a volume floor");
    // Actual R1/R2 integration with two time resolutions; mass conservation
    // and the analytical occupied-volume identity hold at every step.
    b.residue_density=2000.;
    for (double dt : {.005,.1}) {
        ConversionLaw c; c.mass_kg=b.initial_reactant_kg; c.degradation_rate_per_s=4.;
        c.degradation_reference_k=c.reaction_reference_k=600.; c.reaction_rate_per_s=9.;
        c.precursor_yield=phi; c.gas_yield=c.gas_yield_max=yield;
        ThermalState q; q.temperature_k=600.; q.reactant_kg=b.initial_reactant_kg;
        q.liquid_kg=b.initial_liquid_kg;
        for(int i=0;i<int(2./dt);++i) {
            // Different instantaneous yields must not reinterpret older products.
            c.gas_yield=c.gas_yield_max=(i%2 ? .16 : .24);
            c.precursor_yield=(i%3 ? .42 : .7);
            advance_conversion(c,{},q,1.,dt,1.,i*dt);
            const double mass=q.reactant_kg+q.activated_kg+q.residue_kg+q.r2_generated_gas_kg;
            require(std::abs(mass-b.initial_reactant_kg)<1e-17,"Reaction mass balance");
            const double expected=pore+q.r2_reacted_kg/b.reactant_density
                -(q.r2_reacted_kg-q.r2_generated_gas_kg)/b.residue_density;
            near(mixture_free_volume(b,q,pore),expected,"Integrated occupied-volume balance");
            require(mixture_free_volume(b,q,pore)>=pore-1e-19,"Transient R1 pore collapse");
        }
    }
    std::cout<<"R1/charge invariance, R2 analytic balance, phase volume, captured failure, CUDA and no-clamp checks passed\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
