#pragma once
#include "battery_native/simulation/state.hpp"
#include <cmath>
#ifdef __CUDACC__
#define FTF_HD __host__ __device__
#else
#define FTF_HD
#endif
namespace battery::forced_throughflow {
// An ideal imposed fan, not a pressure/orifice closure. Each column is a
// conservative upwind CSTR cascade. A distributor/collector is unresolved.
struct Parcel { double mass=0, energy=0, chemical=0, oxygen=0, vapor=0, latent=0; };
FTF_HD inline Parcel fresh(double mass, double temperature, double oxygen,
                           double cv, double R, double reference) {
    return {mass, mass*((cv+R)*temperature-cv*reference), 0, mass*oxygen, 0, 0};
}
// Backward Euler: positivity for arbitrary turnover, with exactly the SAME
// integrated outgoing flux used in the next volume and the boundary ledger.
// Energy transported is enthalpy; latent energy is separately advected.
FTF_HD inline Parcel advance(GasState& g, Parcel in, double cv, double R, double reference) {
    const double a=in.mass/g.mass_kg, gamma=1+R/cv;
    const double absolute=g.energy_j+g.mass_kg*cv*reference;
    const double incoming_absolute=in.energy+in.mass*cv*reference;
    const double next=(absolute+incoming_absolute)/(1+gamma*a);
    g.chemical_j=(g.chemical_j+in.chemical)/(1+a);
    g.oxidizer_kg=(g.oxidizer_kg+in.oxygen)/(1+a);
    g.vapor_kg=(g.vapor_kg+in.vapor)/(1+a);
    g.latent_j=(g.latent_j+in.latent)/(1+a);
    g.energy_j=next-g.mass_kg*cv*reference;
    g.temperature_k=next/(g.mass_kg*cv);
    g.pressure_pa=g.mass_kg*R*g.temperature_k/g.free_volume_m3;
    return {in.mass, gamma*a*next-in.mass*cv*reference,
        a*g.chemical_j,a*g.oxidizer_kg,a*g.vapor_kg,a*g.latent_j};
}
FTF_HD inline void boundary(GasState& g, const Parcel& p, double sign) {
    g.ambient_mass_out_kg+=sign*p.mass;
    g.ambient_energy_out_j+=sign*(p.energy+p.latent);
    g.ambient_chemical_out_j+=sign*p.chemical;
    g.ambient_oxidizer_out_kg+=sign*p.oxygen;
    if(sign>0)g.ambient_gross_out_kg+=p.mass;else g.ambient_gross_in_kg+=p.mass;
}
FTF_HD inline void channel(GasChannelState& c,const Parcel& p,double sign,double dt) {
    c.mass_flow_kg_s+=sign*p.mass/dt;
    c.transferred_kg+=sign*p.mass;
    c.transferred_energy_j+=sign*p.energy;
    c.transferred_chemical_j+=sign*p.chemical;
    c.transferred_oxidizer_kg+=sign*p.oxygen;
    c.transferred_vapor_kg+=sign*p.vapor;
    c.transferred_latent_j+=sign*p.latent;
}
}
#undef FTF_HD
