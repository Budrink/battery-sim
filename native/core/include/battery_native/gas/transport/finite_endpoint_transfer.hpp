#pragma once
#include "finite_endpoint_mixed.hpp"
#include "kawasaki_gas_math.hpp"

#ifdef __CUDACC__
#define FEP_HD __host__ __device__
#else
#define FEP_HD
#endif
namespace battery::gas_endpoint {
// Numerical controls only. The endpoint law is the infinitesimal-parcel mean;
// stratified rounding is not a claim about molecular fluctuation statistics.
struct Transfer {
    double mass=0., energy=0., chemical=0., oxidizer=0., vapor=0., latent=0.;
    double gross_mass=0., conditional_mechanical_mass=0.;
    int iterations=0, promotions=0, visits=0;
    bool ok=true;
    // Endpoint fractions permit conservative prolongation to fine inventories.
    double mass_ab=0.,mass_ba=0.,energy_ab=0.,energy_ba=0.;
};
FEP_HD inline Endpoint transition(const kawasaki::Node& a,const kawasaki::Node& b,
    const kawasaki::Edge& edge,const kawasaki::Settings& settings,double dt,int stages,
    bool mixed,int& promotions,bool mechanical_only=false) {
    const double mass=a.mass+b.mass,energy=a.energy+b.energy,volume=a.volume+b.volume;
    const double temperature=energy/(a.solid_capacity+b.solid_capacity+settings.cv*mass);
    Pair p{a.volume/volume,{a.solid_capacity/(settings.cv*mass),b.solid_capacity/(settings.cv*mass)},
           1.+(a.solid_capacity+b.solid_capacity)/(settings.cv*mass),1.+settings.R/settings.cv};
    p.mechanical_only=mechanical_only;
    const double ma=a.mass/mass,ea=a.energy/energy;
    const double h=edge.stencil_weight*edge.cd*edge.area*sqrt(settings.R*temperature)/
        (volume*sqrt(edge.hydraulic_resistance_factor))*dt;
    // Avoid rounding a small receiver to zero in normalized FP32 coordinates.
    // FP64 uses the same equations, not a different physical fallback.
    if(mixed && ma>1e-4 && ma<1.-1e-4 && ea>1e-4 && ea<1.-1e-4 &&
       p.v>1e-4 && p.v<1.-1e-4 && p.total_e<1e5) {
        gas_endpoint_mixed::Pair fp{float(p.v),{float(p.c[0]),float(p.c[1])},float(p.total_e),float(p.gamma)};
        fp.mechanical_only=mechanical_only;
        const auto f=gas_endpoint_mixed::integrate(fp,float(ma),float(ea),float(h),stages);
        promotions+=f.promotions;
        if(f.ok && gas_endpoint_mixed::probability(f.mass) && gas_endpoint_mixed::probability(f.energy))
            return {f.m,f.e,{f.mass.ab,f.mass.ba},{f.energy.ab,f.energy.ba},f.iterations,true,f.mechanical_mass};
        ++promotions;
    }
    return integrate(p,ma,ea,h,stages);
}
FEP_HD inline double sampled_fraction(double p,double inventory,double quantum,double u) {
    return fraction(p,ceil(inventory/quantum),u);
}
FEP_HD inline Transfer transfer(kawasaki::Node& a,kawasaki::Node& b,const kawasaki::Edge& edge,
    const kawasaki::Settings& settings,double dt,int stages,int packets,
    double u,double v,bool mixed=true,bool mean_only=false,bool mechanical_only=false) {
    Transfer out;
    if(!(edge.area>0. && edge.cd>0.) || dt==0.)return out;
    if(!(dt>0. && stages>0 && packets>0 && a.mass>0. && b.mass>0. &&
         a.energy>0. && b.energy>0. && a.volume>0. && b.volume>0.)) {out.ok=false;return out;}
    const auto result=transition(a,b,edge,settings,dt,stages,mixed,out.promotions,mechanical_only);
    out.iterations=result.iterations;
    if(!result.ok || !probability(result.mass) || !probability(result.energy)) {out.ok=false;return out;}
    out.visits=1;
    out.conditional_mechanical_mass=result.mechanical_mass*(a.mass+b.mass);
    const double qm=fmin(a.mass,b.mass)/packets,qe=fmin(a.energy,b.energy)/packets;
    const double ab=mean_only?result.mass.ab:sampled_fraction(result.mass.ab,a.mass,qm,u);
    const double ba=mean_only?result.mass.ba:sampled_fraction(result.mass.ba,b.mass,qm,v);
    const double ae=mean_only?result.energy.ab:sampled_fraction(result.energy.ab,a.energy,qe,u);
    const double be=mean_only?result.energy.ba:sampled_fraction(result.energy.ba,b.energy,qe,v);
    out.mass_ab=ab;out.mass_ba=ba;out.energy_ab=ae;out.energy_ba=be;
    auto x=a,y=b;
    // Identical donor mass counts advect every material inventory. The energy
    // matrix integrates cp*T crossing flux, including the immobile LTE capacity.
    const auto move=[](double& x,double& y,double ab,double ba) {
        const double forward=x*ab,reverse=y*ba;
        x=(x-forward)+reverse;y=(y-reverse)+forward;
        return forward-reverse;
    };
    out.gross_mass=a.mass*ab+b.mass*ba;
    out.mass=move(x.mass,y.mass,ab,ba);out.energy=move(x.energy,y.energy,ae,be);
    out.chemical=move(x.chemical,y.chemical,ab,ba);out.oxidizer=move(x.oxidizer,y.oxidizer,ab,ba);
    out.vapor=move(x.vapor,y.vapor,ab,ba);out.latent=move(x.latent,y.latent,ab,ba);
    out.ok=x.mass>0. && y.mass>0. && x.energy>0. && y.energy>0. &&
        isfinite(x.energy) && isfinite(y.energy) && isfinite(x.mass) && isfinite(y.mass);
    if(out.ok){a=x;b=y;}
    return out;
}
} // namespace battery::gas_endpoint
#undef FEP_HD
