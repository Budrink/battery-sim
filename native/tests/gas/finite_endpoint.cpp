#include "battery_native/gas/transport/finite_endpoint_transfer.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
namespace ep=battery::gas_endpoint;
namespace kg=battery::kawasaki;
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
int main(){try {
    // Analytic reversible two-state tracer resolvent at exact thermal and
    // pressure equilibrium, including unequal volumes and immobile capacity.
    double worst=0.;
    for(double gamma:{1.2,1.287,1.4,1.6666666666666667})for(double v:{.02,.3,.5,.97})
    for(double c:{0.,.5,1000.})for(double h:{0.,1e-5,.1,10.}) {
        ep::Pair p{v,{c,2*c},1.+3*c,gamma};const double energy=(c+v)/p.total_e;
        const auto r=ep::integrate(p,v,energy,h,16);
        require(r.ok,"Equilibrium solve failed");
        const double j=std::sqrt(gamma*std::pow(2./(gamma+1.),(gamma+1.)/(gamma-1.)));
        double decay=1.;for(int k=0;k<16;++k)decay/=1.+h*(2*k+1.)/(16.*16.)*j/(v*(1.-v));
        worst=std::max(worst,std::abs(r.mass.ab-(1.-v)*(1.-decay)));
        worst=std::max(worst,std::abs(r.mass.ba-v*(1.-decay)));
        require(std::abs(r.m-v)<1e-11 && std::abs(r.e-energy)<1e-11,"Equilibrium inventory changed");
    }
    require(worst<2e-9,"Analytic tracer resolvent mismatch");
    // Broad positive LTE states also exercise the safeguarded Newton guess.
    // A failed solve is a test failure, never excluded from the sample set.
    for(int n=1;n<=200;++n) {
        ep::Pair p{.02+.96*ep::uniform(n*7),
            {.1+100.*ep::uniform(n*7+1),.1+100.*ep::uniform(n*7+2)},0.};
        p.total_e=1.+p.c[0]+p.c[1];
        const double m=.02+.96*ep::uniform(n*7+3),e=.02+.96*ep::uniform(n*7+4);
        for(double h:{0.,.001,.1,10.}) {
            const auto r=ep::integrate(p,m,e,h,8);
            require(r.ok,"LTE ensemble contains a rejected solve");
            require(r.mechanical_mass+1e-9>=std::abs(r.m-m),"Conditional flow integral below net transport");
            ep::Pair swapped{1.-p.v,{p.c[1],p.c[0]},p.total_e};
            const auto reverse=ep::integrate(swapped,1.-m,1.-e,h,8);
            require(reverse.ok && std::abs(r.m+reverse.m-1.)<1e-8 &&
                std::abs(r.e+reverse.e-1.)<1e-8,"LTE orientation symmetry failed");
        }
    }
    // Real complete-network failures: near-equal P, unequal T, short local
    // stages. The original unscaled Newton merit exhausted 40 iterations.
    struct Case {double v,m,e,h;};
    const Case cases[]{
        {.046057212769751617,.041301912516939883,.046057275106948431,.0021905897905172985},
        {.046057212769751617,.058044080411510601,.046057212754411873,.0024021527254081449},
        {.95394278723024828,.9547059745494718,.9539427751621707,.0022398911751989031},
        {.82357886736954478,.82396136928266461,.82371425575089774,.00012841609667905152},
        {.50000581150004475,.50154565968240283,.50022674497316932,.00011720532561335437},
        {.50000581150004475,.49777517200795257,.50057034692839142,8.4735750202455883e-5}};
    for(const auto& c:cases) {
        ep::Pair p{c.v,{0.,0.},1.};
        for(int stages:{4,8,16})for(int reverse:{0,1}) {
            const double m=reverse?1.-c.m:c.m,e=reverse?1.-c.e:c.e;
            p.v=reverse?1.-c.v:c.v;
            const auto r=ep::integrate(p,m,e,c.h,stages);
            require(r.ok && ep::probability(r.mass) && ep::probability(r.energy),"Real near-equilibrium regression");
            require(std::abs(m*(1.-r.mass.ab)+(1.-m)*r.mass.ba-r.m)<1e-9,"Mass matrix mismatch");
            require(std::abs(e*(1.-r.energy.ab)+(1.-e)*r.energy.ba-r.e)<1e-9,"Energy matrix mismatch");
        }
    }
    // Recorded full-network CUDA failure: an LTE solid contains almost all
    // pair energy. Raw inventory merit made only 1/128 Newton progress per step.
    {
        ep::Pair p{0.53994654645816309,{3059.8875335293174,0},3060.8875335293174};
        const double m=0.61849139673974585,e=0.9999401045213091,h=6.9772748911019056;
        for(int stages:{4,8,16}){const auto out=ep::integrate(p,m,e,h,stages);
            require(out.ok && ep::probability(out.mass) && ep::probability(out.energy),"LTE inventory-scaled Newton regression");
            require(std::abs((1-out.mass.ab)*m+out.mass.ba*(1-m)-out.m)<1e-10,"LTE mass endpoint disagrees with mean");
            require(std::abs((1-out.energy.ab)*e+out.energy.ba*(1-e)-out.e)<1e-10,"LTE energy endpoint disagrees with mean");
        }
    }
    // Recorded full-network short-stage failure: a zero-flow guess makes
    // q*abs(q) singular despite finite initial pressure difference.
    {
        ep::Pair p{0.45455121802266313,{0.,0.},1.};
        for(double h:{7.436233524956405e-6,1e-6,1e-7}) {
            const auto out=ep::integrate(p,0.4822197162817395,0.42782448291025343,h,4);
            require(out.ok && ep::probability(out.mass) && ep::probability(out.energy),"Short-stage orifice guess regression");
        }
    }
    // Material tracer identity and every extensive ledger, independently of
    // the random draw; zero area must leave all inventories untouched.
    kg::Settings settings;
    for(int seed=0;seed<1024;++seed)for(bool open:{false,true}) {
        kg::Node a{1e-7,.03,1e-7,.01,2.,2e-8},b{3e-6,1.,1e-5,.04,1.,3e-7};
        a.vapor=.1*a.mass;a.latent=10*a.vapor;b.vapor=.1*b.mass;b.latent=10*b.vapor;
        const auto old_a=a,old_b=b;
        kg::Edge edge{0,1,open?1e-7:0.,.7};
        const auto r=ep::transfer(a,b,edge,settings,.025,8,4096,ep::uniform(2*seed),ep::uniform(2*seed+1));
        require(r.ok,"Payload transfer failed");
        const auto fields=[](const kg::Node& n){return std::array{n.mass,n.energy,n.chemical,n.oxidizer,n.vapor,n.latent};};
        const auto aa=fields(a),bb=fields(b),ia=fields(old_a),ib=fields(old_b);
        const std::array currents{r.mass,r.energy,r.chemical,r.oxidizer,r.vapor,r.latent};
        for(int k=0;k<6;++k) {
            require(std::abs(aa[k]+bb[k]-ia[k]-ib[k])<1e-14*(ia[k]+ib[k]),"Extensive balance failed");
            require(std::abs(aa[k]-ia[k]+currents[k])<1e-14*(ia[k]+ib[k]),"Face divergence failed");
            if(!open)require(aa[k]==ia[k] && bb[k]==ib[k],"Blocked pair changed");
        }
        require(std::abs(a.vapor/a.mass-.1)<1e-14 && std::abs(b.vapor/b.mass-.1)<1e-14,"Tracer identity failed");
    }
    std::cout<<"finite endpoint: analytic tracer, equilibrium, real Newton failures, six ledgers passed; error="<<worst<<'\n';
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
