#include "battery_native/gas/transport/finite_endpoint_transfer.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
namespace ep=battery::gas_endpoint;
namespace kg=battery::kawasaki;
void require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
int main(){try{
 kg::Settings s;
 // Pure pressure operator must preserve arbitrary temperatures/tracers at
 // equal pressure. Physical diffusion is intentionally tested separately.
 for(double ta:{300.,600.,1200.})for(double c:{0.,10.,1000.})for(bool mixed:{false,true}){
  kg::Node a,b;a.volume=1e-5;b.volume=3e-5;
  a.mass=101325*a.volume/(s.R*ta);b.mass=101325*b.volume/(s.R*300.);
  a.solid_capacity=c;b.solid_capacity=2*c;
  a.energy=(c+a.mass*s.cv)*ta;b.energy=(2*c+b.mass*s.cv)*300.;
  a.chemical=17.;b.chemical=3.;auto olda=a,oldb=b;
  kg::Edge edge{0,1,1e-6,.7};
  auto r=ep::transfer(a,b,edge,s,.025,4,4096,.2,.7,mixed,true,true);
  require(r.ok,"Equal-pressure solve");
  require(std::abs(a.energy-olda.energy)<1e-10*(1+a.energy),"Equal-P heat leak");
  require(std::abs(a.mass-olda.mass)<1e-11,"Equal-P mass leak");
  require(std::abs(a.chemical-olda.chemical)<1e-6,"Equal-P tracer leak");
 }
 // Preserve an extreme-volume state that the original solver handles;
 // an isolated scalar optimization stalled here on the FP64 rounding floor.
 {ep::Pair p{1e-5,{0.,0.},1.};p.mechanical_only=true;
  auto r=ep::integrate(p,.5,.01,.001,1);
  require(r.ok && ep::probability(r.mass) && ep::probability(r.energy),"Extreme-volume mechanical regression");}
 // Every solve, including mobile-only pairs: check no discarded failures,
 // orientation symmetry, positive transition matrices, and six ledgers.
 double worst_symmetry=0.;
 for(int i=1;i<=300;++i)for(double horizon:{.001,.1,10.}){
  ep::Pair p{.03+.94*ep::uniform(i*7),{0.,0.},1.};
  if(i%2){p.c[0]=100.*ep::uniform(i*7+1);p.c[1]=100.*ep::uniform(i*7+2);p.total_e+=p.c[0]+p.c[1];}
  p.mechanical_only=true;
  double m=.02+.96*ep::uniform(i*7+3),e=.02+.96*ep::uniform(i*7+4);
  auto r=ep::integrate(p,m,e,horizon,8);
  require(r.ok && ep::probability(r.mass) && ep::probability(r.energy),"Mechanical ensemble rejected solve");
  ep::Pair reverse{1-p.v,{p.c[1],p.c[0]},p.total_e};reverse.mechanical_only=true;
  auto rr=ep::integrate(reverse,1-m,1-e,horizon,8);
  require(rr.ok,"Reverse rejected solve");
  worst_symmetry=std::max(worst_symmetry,std::max(std::abs(r.m+rr.m-1),std::abs(r.e+rr.e-1)));
  require(worst_symmetry<1e-8,"Orientation symmetry");
  require(std::abs(m*(1-r.mass.ab)+(1-m)*r.mass.ba-r.m)<1e-8,"Mass matrix");
  require(std::abs(e*(1-r.energy.ab)+(1-e)*r.energy.ba-r.e)<1e-8,"Heat matrix");
 }
 // In a draining donor, E/(C+cv*m)^gamma is invariant for advected cp*T.
 // Backward Euler must approach that analytic relation with stage refinement.
 double errors[3];int k=0;
 for(int stages:{16,32,64}){
  ep::Pair p{.5,{.5,.5},2.};p.mechanical_only=true;
  auto r=ep::integrate(p,.7,.8,.1,stages);require(r.ok,"Adiabatic donor solve");
  errors[k++]=std::abs(r.e/std::pow(p.c[0]+r.m,p.gamma)-.8/std::pow(p.c[0]+.7,p.gamma));
 }
 require(errors[1]<.6*errors[0] && errors[2]<.6*errors[1],"Adiabatic convergence");
 for(int seed=0;seed<512;++seed)for(bool mixed:{false,true}){
  kg::Node a{1e-7,.03,1e-7,.01,2.,2e-8},b{3e-6,1.,1e-5,.04,1.,3e-7};
  a.vapor=.1*a.mass;b.vapor=.1*b.mass;a.latent=10*a.vapor;b.latent=10*b.vapor;
  auto aa=a,bb=b;kg::Edge edge{0,1,1e-7,.7};
  auto r=ep::transfer(a,b,edge,s,.025,4,4096,ep::uniform(2*seed),ep::uniform(2*seed+1),mixed,false,true);
  require(r.ok,"Payload solve");
  auto fields=[](kg::Node n){return std::array{n.mass,n.energy,n.chemical,n.oxidizer,n.vapor,n.latent};};
  auto x=fields(a),y=fields(b),xo=fields(aa),yo=fields(bb);std::array currents{r.mass,r.energy,r.chemical,r.oxidizer,r.vapor,r.latent};
  for(int z=0;z<6;++z){require(std::abs(x[z]+y[z]-xo[z]-yo[z])<1e-14*(xo[z]+yo[z]),"Conservation");
   require(std::abs(x[z]-xo[z]+currents[z])<1e-14*(xo[z]+yo[z]),"Face ledger");}
  require(std::abs(a.vapor/a.mass-.1)<1e-14 && std::abs(b.vapor/b.mass-.1)<1e-14,"Tracer consistency");
 }
 std::cout<<"mechanical endpoint: equal-P zero flux, 900 positive pairs, symmetry="<<worst_symmetry
          <<", donor adiabatic errors="<<errors[0]<<","<<errors[1]<<","<<errors[2]<<", six ledgers PASS\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
