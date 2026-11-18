#pragma once
#include "kawasaki_gas_math.hpp"
#ifdef __CUDACC__
#define REGION_EP_HD __host__ __device__
#else
#define REGION_EP_HD
#endif
namespace battery::gas_region {
// Actual energy, gas-mass-weighted temperature and the corresponding effective
// immobile capacity define a coarse proxy. Fine physical capacities stay intact.
REGION_EP_HD inline kawasaki::Node endpoint_total(int n,const kawasaki::Node* a,const kawasaki::Settings& s){
 if(n==1)return a[0];kawasaki::Node out{};double mt=0.,solid_energy=0.;
 for(int i=0;i<n;++i){double t=kawasaki::temperature(a[i],s);out.mass+=a[i].mass;out.energy+=a[i].energy;out.volume+=a[i].volume;out.chemical+=a[i].chemical;out.oxidizer+=a[i].oxidizer;out.vapor+=a[i].vapor;out.latent+=a[i].latent;mt+=a[i].mass*t;solid_energy+=a[i].solid_capacity*t;}
 out.solid_capacity=solid_energy/(mt/out.mass);return out;
}
// One endpoint of a simultaneous TWO-WAY transition. Material fractions are
// shared by gas and every species; energy has its own positive transition.
// A zero NET mass flux may still carry heat/species. No common P is imposed.
REGION_EP_HD inline bool endpoint_packet(int n,const kawasaki::Node* old,double fm,double fe,
 const double* incoming,kawasaki::Node* out){
 if(n<1||n>8||!(fm>=0.&&fm<=1.&&fe>=0.&&fe<=1.))return false;
 double volume=0.;int anchor=0;for(int i=0;i<n;++i){volume+=old[i].volume;if(old[i].volume>old[anchor].volume)anchor=i;out[i]=old[i];}
 if(!(volume>0.))return false;
 double values[8][6],remaining[6];for(int f=0;f<6;++f){if(!(incoming[f]>=0.&&incoming[f]<1e300))return false;remaining[f]=incoming[f];}
 for(int i=0;i<n;++i){double a[6]{old[i].mass,old[i].energy,old[i].chemical,old[i].oxidizer,old[i].vapor,old[i].latent};
  for(int f=0;f<6;++f)values[i][f]=a[f]*(1.-(f==1?fe:fm));
  if(i!=anchor)for(int f=0;f<6;++f){double q=incoming[f]*(old[i].volume/volume);values[i][f]+=q;remaining[f]-=q;}}
 for(int f=0;f<6;++f)values[anchor][f]+=remaining[f];
 for(int i=0;i<n;++i){for(int f=0;f<6;++f)if(!(values[i][f]>=0.&&values[i][f]<1e300))return false;
  if(!(values[i][0]>0.&&values[i][1]>0.))return false;
  out[i].mass=values[i][0];out[i].energy=values[i][1];out[i].chemical=values[i][2];out[i].oxidizer=values[i][3];out[i].vapor=values[i][4];out[i].latent=values[i][5];}
 return true;
}
}
#undef REGION_EP_HD
