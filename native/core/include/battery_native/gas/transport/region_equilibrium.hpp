#pragma once
#include "battery_native/gas/transport/kawasaki_gas_math.hpp"
#ifdef __CUDACC__
#define REGION_HD __host__ __device__
#else
#define REGION_HD
#endif
namespace battery::gas_region {
constexpr int maximum_members=8;
// Common pressure, distinct material temperatures. U_i includes local solid
// energy; it is NEVER replaced by a common material temperature.
REGION_HD inline bool pressure(int n,const kawasaki::Node* old,const double* energy,double mass,
                               const kawasaki::Settings&s,double* amount,double* temperature){
 double hi=1e300;
 for(int i=0;i<n;++i){if(!(energy[i]>0&&old[i].solid_capacity>0&&old[i].volume>0))return false;hi=fmin(hi,energy[i]/(s.cv*old[i].volume));}
 double lo=0.,x=mass;
 double compliance=0.;for(int i=0;i<n;++i)compliance+=old[i].volume*old[i].solid_capacity/energy[i];
 x=fmin(hi*.5,mass/compliance);
 for(int k=0;k<64;++k){double sum=0.,slope=0.;
  for(int i=0;i<n;++i){double v=old[i].volume,c=old[i].solid_capacity,u=energy[i],den=u-s.cv*x*v;sum+=x*v*c/den;slope+=v*c*u/(den*den);}
  if(fabs(sum-mass)<=2e-14*mass)break;
  if(sum>mass)hi=x;else lo=x;double next=x-(sum-mass)/slope;
  if(!(next>lo&&next<hi))next=(lo+hi)*.5;if(next==x)break;x=next;
 }
 double total=0.;int largest=0;
 for(int i=0;i<n;++i){temperature[i]=(energy[i]-s.cv*x*old[i].volume)/old[i].solid_capacity;amount[i]=x*old[i].volume/temperature[i];total+=amount[i];if(amount[i]>amount[largest])largest=i;}
 if(fabs(total-mass)>1e-11*mass)return false;
 amount[largest]+=mass-total;return amount[largest]>0;
}
// External six-field increments are oriented INTO each fine member. Interior
// membranes have no separate inventory: transit mass determines their enthalpy
// transfer, with opposite ledger entries. A bounded tree supplies explicit paths.
REGION_HD inline bool project(int n,const kawasaki::Node* old,const int* parent,const double ext[][6],
                              const kawasaki::Node& total,const kawasaki::Settings&s,
                              kawasaki::Node* out,double internal[][6],int* iterations=nullptr){
 if(n<2||n>maximum_members||!(total.mass>0))return false;
 double base[maximum_members],u[maximum_members],m[maximum_members],t[maximum_members],flow[maximum_members];
 for(int i=0;i<n;++i){base[i]=old[i].energy+ext[i][1];u[i]=base[i];}
 bool converged=false;
 for(int k=0;k<32;++k){if(!pressure(n,old,u,total.mass,s,m,t))return false;
  for(int i=0;i<n;++i)flow[i]=m[i]-old[i].mass-ext[i][0];
  for(int i=n-1;i>0;--i){if(parent[i]<0||parent[i]>=i)return false;flow[parent[i]]+=flow[i];}
  double update[maximum_members];for(int i=0;i<n;++i)update[i]=base[i];
  for(int i=n-1;i>0;--i){int p=parent[i],d=flow[i]>0?p:i;double temp=.5*(kawasaki::temperature(old[d],s)+t[d]);double heat=flow[i]*(s.cv+s.R)*temp;update[i]+=heat;update[p]-=heat;}
  double defect=0.;for(int i=0;i<n;++i){defect=fmax(defect,fabs(update[i]-u[i])/fmax(1.,fabs(u[i])));u[i]=update[i];}
  if(iterations)*iterations=k+1;
  if(defect<2e-13){converged=true;break;}
 }
 if(!converged||!pressure(n,old,u,total.mass,s,m,t))return false;
 for(int i=0;i<n;++i){out[i]=old[i];out[i].mass=m[i];out[i].energy=u[i];double f=m[i]/total.mass;
  out[i].chemical=total.chemical*f;out[i].oxidizer=total.oxidizer*f;out[i].vapor=total.vapor*f;out[i].latent=total.latent*f;
  double a[6]{out[i].mass-old[i].mass,out[i].energy-old[i].energy,out[i].chemical-old[i].chemical,out[i].oxidizer-old[i].oxidizer,out[i].vapor-old[i].vapor,out[i].latent-old[i].latent};
  for(int f0=0;f0<6;++f0)internal[i][f0]=a[f0]-ext[i][f0];
 }
 for(int i=n-1;i>0;--i)for(int f=0;f<6;++f)internal[parent[i]][f]+=internal[i][f];
 return true;
}
}
#undef REGION_HD
