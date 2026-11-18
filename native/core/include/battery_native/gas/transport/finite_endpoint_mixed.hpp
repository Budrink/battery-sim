#pragma once
#include <cmath>
#include "finite_endpoint.hpp"
// Diagnostic only. Local nonlinear backward-Euler stages build a positive
// endpoint transition. Stages are algebraic work inside one pair visit, not
// Kawasaki map revisits. Not the exact finite-parcel Boltzmann process.
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
namespace battery::gas_endpoint_mixed {
using std::isfinite;
struct Pair {
 float v,c[2],total_e;
 float gamma=1.f+287.f/1000.f;
 float sonic=gamma*powf(2.f/(gamma+1.f),(gamma+1.f)/(gamma-1.f));
 float critical=powf(2.f/(gamma+1.f),gamma/(gamma-1.f));
 bool mechanical_only=false; // research constitutive closure; diffusion remains a separate operator
};
struct Matrix {float ab=0.f,ba=0.f;};
struct Flux {float q2,heat,ab,ba,tab,tba;};
HD inline Flux flux(const Pair& p,const float* x,float* dh=nullptr,float* dq2=nullptr) {
 const float gamma=p.gamma;
 const float m=x[0],e=x[1]*p.total_e;
 const float ta=e/(p.c[0]+m),tb=(p.total_e-e)/(p.c[1]+1.f-m);
 const float pa=m*ta/p.v,pb=(1.f-m)*tb/(1.f-p.v);
 const bool forward=pa>=pb;
 const float hi=forward?pa:pb,lo=forward?pb:pa,t=forward?ta:tb,r=lo/hi;
 const float sonic=p.sonic,critical=p.critical;
 const float lr=r>critical?logf(r):0.f;
 const float f2=r<=critical?sonic:2.f*gamma/(gamma-1.f)*expf(2.f/gamma*lr)*(-expm1f((gamma-1.f)/gamma*lr));
 float sab=0.f,sba=0.f,j=0.f;
 if(!p.mechanical_only){
 const float ent=logf(tb/ta)/(gamma-1.f)+logf((1.f-p.v)*m/((1.f-m)*p.v));
 sab=fminf(0.f,ent+gamma/(gamma-1.f)*(ta/tb-1.f));
 sba=fminf(0.f,-ent+gamma/(gamma-1.f)*(tb/ta-1.f));
 j=sqrtf(m*(1.f-m)/(p.v*(1.f-p.v))*sonic*sqrtf(ta*tb)*expf(sab+sba));
 }
 const float large=p.mechanical_only?fabsf(x[2]):.5f*(hypotf(x[2],2.f*j)+fabsf(x[2]));
 const float small=large>0.f?j*(j/large):0.f;
 const float ab=x[2]>=0.f?large:small,ba=x[2]>=0.f?small:large;
 if(dh && dq2){
  const float lm[2][3]={{1.f/m,0.f,0.f},{-1.f/(1.f-m),0.f,0.f}};
  const float lt[2][3]={{-1.f/(p.c[0]+m),1.f/x[1],0.f},{1.f/(p.c[1]+1.f-m),-1.f/(1.f-x[1]),0.f}};
  const float df2=r<=critical?0.f:2.f*gamma/(gamma-1.f)*(2.f/gamma*expf(2.f/gamma*lr)-(gamma+1.f)/gamma*expf((gamma+1.f)/gamma*lr));
  const float hyp=hypotf(x[2],2.f*j);
  for(int k=0;k<3;++k){
   float dl=0.f,ds=0.f;
   if(p.mechanical_only){
    dl=x[2]==0.f?0.f:(x[2]>0.f?1.f:-1.f)*(k==2);
   }else{
   const float de=(lt[1][k]-lt[0][k])/(gamma-1.f)+lm[0][k]-lm[1][k];
   const float dsa=sab<0.f?de+gamma/(gamma-1.f)*ta/tb*(lt[0][k]-lt[1][k]):0.f;
   const float dsb=sba<0.f?-de+gamma/(gamma-1.f)*tb/ta*(lt[1][k]-lt[0][k]):0.f;
   const float lj=.5f*(lm[0][k]+lm[1][k]+.5f*(lt[0][k]+lt[1][k])+dsa+dsb);
   dl=hyp>0.f?.5f*(x[2]/hyp+(x[2]>=0.f?1.f:-1.f))*(k==2)+2.f*j*j/hyp*lj:0.f;
   ds=large>0.f?small*(2.f*lj-dl/large):0.f;
   }
   const float dab=x[2]>=0.f?dl:ds,dba=x[2]>=0.f?ds:dl;
   // At q=0 the upwind enthalpy has one-sided slopes; use their mean
   // as a generalized Newton derivative. The residual remains exactly upwind.
   if(p.mechanical_only && x[2]==0.f){
    dh[k]=gamma*.5f*(ta+tb)*(k==2)/p.total_e;
   }else
   dh[k]=gamma*(ta*(dab+ab*lt[0][k])-tb*(dba+ba*lt[1][k]))/p.total_e;
   int hi_i=forward?0:1,lo_i=1-hi_i;
   const float lph=lm[hi_i][k]+lt[hi_i][k],lpl=lm[lo_i][k]+lt[lo_i][k];
   dq2[k]=(forward?1.f:-1.f)*hi*hi/t*(f2*(2.f*lph-lt[hi_i][k])+df2*(lpl-lph));
  }
 }
 return {(forward?1.f:-1.f)*hi*hi*f2/t,gamma*(ta*ab-tb*ba)/p.total_e,ab,ba,ta,tb};
}
HD inline bool residual(const Pair& p,const float* x,const float* initial,float h,float* r) {
 if(!(x[0]>0.f && x[0]<1.f && x[1]>0.f && x[1]<1.f))return false;
 auto f=flux(p,x);
 r[0]=x[0]-initial[0]+h*x[2];
 r[1]=x[1]-initial[1]+h*f.heat;
 r[2]=x[2]*fabsf(x[2])-f.q2;
 return isfinite(r[0]) && isfinite(r[1]) && isfinite(r[2]);
}
HD inline float norm(const float* r) {return fmaxf(fmaxf(fabsf(r[0]),fabsf(r[1])),fabsf(r[2]));}
HD inline float merit(const float* r,float h) {
 return fmaxf(fmaxf(fabsf(r[0]),fabsf(r[1])),fminf(1.f,h)*fabsf(r[2]));
}
HD inline bool linear(float a[3][4],float* answer) {
 for(int k=0;k<3;++k){int pivot=k;for(int i=k+1;i<3;++i)if(fabsf(a[i][k])>fabsf(a[pivot][k]))pivot=i;
  if(!(fabsf(a[pivot][k])>1e-30f))return false;
  for(int j=k;j<4;++j){float t=a[k][j];a[k][j]=a[pivot][j];a[pivot][j]=t;}
  for(int i=k+1;i<3;++i){float t=a[i][k]/a[k][k];for(int j=k;j<4;++j)a[i][j]-=t*a[k][j];}}
 for(int i=2;i>=0;--i){float v=a[i][3];for(int j=i+1;j<3;++j)v-=a[i][j]*answer[j];answer[i]=v/a[i][i];}return true;
}
HD inline bool solve32(const Pair& p,const float* initial,float h,float* x,int& iterations,float guess=0.f) {
 x[0]=initial[0];x[1]=initial[1];x[2]=guess;
 for(int it=0;it<12;++it){++iterations;float r[3];
#if 1
  // Same residual and Jacobian, one common evaluation of log/exp/flux terms.
  if(!(x[0]>0.f && x[0]<1.f && x[1]>0.f && x[1]<1.f))return false;
  float dh[3],dq2[3];auto f=flux(p,x,dh,dq2);
  r[0]=x[0]-initial[0]+h*x[2];
  r[1]=x[1]-initial[1]+h*f.heat;
  r[2]=x[2]*fabsf(x[2])-f.q2;
  if(!isfinite(r[0]) || !isfinite(r[1]) || !isfinite(r[2]))return false;
#else
  if(!residual(p,x,initial,h,r))return false;
#endif
  if(norm(r)<8e-7f)return true;
  float jac[3][4]{};
#if 0
  float dh[3],dq2[3];flux(p,x,dh,dq2);
#endif
  for(int k=0;k<3;++k){jac[0][k]=(k==0)+h*(k==2);jac[1][k]=(k==1)+h*dh[k];jac[2][k]=2.f*fabsf(x[2])*(k==2)-dq2[k];}
  for(int j=0;j<3;++j)jac[j][3]=-r[j];float delta[3];if(!linear(jac,delta))return false;
  bool accepted=false;
  for(float alpha=1.f;alpha>1e-6f;alpha*=.5f){float y[3]={x[0]+alpha*delta[0],x[1]+alpha*delta[1],x[2]+alpha*delta[2]},rr[3];
   if(residual(p,y,initial,h,rr) && (merit(rr,h)<merit(r,h) ||
      (fabsf(rr[0])<8e-7f && fabsf(rr[1])<8e-7f && norm(rr)<norm(r)))){
    for(int j=0;j<3;++j)x[j]=y[j];accepted=true;break;}}
  if(!accepted)return false;
 }return false;
}
HD inline Matrix compose(Matrix previous,Matrix next) {
 return {next.ab+(1.f-next.ab-next.ba)*previous.ab,
         next.ba+(1.f-next.ab-next.ba)*previous.ba};
}
struct Endpoint {float m,e;Matrix mass,energy;int iterations=0;bool ok=true;int promotions=0;
 float mechanical_mass=0.f;};
HD inline bool solve(const Pair& p,const float* initial,float h,float* x,int& iterations,int& promotions,float guess=0.f){
 if(solve32(p,initial,h,x,iterations,guess))return true;
 // Same local equations on the GPU, not a CPU/hybrid physics fallback.
 // FP32 residual cancellation grows with stiffness. Do not accept an
 // unconverged stage or discard its realization from ensemble statistics.
 ++promotions;
 battery::gas_endpoint::Pair high{p.v,{p.c[0],p.c[1]},p.total_e,p.gamma};
 high.mechanical_only=p.mechanical_only;
 double old[2]={initial[0],initial[1]},answer[3];
 if(!battery::gas_endpoint::solve(high,old,h,answer,iterations,guess) &&
    (guess==0.f || !battery::gas_endpoint::solve(high,old,h,answer,iterations,0.)))return false;
 for(int i=0;i<3;++i)x[i]=float(answer[i]);return true;
}
HD inline Endpoint integrate(Pair p,float m,float e,float horizon,int stages) {
 const float gamma=p.gamma;
 Endpoint out{m,e};
 if(horizon==0.f)return out;
 float guess=0.f;
 for(int i=0;i<stages;++i){
  // Quadratic grading resolves the initial boundary layer without thousands
  // of explicit crossing attempts. Accuracy still needs qualification.
  const float h=horizon*(2.f*i+1.f)/(float(stages)*stages);
  float old[2]={out.m,out.e},x[3];
  if(!solve(p,old,h,x,out.iterations,out.promotions,guess)){out.ok=false;return out;}
#if 1
  // Carry the previous local stage's signed flux only as a Newton guess.
  // Residual tolerance and exact same-equation FP64 correction are unchanged.
  guess=x[2];
#endif
  auto f=flux(p,x);
  out.mechanical_mass+=h*fabsf(x[2]);
  float a=h*f.ab/x[0],b=h*f.ba/(1.f-x[0]);
  out.mass=compose(out.mass,{a/(1.f+a+b),b/(1.f+a+b)});
  a=h*gamma*f.tab*f.ab/(x[1]*p.total_e);b=h*gamma*f.tba*f.ba/((1.f-x[1])*p.total_e);
  out.energy=compose(out.energy,{a/(1.f+a+b),b/(1.f+a+b)});
  out.m=x[0];out.e=x[1];
 }
 return out;
}
HD inline bool probability(Matrix p){return p.ab>=0.f && p.ab<=1.f && p.ba>=0.f && p.ba<=1.f;}
HD inline Endpoint extrapolate(Pair p,float m,float e,float horizon,int stages){
 auto coarse=integrate(p,m,e,horizon,stages),fine=integrate(p,m,e,horizon,2*stages);
 Endpoint result=fine;
 result.m=2.f*fine.m-coarse.m;result.e=2.f*fine.e-coarse.e;
 result.mass={2.f*fine.mass.ab-coarse.mass.ab,2.f*fine.mass.ba-coarse.mass.ba};
 result.energy={2.f*fine.energy.ab-coarse.energy.ab,2.f*fine.energy.ba-coarse.energy.ba};
 result.iterations+=coarse.iterations;
 result.promotions+=coarse.promotions;
 result.mechanical_mass=2.f*fine.mechanical_mass-coarse.mechanical_mass;
 result.ok=fine.ok&&coarse.ok&&probability(result.mass)&&probability(result.energy)&&result.m>0.f&&result.m<1.f&&result.e>0.f&&result.e<1.f&&result.mechanical_mass>=0.f;
 return result;
}
} // namespace battery::gas_endpoint_mixed
#undef HD
