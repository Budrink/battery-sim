#pragma once
#include <cmath>
// Candidate numerical operator, not enabled by default.
// Derived from archived gas-finite-endpoint-20261115/source/operator.cuh.
// Diagnostic only. Local nonlinear backward-Euler stages build a positive
// endpoint transition. Stages are algebraic work inside one pair visit, not
// Kawasaki map revisits. Not the exact finite-parcel Boltzmann process.
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
namespace battery::gas_endpoint {
using std::isfinite;
struct Pair {
 double v,c[2],total_e;
 double gamma=1.+287./1000.;
 // R/cv is constant within a visit. With a runtime gas model these powers
 // must be cached explicitly, rather than recomputed in every Newton trial.
 double sonic=gamma*pow(2./(gamma+1.),(gamma+1.)/(gamma-1.));
 double critical=pow(2./(gamma+1.),gamma/(gamma-1.));
 bool mechanical_only=false; // research constitutive closure; diffusion remains a separate operator
};
struct Matrix {double ab=0.,ba=0.;};
struct Flux {double q2,heat,ab,ba,tab,tba;};
HD inline Flux flux(const Pair& p,const double* x,double* dh=nullptr,double* dq2=nullptr) {
 const double gamma=p.gamma;
 const double m=x[0],e=x[1]*p.total_e;
 const double ta=e/(p.c[0]+m),tb=(p.total_e-e)/(p.c[1]+1.-m);
 const double pa=m*ta/p.v,pb=(1.-m)*tb/(1.-p.v);
 const bool forward=pa>=pb;
 const double hi=forward?pa:pb,lo=forward?pb:pa,t=forward?ta:tb,r=lo/hi;
 const double sonic=p.sonic,critical=p.critical;
 const double lr=r>critical?log(r):0.;
 const double f2=r<=critical?sonic:2.*gamma/(gamma-1.)*exp(2./gamma*lr)*(-expm1((gamma-1.)/gamma*lr));
 double sab=0.,sba=0.,j=0.;
 if(!p.mechanical_only){
 const double ent=log(tb/ta)/(gamma-1.)+log((1.-p.v)*m/((1.-m)*p.v));
 sab=fmin(0.,ent+gamma/(gamma-1.)*(ta/tb-1.));
 sba=fmin(0.,-ent+gamma/(gamma-1.)*(tb/ta-1.));
 j=sqrt(m*(1.-m)/(p.v*(1.-p.v))*sonic*sqrt(ta*tb)*exp(sab+sba));
 }
 const double large=p.mechanical_only?fabs(x[2]):.5*(hypot(x[2],2.*j)+fabs(x[2]));
 const double small=large>0.?j*(j/large):0.;
 const double ab=x[2]>=0.?large:small,ba=x[2]>=0.?small:large;
 if(dh && dq2){
  const double lm[2][3]={{1./m,0.,0.},{-1./(1.-m),0.,0.}};
  const double lt[2][3]={{-1./(p.c[0]+m),1./x[1],0.},{1./(p.c[1]+1.-m),-1./(1.-x[1]),0.}};
  const double df2=r<=critical?0.:2.*gamma/(gamma-1.)*(2./gamma*exp(2./gamma*lr)-(gamma+1.)/gamma*exp((gamma+1.)/gamma*lr));
  const double hyp=hypot(x[2],2.*j);
  for(int k=0;k<3;++k){
   double dl=0.,ds=0.;
   if(p.mechanical_only){
    dl=x[2]==0.?0.:(x[2]>0.?1.:-1.)*(k==2);
   }else{
   const double de=(lt[1][k]-lt[0][k])/(gamma-1.)+lm[0][k]-lm[1][k];
   const double dsa=sab<0.?de+gamma/(gamma-1.)*ta/tb*(lt[0][k]-lt[1][k]):0.;
   const double dsb=sba<0.?-de+gamma/(gamma-1.)*tb/ta*(lt[1][k]-lt[0][k]):0.;
   const double lj=.5*(lm[0][k]+lm[1][k]+.5*(lt[0][k]+lt[1][k])+dsa+dsb);
   dl=hyp>0.?.5*(x[2]/hyp+(x[2]>=0.?1.:-1.))*(k==2)+2.*j*j/hyp*lj:0.;
   ds=large>0.?small*(2.*lj-dl/large):0.;
   }
   const double dab=x[2]>=0.?dl:ds,dba=x[2]>=0.?ds:dl;
   // At q=0 the upwind enthalpy has one-sided slopes; use their mean
   // as a generalized Newton derivative. The residual remains exactly upwind.
   if(p.mechanical_only && x[2]==0.){
    dh[k]=gamma*.5*(ta+tb)*(k==2)/p.total_e;
   }else
   dh[k]=gamma*(ta*(dab+ab*lt[0][k])-tb*(dba+ba*lt[1][k]))/p.total_e;
   int hi_i=forward?0:1,lo_i=1-hi_i;
   const double lph=lm[hi_i][k]+lt[hi_i][k],lpl=lm[lo_i][k]+lt[lo_i][k];
   dq2[k]=(forward?1.:-1.)*hi*hi/t*(f2*(2.*lph-lt[hi_i][k])+df2*(lpl-lph));
  }
 }
 return {(forward?1.:-1.)*hi*hi*f2/t,gamma*(ta*ab-tb*ba)/p.total_e,ab,ba,ta,tb};
}
HD inline bool residual(const Pair& p,const double* x,const double* initial,double h,double* r) {
 if(!(x[0]>0. && x[0]<1. && x[1]>0. && x[1]<1.))return false;
 auto f=flux(p,x);
 r[0]=x[0]-initial[0]+h*x[2];
 r[1]=x[1]-initial[1]+h*f.heat;
 r[2]=x[2]*fabs(x[2])-f.q2;
 return isfinite(r[0]) && isfinite(r[1]) && isfinite(r[2]);
}
HD inline double norm(const double* r) {return fmax(fmax(fabs(r[0]),fabs(r[1])),fabs(r[2]));}
// The algebraic orifice residual has flux-squared units, unlike the two
// inventory residuals. At a short local stage an unscaled merit function
// stalls at q=0 near equal pressure with unequal temperatures: a useful Newton
// direction first increases q^2 while removing the heat defect. Scale ONLY
// line-search merit; final acceptance still checks every original equation.
// Weight inventory defects by the smaller initial donor stock in line search.
// LTE pairs may put almost all total energy in the immobile solid; ignoring
// the tiny mobile receiver forced tiny Newton steps and exhausted the budget.
// The final residual tolerances and physical equations remain unchanged.
HD inline double merit(const double* r,double h,const double* initial,bool relative) {
 if(!relative)return fmax(fmax(fabs(r[0]),fabs(r[1])),fmin(1.,h)*fabs(r[2]));
 return fmax(fmax(fabs(r[0])/fmin(initial[0],1.-initial[0]),
                  fabs(r[1])/fmin(initial[1],1.-initial[1])),fmin(1.,h)*fabs(r[2]));
}
HD inline bool linear(double a[3][4],double* answer) {
 for(int k=0;k<3;++k){int pivot=k;for(int i=k+1;i<3;++i)if(fabs(a[i][k])>fabs(a[pivot][k]))pivot=i;
  if(!(fabs(a[pivot][k])>1e-30))return false;
  for(int j=k;j<4;++j){double t=a[k][j];a[k][j]=a[pivot][j];a[pivot][j]=t;}
  for(int i=k+1;i<3;++i){double t=a[i][k]/a[k][k];for(int j=k;j<4;++j)a[i][j]-=t*a[k][j];}}
 for(int i=2;i>=0;--i){double v=a[i][3];for(int j=i+1;j<3;++j)v-=a[i][j]*answer[j];answer[i]=v/a[i][i];}return true;
}
HD inline bool solve_mode(const Pair& p,const double* initial,double h,double* x,int& iterations,double guess,bool relative) {
 x[0]=initial[0];x[1]=initial[1];x[2]=guess;
 for(int it=0;it<40;++it){++iterations;
  if(!(x[0]>0. && x[0]<1. && x[1]>0. && x[1]<1.))return false;
  double r[3],dh[3],dq2[3];const auto f=flux(p,x,dh,dq2);
  r[0]=x[0]-initial[0]+h*x[2];r[1]=x[1]-initial[1]+h*f.heat;
  r[2]=x[2]*fabs(x[2])-f.q2;
  if(!isfinite(r[0]) || !isfinite(r[1]) || !isfinite(r[2]))return false;
  if(norm(r)<2e-11)return true;
  double jac[3][4]{};
  for(int k=0;k<3;++k){jac[0][k]=(k==0)+h*(k==2);jac[1][k]=(k==1)+h*dh[k];jac[2][k]=2.*fabs(x[2])*(k==2)-dq2[k];}
  for(int j=0;j<3;++j)jac[j][3]=-r[j];double delta[3];if(!linear(jac,delta))return false;
  bool accepted=false;
  for(double alpha=1.;alpha>1e-8;alpha*=.5){double y[3]={x[0]+alpha*delta[0],x[1]+alpha*delta[1],x[2]+alpha*delta[2]},rr[3];
   // Once inventories are at roundoff, their scaled merit can no longer
   // decrease. Still permit a step improving the original physical residual
   // while both inventory equations remain inside the unchanged tolerance.
   if(residual(p,y,initial,h,rr) && (merit(rr,h,initial,relative)<merit(r,h,initial,relative) ||
      (fabs(rr[0])<2e-11 && fabs(rr[1])<2e-11 && norm(rr)<norm(r)))){
    for(int j=0;j<3;++j)x[j]=y[j];accepted=true;break;}}
  if(!accepted)return false;
 }return false;
}
// Both searches solve identical equations. Preserve the original successful
// path; retry from the same initial state with donor-relative merit only when
// that search fails. No weakened tolerance or altered physical interval.
HD inline bool solve(const Pair& p,const double* initial,double h,double* x,int& iterations,double guess=0.) {
 if(solve_mode(p,initial,h,x,iterations,guess,false) ||
    solve_mode(p,initial,h,x,iterations,guess,true))return true;
 // At very short stages, q=0 has a vanishing q*abs(q) derivative even when
 // the initial pressure difference is finite. Try the physical initial
 // orifice flux as a Newton GUESS; the accepted endpoint still solves the
 // same implicit equations and is tested against the original tolerance.
 const double start[3]={initial[0],initial[1],0.};
 const double q2=flux(p,start).q2;
 const double orifice_guess=copysign(sqrt(fabs(q2)),q2);
 if(orifice_guess==guess)return false;
 return solve_mode(p,initial,h,x,iterations,orifice_guess,false) ||
        solve_mode(p,initial,h,x,iterations,orifice_guess,true);
}
HD inline Matrix compose(Matrix previous,Matrix next) {
 return {next.ab+(1.-next.ab-next.ba)*previous.ab,
         next.ba+(1.-next.ab-next.ba)*previous.ba};
}
struct Endpoint {
 double m,e;Matrix mass,energy;int iterations=0;bool ok=true;
 double mechanical_mass=0.; // integral of |conditional mean q|, not MC noise
};
HD inline Endpoint integrate(Pair p,double m,double e,double horizon,int stages) {
 const double gamma=p.gamma;
 Endpoint out{m,e};
 if(horizon==0.)return out;
 double guess=0.;
 for(int i=0;i<stages;++i){
  // Quadratic grading resolves the initial boundary layer without thousands
  // of explicit crossing attempts. Accuracy still needs qualification.
  const double h=horizon*(2.*i+1.)/(double(stages)*stages);
  double old[2]={out.m,out.e},x[3];
  // A previous-stage guess is only an algebraic optimization. If it leaves
  // Newton's basin, restart the SAME stage from zero flow before rejecting it.
  if(!solve(p,old,h,x,out.iterations,guess) &&
     (guess==0. || !solve(p,old,h,x,out.iterations,0.))){out.ok=false;return out;}
  guess=x[2];
  out.mechanical_mass+=h*fabs(x[2]);
  auto f=flux(p,x);
  double a=h*f.ab/x[0],b=h*f.ba/(1.-x[0]);
  out.mass=compose(out.mass,{a/(1.+a+b),b/(1.+a+b)});
  a=h*gamma*f.tab*f.ab/(x[1]*p.total_e);b=h*gamma*f.tba*f.ba/((1.-x[1])*p.total_e);
  out.energy=compose(out.energy,{a/(1.+a+b),b/(1.+a+b)});
  out.m=x[0];out.e=x[1];
 }
 return out;
}
HD inline bool probability(Matrix p){return p.ab>=0. && p.ab<=1. && p.ba>=0. && p.ba<=1.;}
HD inline Endpoint extrapolate(Pair p,double m,double e,double horizon,int stages){
 auto coarse=integrate(p,m,e,horizon,stages),fine=integrate(p,m,e,horizon,2*stages);
 Endpoint result=fine;
 result.m=2.*fine.m-coarse.m;result.e=2.*fine.e-coarse.e;
 result.mass={2.*fine.mass.ab-coarse.mass.ab,2.*fine.mass.ba-coarse.mass.ba};
 result.energy={2.*fine.energy.ab-coarse.energy.ab,2.*fine.energy.ba-coarse.energy.ba};
 result.iterations+=coarse.iterations;
 result.mechanical_mass=2.*fine.mechanical_mass-coarse.mechanical_mass;
 result.ok=fine.ok&&coarse.ok&&probability(result.mass)&&probability(result.energy)&&result.m>0.&&result.m<1.&&result.e>0.&&result.e<1.&&result.mechanical_mass>=0.;
 return result;
}
HD inline double uniform(unsigned long long z){z+=0x9e3779b97f4a7c15ULL;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;z^=z>>31;return (double(z>>12)+.5)*0x1p-52;}
// Randomly shifted stratified endpoint counts. O(1), even if the two source
// inventories differ by orders of magnitude. New numerical noise law.
HD inline double fraction(double probability,double count,double shift){return floor(probability*count+shift)/count;}
HD inline double sample(Matrix p,double a,double b,double quantum,double u,double v){
 double na=ceil(a/quantum),nb=ceil(b/quantum);
 return a-a*fraction(p.ab,na,u)+b*fraction(p.ba,nb,v);
}
} // namespace battery::gas_endpoint
#undef HD
