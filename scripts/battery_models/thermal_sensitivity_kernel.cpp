#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
constexpr int M=35;
struct Y {double d=0,b=0;std::array<double,M> sd{},sb{};};
struct Rate {
 double a,b,d0,f,it,rp,w,k,g,q,c,fm,rm;
 const double *dc,*df;int m;
};
Y rhs(const Y& y,const Rate& r){
 Y o;const double u=y.d+y.b+r.d0,A=1-y.d-y.b,s=y.d+r.w*y.b,v=1-y.d;
 if(u<=0||s<0||v<=0){o.d=o.b=NAN;return o;}
 const double F=std::pow(s,r.g),Fs=s>0?r.g*std::pow(s,r.g-1):r.g==1?1:0;
 const double alpha=r.a*r.q+r.c,beta=r.b*r.q+r.c*r.k*r.b/r.a;
 const double H=alpha/u+beta*F,G=H*A,shape=std::pow(v,r.rp);
 const double fix=r.f*r.it*r.fm,rec=(1-r.f)*r.it*shape*r.rm;
 const double GD=(-alpha/(u*u)+beta*Fs)*A-H;
 const double GB=(-alpha/(u*u)+beta*Fs*r.w)*A-H;
 const double recD=-rec*r.rp/v;
 o.d=fix*y.b;o.b=G-(fix+rec)*y.b;
 for(int j=0;j<r.m;++j){
  // coefficient rows: a,b,d0,f,it,rp,w,k,g; forcing: q,c,fm,rm.
  auto dc=[&](int i){return r.dc[i*r.m+j];};auto df=[&](int i){return r.df[i*r.m+j];};
  const double da=dc(0),db=dc(1),dd0=dc(2),dff=dc(3),dit=dc(4);
  const double al=da*r.q+r.a*df(0)+df(1);
  const double be=db*r.q+r.b*df(0)+df(1)*r.k*r.b/r.a+r.c*dc(7)*r.b/r.a+r.c*r.k*db/r.a-r.c*r.k*r.b*da/(r.a*r.a);
  const double fder=Fs*y.b*dc(6)+(s>0?F*std::log(s)*dc(8):0);
  const double gj=(al/u-alpha*dd0/(u*u)+be*F+beta*fder)*A;
  const double fj=(dff*r.it+r.f*dit)*r.fm+r.f*r.it*df(2);
  const double rj=(-dff*r.it+(1-r.f)*dit)*shape*r.rm+rec*std::log(v)*dc(5)+(1-r.f)*r.it*shape*df(3);
  o.sd[j]=fix*y.sb[j]+fj*y.b;
  o.sb[j]=(GD-recD*y.b)*y.sd[j]+(GB-fix-rec)*y.sb[j]+gj-(fj+rj)*y.b;
 }
 return o;
}
Y plus(const Y& y,const Y& k,double h,int m){Y z;z.d=y.d+h*k.d;z.b=y.b+h*k.b;for(int j=0;j<m;++j){z.sd[j]=y.sd[j]+h*k.sd[j];z.sb[j]=y.sb[j]+h*k.sb[j];}return z;}
Y rk(const Y& y,double h,const Rate&r){auto a=rhs(y,r),b=rhs(plus(y,a,h/2,r.m),r),c=rhs(plus(y,b,h/2,r.m),r),d=rhs(plus(y,c,h,r.m),r);Y o;
 o.d=y.d+h*(a.d+2*b.d+2*c.d+d.d)/6;o.b=y.b+h*(a.b+2*b.b+2*c.b+d.b)/6;
 for(int j=0;j<r.m;++j){o.sd[j]=y.sd[j]+h*(a.sd[j]+2*b.sd[j]+2*c.sd[j]+d.sd[j])/6;o.sb[j]=y.sb[j]+h*(a.sb[j]+2*b.sb[j]+2*c.sb[j]+d.sb[j])/6;}return o;}
bool valid(const Y&y,const Y&old,int m){if(!std::isfinite(y.d)||!std::isfinite(y.b)||y.d<old.d||y.b<0||y.d+y.b>1)return false;for(int j=0;j<m;++j)if(!std::isfinite(y.sd[j])||!std::isfinite(y.sb[j]))return false;return true;}
extern "C" int sensitivity(std::size_t n,int m,const double*dt,const double*forcing,const double*df,const double*co,const double*dc,double tol,double stol,const long*indices,std::size_t count,double*out){
 if(m<1||m>M||tol<=0||stol<=0||count==0)return 1;
 Y y;std::size_t next=0;
 auto write=[&](std::size_t i){while(next<count&&indices[next]==(long)i){double*p=out+next*(2+2*m);p[0]=y.d;p[1]=y.b;for(int j=0;j<m;++j){p[2+j]=y.sd[j];p[2+m+j]=y.sb[j];}++next;}};
 write(0);
 for(std::size_t i=0;i<n;++i){
  if(dt[i]<=0)return 2;
  const double *f=forcing+4*i;
  Rate r{co[0],co[1],co[2],co[3],co[4],co[5],co[6],co[7],co[8],f[0],f[1],f[2],f[3],dc,df+4*m*i,m};
  double t=0,h=dt[i];int attempts=0;
  while(t<dt[i]){
   if(++attempts>100000)return 3;h=std::min(h,dt[i]-t);
   auto full=rk(y,h,r),half=rk(y,h/2,r),fine=rk(half,h/2,r);
   double err=std::max(std::abs(fine.d-full.d)/(15*tol*(.001+std::abs(fine.d))),std::abs(fine.b-full.b)/(15*tol*(.001+std::abs(fine.b))));
   for(int j=0;j<m;++j)err=std::max({err,std::abs(fine.sd[j]-full.sd[j])/(15*stol*(.001+std::abs(fine.sd[j]))),std::abs(fine.sb[j]-full.sb[j])/(15*stol*(.001+std::abs(fine.sb[j])))});
   if(!valid(full,y,m)||!valid(half,y,m)||!valid(fine,half,m)||!std::isfinite(err))err=INFINITY;
   if(err<=1){y=fine;t+=h;}
   h*=std::isfinite(err)?std::clamp(.9*std::pow(std::max(err,1e-12),-.2),.1,3.):.1;
   if(h<1e-14*dt[i]&&t<dt[i])return 4;
  }
  write(i+1);
 }
 return next==count?0:5;
}
