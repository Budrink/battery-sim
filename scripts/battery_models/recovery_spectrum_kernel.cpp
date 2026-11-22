// Research-only finite-stock recovery spectrum. No heat/charge source.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
namespace {
using State=std::array<double,4>; // persistent, three recovering cohorts
struct Rates { const double* c; double q,cal,fix,rec; };
State rhs(State s,const Rates& r) {
    const auto c=r.c;
    const double l=s[1]+s[2]+s[3], d=s[0]+l, a=1-d;
    if(d+c[2]<=0 || s[0]>1) return {NAN,NAN,NAN,NAN};
    const double feedback=std::pow(s[0]+c[9]*l,c[7]);
    const double gen=((c[0]/(d+c[2])+c[1]*feedback)*r.q+
        r.cal*(1/(d+c[2])+(c[8] ? c[10]*c[1]/c[0]*feedback:0)))*a;
    const double recovery=std::pow(1-s[0],c[5]);
    constexpr double weights[]{.25,.5,.25};
    State result{};
    for(int k=0;k<3;++k) {
        const double rate=c[4]*std::exp((1-k)*c[11]);
        const double fixed=c[3]*rate*r.fix*s[k+1];
        const double recovered=(1-c[3])*rate*r.rec*recovery*s[k+1];
        result[0]+=fixed;
        result[k+1]=weights[k]*gen-fixed-recovered;
    }
    return result;
}
State plus(State a,State b,double h) {
    for(int k=0;k<4;++k) a[k]+=h*b[k];
    return a;
}
State rk4(State s,double h,const Rates& r) {
    auto a=rhs(s,r),b=rhs(plus(s,a,h/2),r),c=rhs(plus(s,b,h/2),r),d=rhs(plus(s,c,h),r);
    for(int k=0;k<4;++k) s[k]+=h*(a[k]+2*b[k]+2*c[k]+d[k])/6;
    return s;
}
bool valid(State s,State previous) {
    double sum=0;
    for(double v:s) { if(!std::isfinite(v) || v<0) return false; sum+=v; }
    return s[0]>=previous[0] && sum<=1;
}
}
extern "C" int recovery_spectrum_history(std::size_t n,const double* dt,
    const double* charge,const double* calendar,const double* fixation,const double* recovery,
    const double* coefficients,const double* initial,double tolerance,double* output) {
    if(!(tolerance>0)) return 1;
    State s{initial[0],initial[1],initial[2],initial[3]};
    if(!valid(s,s)) return 2;
    for(int k=0;k<4;++k) output[k]=s[k];
    for(std::size_t i=0;i<n;++i) {
        Rates r{coefficients,charge[i]/dt[i],calendar[i]/dt[i],fixation[i],recovery[i]};
        double elapsed=0,h=dt[i];int attempts=0;
        while(elapsed<dt[i]) {
            if(++attempts>100000) return 3;
            h=std::min(h,dt[i]-elapsed);
            auto full=rk4(s,h,r),half=rk4(s,h/2,r),fine=rk4(half,h/2,r);
            double error=0;
            for(int k=0;k<4;++k) error=std::max(error,std::abs(fine[k]-full[k])/(15*tolerance*(.001+std::abs(fine[k]))));
            // An invalid full step can produce NaN differences; std::max
            // would silently ignore those while accumulating component error.
            if(!valid(full,s) || !valid(half,s) || !valid(fine,half) || !std::isfinite(error)) error=INFINITY;
            if(error<=1) {s=fine;elapsed+=h;}
            h*=std::isfinite(error)?std::clamp(.9*std::pow(std::max(error,1e-12),-.2),.1,3.):.1;
            if(h<1e-14*dt[i] && elapsed<dt[i]) return 4;
        }
        for(int k=0;k<4;++k) output[4*(i+1)+k]=s[k];
    }
    return 0;
}
