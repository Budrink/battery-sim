// Offline hypothesis: all new damage enters a young reversible cohort.
// Transfer to an older cohort slows recombination; all stocks remain finite.
#include <algorithm>
#include <cmath>
#include <cstddef>
namespace recovering_cohort {
struct State { double p,y,o; };
struct Rates { const double* c; double charge,calendar,thermal,recovery; };
State rhs(State s,const Rates& r) {
    const auto c=r.c;
    const double d=s.p+s.y+s.o,available=1-d;
    const double structure=s.p+c[9]*(s.y+s.o);
    const double feedback=std::pow(structure,c[7]);
    const double generation=((c[0]/(d+c[2])+c[1]*feedback)*r.charge+
        r.calendar*(1/(d+c[2])+(c[8] ? c[10]*c[1]/c[0]*feedback:0)))*available;
    const double fix=c[3]*c[4]*r.thermal;
    const double recover=(1-c[3])*c[4]*std::pow(1-s.p,c[5])*r.recovery;
    const double mature=c[11]*r.thermal;
    // Old defects retain the same fixation rate but recover more slowly.
    // tau_old=tau_young+1/maturation_rate. Zero rate exactly recovers
    // the original two-state law because no old cohort is populated.
    const double old_recover=recover*c[11]/(c[4]+c[11]);
    return {fix*(s.y+s.o),generation-(fix+recover+mature)*s.y,
            mature*s.y-(fix+old_recover)*s.o};
}
State plus(State s,State d,double h) {return {s.p+h*d.p,s.y+h*d.y,s.o+h*d.o};}
State rk4(State s,double h,const Rates& r) {
    const State a=rhs(s,r),b=rhs(plus(s,a,h/2),r),c=rhs(plus(s,b,h/2),r),d=rhs(plus(s,c,h),r);
    return {s.p+h*(a.p+2*b.p+2*c.p+d.p)/6,
            s.y+h*(a.y+2*b.y+2*c.y+d.y)/6,
            s.o+h*(a.o+2*b.o+2*c.o+d.o)/6};
}
bool valid(State s,State prior) {
    return std::isfinite(s.p+s.y+s.o) && s.p>=prior.p && s.y>=0 && s.o>=0 &&
        s.p+s.y+s.o<=1;
}
}

extern "C" int recovering_cohort_history(std::size_t n,const double* dt,
    const double* charge,const double* calendar,const double* thermal,const double* recovery,const double* coefficients,
    double tolerance,double* persistent,double* young,double* old) {
    using namespace recovering_cohort;
    if(!(tolerance>0) || coefficients[11]<0) return 1;
    State state{0,0,0};persistent[0]=young[0]=old[0]=0;
    for(std::size_t i=0;i<n;++i) {
        if(!(dt[i]>0) || charge[i]<0 || calendar[i]<0 || !(thermal[i]>0) || !(recovery[i]>0)) return 2;
        Rates rates{coefficients,charge[i]/dt[i],calendar[i]/dt[i],thermal[i],recovery[i]};
        double elapsed=0,h=dt[i];int attempts=0;
        while(elapsed<dt[i]) {
            if(++attempts>100000) return 3;
            h=std::min(h,dt[i]-elapsed);
            const State full=rk4(state,h,rates),half=rk4(state,h/2,rates),fine=rk4(half,h/2,rates);
            double error=std::max({std::abs(fine.p-full.p)/(15*tolerance*(.001+std::abs(fine.p))),
                std::abs(fine.y-full.y)/(15*tolerance*(.001+std::abs(fine.y))),
                std::abs(fine.o-full.o)/(15*tolerance*(.001+std::abs(fine.o)))});
            if(!std::isfinite(error) || !valid(half,state) || !valid(fine,half)) error=INFINITY;
            if(error<=1) {state=fine;elapsed+=h;}
            h*=std::isfinite(error)?std::clamp(.9*std::pow(std::max(error,1e-12),-.2),.1,3.):.1;
            if(h<1e-14*dt[i] && elapsed<dt[i]) return 4;
        }
        persistent[i+1]=state.p;young[i+1]=state.y;old[i+1]=state.o;
    }
    return 0;
}
