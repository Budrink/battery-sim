// Offline coupled-stock ODE accelerator. No native battery-sim linkage.
// Independent reference: protected_access.interval (SciPy DOP853).
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
struct State { double d, b; };
struct Rates { double a, b, d0, k, recovery, positive, absolute; bool damage_dependent; };
State rhs(State y, const Rates& r) {
    const double available=1-y.d-y.b;
    if (y.d+r.d0<=0) return {NAN,NAN};
    return {(r.a/(y.d+r.d0)+r.b*y.d*y.d)*r.positive*available,
            r.k*(r.damage_dependent?y.d:1.)*r.absolute*available-r.recovery*y.b};
}
State plus(State y, State dy, double dt) { return {y.d+dt*dy.d,y.b+dt*dy.b}; }
State rk4(State y, double dt, const Rates& r) {
    State k1=rhs(y,r),k2=rhs(plus(y,k1,dt/2),r);
    State k3=rhs(plus(y,k2,dt/2),r),k4=rhs(plus(y,k3,dt),r);
    return {y.d+dt*(k1.d+2*k2.d+2*k3.d+k4.d)/6,
            y.b+dt*(k1.b+2*k2.b+2*k3.b+k4.b)/6};
}
bool valid(State y, State previous) {
    return std::isfinite(y.d) && std::isfinite(y.b) && y.d>=previous.d &&
           y.b>=0 && y.d+y.b<=1;
}
}

extern "C" int protected_history(std::size_t n,const double* dt,
    const double* positive,const double* absolute,const double* coefficients,
    double tolerance,double* damage,double* blocked) {
    if (!(tolerance>0)) return 1;
    State y{0,0};damage[0]=0;blocked[0]=0;
    Rates r{coefficients[0],coefficients[1],coefficients[2],
            coefficients[3],coefficients[4],0,0,coefficients[5]!=0};
    for(std::size_t i=0;i<n;++i) {
        if (!(dt[i]>0) || positive[i]<0 || absolute[i]<0) return 2;
        r.positive=positive[i]/dt[i];r.absolute=absolute[i]/dt[i];
        if (r.positive==0 && r.absolute==0) y.b*=std::exp(-r.recovery*dt[i]);
        else {
            double elapsed=0,h=dt[i];int attempts=0;
            while(elapsed<dt[i]) {
                if (++attempts>100000) return 3;
                h=std::min(h,dt[i]-elapsed);
                State full=rk4(y,h,r),half=rk4(y,h/2,r);
                State fine=rk4(half,h/2,r);
                double error=std::max(std::abs(fine.d-full.d)/(15*tolerance*(.001+std::abs(fine.d))),
                                      std::abs(fine.b-full.b)/(15*tolerance*(.001+std::abs(fine.b))));
                if(!std::isfinite(error) || !valid(half,y) || !valid(fine,half)) error=INFINITY;
                if(error<=1) {y=fine;elapsed+=h;}
                h*=std::isfinite(error)?std::clamp(.9*std::pow(std::max(error,1e-12),-.2),.1,3.):.1;
                if(h<1e-14*dt[i] && elapsed<dt[i]) return 4;
            }
        }
        damage[i+1]=y.d;blocked[i+1]=y.b;
    }
    return 0;
}
