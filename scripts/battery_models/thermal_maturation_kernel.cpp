// Offline thermal/calendar extension. Same three finite damage stocks.
// All newly generated damage enters L; no instantaneous split or energy refund.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include "age_structured_kernel.inc"

namespace {
struct State { double d, b; };
struct Rates { double a, b, d0, fixed_fraction, inverse_tau, positive, recovery_power; bool load_per_surviving; double generation_power; double calendar; bool shared_calendar_feedback; double fixation_multiplier; double labile_feedback; double calendar_feedback_multiplier; bool thermal_recovery; bool recombination_complement; double recovery_multiplier; };
State rhs(State y, const Rates& r) {
    const double total=y.d+y.b, available=1-total;
    if (total+r.d0<=0 || y.d>1) return {NAN,NAN};
    if (r.load_per_surviving && y.d==1) return {0,0};
    const double stress=r.positive/(r.load_per_surviving ? 1-y.d : 1.);
    const double structural=y.d+r.labile_feedback*y.b;
    const double feedback=r.generation_power==2 ? structural*structural : std::pow(structural,r.generation_power);
    const double generation=((r.a/(total+r.d0)+r.b*feedback)*stress+r.calendar*(1/(total+r.d0)+(r.shared_calendar_feedback ? r.calendar_feedback_multiplier*r.b/r.a*feedback : 0.)))*available;
    const double surviving=1-y.d;
    const double recovery_shape=r.recovery_power==2 ? surviving*surviving : std::pow(surviving,r.recovery_power);
    // Optional constitutive hypothesis: unavailable recombination outcomes
    // become fixed defects instead of suppressing total relaxation turnover.
    // At zero recovery power this is exactly the original two-way law.
    const double fixed_fraction=r.fixed_fraction+(r.recombination_complement ? (1-r.fixed_fraction)*(1-recovery_shape) : 0.);
    const double fix=fixed_fraction*r.inverse_tau*r.fixation_multiplier;
    const double recover=(1-r.fixed_fraction)*r.inverse_tau*recovery_shape*(r.thermal_recovery ? r.recovery_multiplier : 1.);
    return {fix*y.b, generation-(fix+recover)*y.b};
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

extern "C" int thermal_maturation_history(std::size_t n,const double* dt,
    const double* positive,const double* calendar,const double* fixation_multiplier,const double* recovery_multiplier,const double* coefficients,
    double tolerance,double* damage,double* blocked) {
    if (!(tolerance>0)) return 1;
    State y{0,0};damage[0]=0;blocked[0]=0;
    Rates r{coefficients[0],coefficients[1],coefficients[2],
            coefficients[3],coefficients[4],0,coefficients[5],coefficients[6]!=0,coefficients[7],0,coefficients[8]!=0,1,coefficients[9],coefficients[10],coefficients[11]!=0,coefficients[12]!=0,1};
    for(std::size_t i=0;i<n;++i) {
        if (!(dt[i]>0) || positive[i]<0 || calendar[i]<0) return 2;
        r.positive=positive[i]/dt[i]; r.calendar=calendar[i]/dt[i]; r.fixation_multiplier=fixation_multiplier[i];r.recovery_multiplier=recovery_multiplier[i];
        if (r.positive==0 && r.calendar==0 && r.recovery_power==0 && r.fixation_multiplier==1 && (!r.thermal_recovery || r.recovery_multiplier==1)) {
            const double relaxed=y.b*(-std::expm1(-r.inverse_tau*dt[i]));
            y.d+=r.fixed_fraction*relaxed;
            y.b*=std::exp(-r.inverse_tau*dt[i]);
        }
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
