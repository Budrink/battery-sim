// Conditional measured-temperature two-volume electrical observation.
#include <cmath>
#include <cstddef>

static double ramp_gap(double h,double tau) {
    const double x=h/tau;
    return x<1e-4 ? h*x*(.5-x/6+x*x/24) : tau*(x+std::expm1(-x));
}

extern "C" int thermal_charge_trajectory(std::size_t n, const double* t,
    const double* current, const double* temperature, const double* p, double* out) {
    // Q[Ah], surface fraction, tau at25C[s], theta_tau, fast_R[ohm], initialSOC.
    const double q=p[0],f=p[1],tau0=p[2],theta=p[3],rf=p[4];
    if(n==0 || !(q>0 && f>0 && f<1 && tau0>0) || t[0]!=0) return 1;
    double mean=p[5],delta=0,fast=0;
    for(std::size_t j=0;j<n;++j) {
        if(!std::isfinite(t[j]) || !std::isfinite(current[j]) ||
           !std::isfinite(temperature[j]) || temperature[j]<=-273.15) return 2;
        if(j) {
            const double h=t[j]-t[j-1];
            if(h<0) return 3;
            if(h>0) {
                const double kelvin=273.15+(temperature[j]+temperature[j-1])/2;
                const double tau=tau0*(p[6]*std::exp(theta*(298.15/kelvin-1))+1-p[6]);
                if(!std::isfinite(tau) || tau<=0) return 4;
                const double a=-std::expm1(-h/tau),a3=-std::expm1(-h/3.);
                const double slope=(current[j]-current[j-1])/h;
                // Exact linear-current drive over a frozen-temperature step.
                delta=(1-a)*delta+(current[j-1]*tau*a+slope*tau*ramp_gap(h,tau))/(3600*q*f);
                fast=(1-a3)*fast+rf*(current[j-1]*a3+slope*ramp_gap(h,3.));
                mean+=(current[j-1]+current[j])*h/(7200*q);
            }
        }
        out[4*j]=mean;
        out[4*j+1]=mean+(1-f)*delta;
        out[4*j+2]=mean-f*delta;
        out[4*j+3]=fast;
    }
    return 0;
}

extern "C" int thermal_charge_modes(std::size_t n,const double* t,
    const double* current,const double* temperature,const double* p,
    const double* fractions,const double* eigenvectors,const double* rates,double* out) {
    // Q,theta,fast_R,initialSOC; two decaying modes of a passive three-node graph.
    if(n==0 || t[0]!=0 || p[0]<=0) return 1;
    double mean=p[3],mode[2]={p[5],p[6]},fast=0;
    for(std::size_t j=0;j<n;++j) {
        if(!std::isfinite(t[j]) || !std::isfinite(current[j]) ||
           !std::isfinite(temperature[j]) || temperature[j]<=-273.15) return 2;
        if(j) {
            const double h=t[j]-t[j-1];if(h<0) return 3;
            if(h>0) {
                const double kelvin=273.15+(temperature[j]+temperature[j-1])/2;
                const double thermal=p[4]*std::exp(p[1]*(298.15/kelvin-1))+1-p[4];
                const double slope=(current[j]-current[j-1])/h;
                for(int k=0;k<2;++k) {
                    const double tau=thermal/rates[k];
                    if(!std::isfinite(tau) || tau<=0) return 4;
                    const double a=-std::expm1(-h/tau);
                    const double drive=eigenvectors[k]/std::sqrt(fractions[0])/(3600*p[0]);
                    mode[k]=(1-a)*mode[k]+drive*(current[j-1]*tau*a+slope*tau*ramp_gap(h,tau));
                }
                const double a=-std::expm1(-h/3.);
                fast=(1-a)*fast+p[2]*(current[j-1]*a+slope*ramp_gap(h,3.));
                mean+=(current[j-1]+current[j])*h/(7200*p[0]);
            }
        }
        out[5*j]=mean;
        for(int node=0;node<3;++node)
            out[5*j+1+node]=mean+(eigenvectors[2*node]*mode[0]+eigenvectors[2*node+1]*mode[1])/std::sqrt(fractions[node]);
        out[5*j+4]=fast;
    }
    return 0;
}
