#include "battery_native/gas/transport/stratified_counts.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

int main() {
    std::mt19937_64 rng(552761);
    std::uniform_real_distribution<double> draw(0.,1.);
    unsigned long long checks=0;
    for(int packets:{1,3,32,128,4096}) {
        for(int trial=0;trial<512;++trial) {
            const double shift=draw(rng);
            const int boundary=int(rng()%packets);
            const double exact=(boundary+shift)/packets;
            for(double cdf:{0.,1.,draw(rng),exact,std::nextafter(exact,0.),std::nextafter(exact,1.)}) {
                int enumerated=0;
                for(int k=0;k<packets;++k) enumerated+=(k+shift)/packets<cdf;
                if(battery::gas_sampling::count_below(cdf,shift,packets)!=enumerated)
                    throw std::runtime_error("Counted strata differ at a CDF boundary");
                ++checks;
            }
            int previous=0;
            double boundaries[7]{draw(rng),draw(rng),draw(rng),draw(rng),draw(rng),draw(rng),1.};
            std::sort(boundaries,boundaries+7);
            int total=0;
            for(double cdf:boundaries) {
                const int n=battery::gas_sampling::count_below(cdf,shift,packets);
                if(n<previous)throw std::runtime_error("Negative stratum population");
                total+=n-previous;previous=n;
            }
            if(total!=packets)throw std::runtime_error("Strata not conserved");
        }
    }
    std::cout<<checks<<" exact counts, including coincident/adjacent-ulp boundaries; conserved\n";
}
