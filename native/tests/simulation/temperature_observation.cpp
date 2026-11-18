#include "battery_native/simulation/temperature_observation.hpp"
#include "battery_native/io/checkpoint_io.hpp"
#include <iostream>

using battery::TemperatureObservation;
void near(double a,double b) {
    if(std::abs(a-b)>1e-9)throw std::runtime_error("Temperature observation mismatch");
}
int main(){try{
    TemperatureObservation a;
    a.reset(0.,{300.,400.});near(a.coverage_s(),0.);
    a.push(.2,{302.,400.});a.push(.7,{307.,400.});
    near(a.mean_k()[0],303.5);near(a.mean_k()[1],400.);
    a.push(1.4,{314.,400.});near(a.mean_k()[0],309.);near(a.coverage_s(),1.);
    a.push(1.4,{314.,400.});near(a.mean_k()[0],309.); // paused/rendered again
    a.push(4.,{340.,400.});near(a.mean_k()[0],335.); // interval longer than window
    battery::checkpoint::Writer writer;a.save(writer);const auto saved=writer.finish();
    battery::checkpoint::Reader reader(saved);
    auto b=TemperatureObservation::load(reader,2,4.);reader.finish();
    battery::checkpoint::Writer again;b.save(again);
    if(again.finish()!=saved)throw std::runtime_error("Window restart not bitwise");
    a.push(4.1,{341.,400.});b.push(4.1,{341.,400.});
    near(a.mean_k()[0],b.mean_k()[0]);
    bool rejected=false;try{a.push(4.,{340.,400.});}catch(const std::invalid_argument&){rejected=true;}
    if(!rejected)throw std::runtime_error("Backward clock accepted");
    TemperatureObservation fine;fine.reset(0.,{300.});
    for(int i=1;i<=410;++i)fine.push(i*.01,{300.+i*.1});
    near(a.mean_k()[0],fine.mean_k()[0]);
    fine.reset(10.,{500.});near(fine.coverage_s(),0.);near(fine.mean_k()[0],500.);
    // A short triangular pulse leaves the window completely; unlike an EMA.
    fine.push(10.1,{600.});fine.push(10.2,{500.});fine.push(11.2,{500.});
    near(fine.mean_k()[0],500.);
    std::cout<<"1 s boxcar: irregular dt, partial startup, clipping, pause, pulse, reset and bitwise restart passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
