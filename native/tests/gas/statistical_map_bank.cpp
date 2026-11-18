#include "battery_native/gas/transport/statistical_map_bank.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace gs=battery::gas_sampling;
namespace kg=battery::kawasaki;
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
kg::Network grid() {
    kg::Network n;n.initial.resize(216,{1.,300000.,1.});
    auto id=[](int x,int y,int z){return (x*6+y)*6+z;};
    for(int x=0;x<6;++x)for(int y=0;y<6;++y)for(int z=0;z<6;++z)
        for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)for(int dz=-1;dz<=1;++dz) {
            if(dx==0 && dy==0 && dz==0)continue;
            const int a=id(x,y,z),b=id((x+dx+6)%6,(y+dy+6)%6,(z+dz+6)%6);
            if(a<b)n.edges.push_back({a,b});
        }
    return n;
}
int main(){try {
    auto n=grid();double worst=0.;
    for(int partitions:{8,32,64}) {
        const auto bank=gs::build_map_bank(n,partitions,191);
        gs::validate_map_bank(n,bank);
        require(bank.offsets.size()>27,"Bank must be larger than neighbour stencil");
        for(int draws:{13,26,52}) {
            const int windows=200000,count=int(bank.offsets.size())-1;
            std::vector<unsigned> histogram(count),visits(n.edges.size());std::vector<int> order(draws);
            for(int w=0;w<windows;++w){gs::draw_maps(order.data(),draws,count,771,w);for(int c:order)++histogram[c];}
            for(int m=0;m<count;++m)for(int j=bank.offsets[m];j<bank.offsets[m+1];++j)visits[bank.edges[j]]+=histogram[m];
            const double expected=double(windows)*draws/bank.slots;
            double error=0.;for(unsigned v:visits)error=std::max(error,std::abs(v/expected-1.));
            worst=std::max(worst,error);
            require(error<.025,"Directional/edge proposal frequencies biased");
            // Clock compensation must not use total bank size B*K.
            gs::StatisticalMaps view{count,bank.slots,draws};
            for(double dt:{.005,.025,.2})
                require(std::abs(expected*view.exposure(dt)/(windows*dt)-1.)<1e-14,"Bank size accelerated physical time");
            std::cout<<"partitions="<<partitions<<" maps="<<count<<" draws="<<draws<<" max_edge_frequency_error="<<error<<'\n';
        }
        auto blocked=n;for(auto& e:blocked.edges){e.area=0.;e.cd=0.;}
        const auto blocked_bank=gs::build_map_bank(blocked,partitions,191);
        require(bank.offsets==blocked_bank.offsets && bank.edges==blocked_bank.edges &&
                bank.fingerprint==blocked_bank.fingerprint,"Barriers changed proposal distribution");
        const auto again=gs::build_map_bank(n,partitions,191);
        require(bank.edges==again.edges && bank.fingerprint==again.fingerprint,"Non-reproducible bank");
    }
    std::cout<<"Uniform 26-neighbour proposals and clock tests passed, worst="<<worst<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
