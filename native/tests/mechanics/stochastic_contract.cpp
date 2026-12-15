#include "battery_native/contracts/experiment_editing.hpp"
#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/scenario_document.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <algorithm>
#include <iostream>
#include <stdexcept>
using J=nlohmann::json;
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
int main(int argc,char** argv){try {
    if(argc!=2)return 2;
    std::ifstream file(argv[1]);J original;file>>original;
    for (auto& ch : original["assembly"]["gas_network"]["channels"])
        if (ch.value("kind", "") == "rupture") {
            ch["damage_opening"]["mode"] = "stochastic_plate";
            ch["damage_opening"]["whole_plate"] = true;
        }
    const auto changed=battery::set_explicit_face_randomness(original,"B10","+z",.6,.005,914);
    const auto& before=original.at("assembly").at("gas_network").at("channels");
    const auto& after=changed.at("assembly").at("gas_network").at("channels");
    require(before.size()==after.size(),"Randomness editor changed route count");
    int count=0;
    for(std::size_t i=0;i<before.size();++i){
        if(before[i].value("port_id","")!="B10:case:+z:outer") {
            require(before[i]==after[i],"Randomness edit changed another face");continue;
        }
        auto a=before[i],b=after[i];
        const auto& law=b.at("damage_opening");
        require(law.at("mode")=="stochastic_plate" && law.at("seed")==914,"Randomness edit not applied");
        for(auto* key:{"mode","whole_plate","neighbor_weakening","front_fragment_fraction","seed"}) {
            a["damage_opening"].erase(key);b["damage_opening"].erase(key);
        }
        require(a==b,"Editor changed pressure/valve or local gas destination");++count;
    }
    require(count>0,"No imported face exercised");
    const auto scene=battery::scenario_from_json(battery::compile_experiment(J::parse(changed.dump())));
    int active=0;for(const auto& ch:scene.gas_channels)active+=ch.opening.stochastic_front;
    require(active==std::count_if(after.begin(),after.end(),[](const auto& ch){return ch.value("kind","")=="rupture";}),"Contract compile/roundtrip lost stochastic law");
    const auto native=battery::compile_experiment(changed);
    for(int variant=0;variant<3;++variant) {
        auto invalid=native;
        auto& channels=invalid["gas_network"]["channels"];
        auto channel=std::find_if(channels.begin(),channels.end(),[](const auto& ch){return ch.value("kind","")=="rupture";});
        require(channel!=channels.end(),"No rupture for strict parser check");
        if(variant==0)channel->erase("damage_opening");
        if(variant==1)(*channel)["damage_opening"]["mode"]="unsupported";
        if(variant==2)(*channel)["damage_opening"]["whole_plate"]=false;
        bool rejected=false;try{(void)battery::scenario_from_json(invalid);}
        catch(const std::exception&){rejected=true;}
        require(rejected,"Parser accepted an alternative rupture operator");
    }
    bool rejected=false;try {battery::set_explicit_face_randomness(original,"B10","+z",1.,.005,1);}
    catch(const std::exception&){rejected=true;}require(rejected,"Invalid weakening accepted");
    std::cout<<"stochastic contract: local routes/valves preserved, mode/seed roundtrip and validation pass\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
