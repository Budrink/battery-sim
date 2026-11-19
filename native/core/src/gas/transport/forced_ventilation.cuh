// Optional presentation fixture: fixed mass flow through vertical columns.
// Explicit JSON descriptor; no changes for ordinary calibrated scenarios.
struct ForcedColumn { int nodes[16]{}, edges[15]{}, signs[15]{}, count=0; double rate=0; };
struct ForcedPort { int edge=0; double weight=0, sign=1; };
__global__ void forced_columns(const ForcedColumn* columns,int count,GasState* gas,
    GasChannelState* channels,forced_throughflow::Parcel* exhaust,GasModel model,
    double temperature,double oxygen,DeviceScalar duration) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count||!(double(duration)>0))return;
    const auto& c=columns[i];
    auto q=forced_throughflow::fresh(c.rate*double(duration),temperature,oxygen,
        model.cv_j_per_kg_k,model.specific_r_j_per_kg_k,model.reference_temperature_k);
    forced_throughflow::boundary(gas[c.nodes[0]],q,-1);
    for(int k=0;k<c.count;++k){
        q=forced_throughflow::advance(gas[c.nodes[k]],q,model.cv_j_per_kg_k,
            model.specific_r_j_per_kg_k,model.reference_temperature_k);
        if(k+1<c.count)forced_throughflow::channel(channels[c.edges[k]],q,c.signs[k],double(duration));
    }
    forced_throughflow::boundary(gas[c.nodes[c.count-1]],q,1);exhaust[i]=q;
}
__global__ void forced_ports(const ForcedPort* ports,int count,const ForcedColumn* columns,int nc,
    const forced_throughflow::Parcel* exhaust,GasChannelState* channels,GasModel model,
    double temperature,double oxygen,DeviceScalar duration) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count||!(double(duration)>0))return;
    const auto port=ports[i];forced_throughflow::Parcel total;
    for(int k=0;k<nc;++k){auto q=port.sign<0?forced_throughflow::fresh(columns[k].rate*double(duration),
        temperature,oxygen,model.cv_j_per_kg_k,model.specific_r_j_per_kg_k,model.reference_temperature_k):exhaust[k];
        total.mass+=port.weight*q.mass;total.energy+=port.weight*q.energy;
        total.chemical+=port.weight*q.chemical;total.oxygen+=port.weight*q.oxygen;
        total.vapor+=port.weight*q.vapor;total.latent+=port.weight*q.latent;}
    forced_throughflow::channel(channels[port.edge],total,port.sign,double(duration));
}
struct ForcedVentilation {
    std::unique_ptr<DeviceArray<ForcedColumn>> columns;
    std::unique_ptr<DeviceArray<ForcedPort>> ports;
    std::unique_ptr<DeviceArray<forced_throughflow::Parcel>> exhaust;
    double temperature=298.15,oxygen=.232;
    explicit ForcedVentilation(const Scenario& s) {
        const char* path=std::getenv("BATTERY_FORCED_VENTILATION_CONFIG");if(!path)return;
        std::ifstream f(path);nlohmann::json doc;f>>doc;
        // A different experiment opened in this same UI must not inherit a fan.
        if(doc.at("name").get<std::string>()!=s.name)return;
        const auto& spec=doc.at("metadata").at("forced_ventilation");
        temperature=spec.at("inlet_temperature_k");oxygen=spec.at("inlet_oxygen_fraction");
        double volume=spec.at("flow_m3_s"),pressure=spec.at("reference_pressure_pa");
        if(!(volume>0&&volume<=1&&temperature>0&&pressure>0&&oxygen>=0&&oxygen<=1))
            throw std::runtime_error("Invalid forced ventilation settings");
        const double rate=volume*pressure/(s.gas_model.specific_r_j_per_kg_k*temperature);
        std::map<std::string,int> names;for(int i=0;i<int(s.gas_compartments.size());++i)names[s.gas_compartments[i].id]=i;
        std::vector<ForcedColumn> list;std::set<int> seen;
        double weights=0;
        for(const auto& item:spec.at("columns")){
            ForcedColumn c;auto ids=item.at("nodes").get<std::vector<std::string>>();c.count=ids.size();
            if(c.count<1||c.count>16)throw std::runtime_error("Invalid ventilation column size");
            double w=item.at("fraction");if(!(w>0))throw std::runtime_error("Invalid ventilation weight");
            weights+=w;c.rate=rate*w;
            for(int k=0;k<c.count;++k){int n=names.at(ids[k]);c.nodes[k]=n;
                if(!seen.insert(n).second||s.gas_compartments[n].thermal_cell>=0)
                    throw std::runtime_error("Fan columns overlap or include a solid pore");
                if(k){bool found=false;for(int e=0;e<int(s.gas_channels.size());++e){const auto& edge=s.gas_channels[e];
                    int a=c.nodes[k-1];if((edge.from==a&&edge.to==n)||(edge.from==n&&edge.to==a)){
                        if(!edge.passage||edge.area_m2<=0)continue;c.edges[k-1]=e;c.signs[k-1]=edge.from==a?1:-1;found=true;break;}}
                    if(!found)throw std::runtime_error("Fan column lacks an open physical passage");}
            }list.push_back(c);
        }
        if(list.empty()||std::abs(weights-1)>1e-9)throw std::runtime_error("Fan fractions must sum to one");
        std::vector<ForcedPort> pp;
        for(const auto& key:{"inlet_channels","outlet_channels"}){
            auto ids=spec.at(key).get<std::vector<std::string>>();double area=0;
            for(const auto& id:ids)for(const auto& e:s.gas_channels)if(e.id==id)area+=e.area_m2;
            if(!(area>0))throw std::runtime_error("Fan needs open inlet and outlet");
            for(const auto& id:ids){bool found=false;for(int e=0;e<int(s.gas_channels.size());++e)if(s.gas_channels[e].id==id){
                pp.push_back({e,s.gas_channels[e].area_m2/area,std::string(key)=="inlet_channels"?-1.:1.});found=true;break;}
                if(!found)throw std::runtime_error("Missing fan opening");}
        }
        columns=std::make_unique<DeviceArray<ForcedColumn>>(list.size());columns->upload(list);
        ports=std::make_unique<DeviceArray<ForcedPort>>(pp.size());ports->upload(pp);
        exhaust=std::make_unique<DeviceArray<forced_throughflow::Parcel>>(list.size());
    }
    void advance(GasState* gas,GasChannelState* channels,const GasModel& model,DeviceScalar dt){
        if(!columns)return;
        forced_columns<<<(columns->n+63)/64,64>>>(columns->p,columns->n,gas,channels,exhaust->p,model,temperature,oxygen,dt);
        forced_ports<<<(ports->n+63)/64,64>>>(ports->p,ports->n,columns->p,columns->n,exhaust->p,channels,model,temperature,oxygen,dt);
    }
};
