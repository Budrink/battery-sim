// Host layout/ownership for opt-in regional gas storage. No fixture IDs.
struct RegionAdapter {
 using J=nlohmann::json;
 std::unique_ptr<DeviceArray<int>> offsets,members,owner,fo,faces,sign,co,ce,parent,tree,order;
 std::unique_ptr<DeviceArray<double>> access,weight,flux,subtree;
 std::unique_ptr<DeviceArray<kg::Edge>> topology;
 std::unique_ptr<DeviceArray<kg::Node>> initial,next;
 std::unique_ptr<DeviceArray<kg::Clock>> clocks;
 std::unique_ptr<DeviceArray<GasChannelState>> channels;
 std::unique_ptr<DeviceArray<batched_gas::Proposal>> proposals;
 batched_gas::RegionView view_{};
 std::unique_ptr<DeviceArray<batched_gas::RegionPlan>> plan_committed,plan_candidate;
 std::unique_ptr<DeviceArray<kg::Node>> fine_next;
 std::unique_ptr<DeviceArray<int>> io,ie,free_nodes,free_co,free_ce,free_order;
 std::unique_ptr<DeviceArray<double>> port_resistance,original_area;
 DeviceArray<int> active_regions{1},free_busy{1};
 void reset(){std::vector<batched_gas::RegionPlan> p(view_.count);plan_committed->upload(p);plan_candidate->upload(p);}
 void trace()const{
  const char* file=std::getenv("BATTERY_GAS_REGION_TRACE");if(!file)return;
  std::vector<batched_gas::RegionPlan> plans(view_.count);std::vector<int> off(view_.count+1);
  checked(cudaMemcpy(plans.data(),plan_committed->p,plans.size()*sizeof(plans[0]),cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(off.data(),offsets->p,off.size()*sizeof(int),cudaMemcpyDeviceToHost));
  int merged=0,storage=0;J epochs=J::array();for(int g=0;g<view_.count;++g){int n=off[g+1]-off[g];storage+=plans[g].merged?1:n;if(n>1&&plans[g].merged)++merged;if(n>1)epochs.push_back({plans[g].epoch,plans[g].merged,plans[g].horizon});}
  std::ofstream f(file,std::ios::app);f<<J({{"merged_regions",merged},{"active_storage_nodes",storage},{"plans",epochs}}).dump()<<'\n';
 }
 void prepare(){checked(cudaMemcpyAsync(plan_candidate->p,plan_committed->p,view_.count*sizeof(batched_gas::RegionPlan),cudaMemcpyDeviceToDevice));}
 void commit(){checked(cudaMemcpyAsync(plan_committed->p,plan_candidate->p,view_.count*sizeof(batched_gas::RegionPlan),cudaMemcpyDeviceToDevice));}
 template<class T>static std::unique_ptr<DeviceArray<T>> array(const std::vector<T>& v){auto p=std::make_unique<DeviceArray<T>>(v.size());p->upload(v);return p;}
 RegionAdapter(const Scenario&s,const MassMesh& mass,const kg::Network& original,int limit) {
  const int n=original.initial.size(),ne=original.edges.size();
  std::vector<std::vector<std::pair<int,int>>> adj(n);
  std::vector<double> resistance(ne,0.);
  for(int e=0;e<ne;++e){const auto&ch=s.gas_channels[e];auto edge=original.edges[e];
   double k=ch.area_m2*edge.cd*edge.stencil_weight/std::sqrt(edge.hydraulic_resistance_factor);
   if(k>0)resistance[e]=1/(k*k);
   if(ch.internal&&k>0&&mass.bindings[ch.from].thermal_volume>=0&&mass.bindings[ch.to].thermal_volume>=0&&s.gas_compartments[ch.from].thermal_cell==s.gas_compartments[ch.to].thermal_cell){adj[ch.from].push_back({ch.to,e});adj[ch.to].push_back({ch.from,e});}}
  std::vector<int> own(n,-1),mem,off{0},parents(n,-1),trees(n,-1);
  for(int seed=0;seed<n;++seed){if(own[seed]>=0)continue;int g=off.size()-1;std::vector<int> group{seed};own[seed]=g;
   for(size_t head=0;head<group.size()&&int(group.size())<limit;++head){int a=group[head];auto links=adj[a];std::sort(links.begin(),links.end(),[&](auto x,auto y){return resistance[x.second]<resistance[y.second];});
    for(auto [b,e]:links)if(own[b]<0&&int(group.size())<limit){own[b]=g;parents[b]=a;trees[b]=e;group.push_back(b);}}
   mem.insert(mem.end(),group.begin(),group.end());off.push_back(mem.size());}
  int ng=off.size()-1;
  // Weighted shortest-path access resistance from each port to the region
  // storage centre. Serial orifice resistances add in the low-Mach q^2 law.
  // This finite-volume closure is explicit and must converge under refinement.
  std::vector<double> port(n,0.);
  for(int g=0;g<ng;++g){int begin=off[g],sz=off[g+1]-begin;double d[8][8],vol=0.;
   for(int i=0;i<sz;++i){vol+=s.gas_compartments[mem[begin+i]].volume_m3;for(int j=0;j<sz;++j)d[i][j]=i==j?0:1e300;}
   for(int i=0;i<sz;++i)for(auto [b,e]:adj[mem[begin+i]])for(int j=0;j<sz;++j)if(mem[begin+j]==b)d[i][j]=std::min(d[i][j],resistance[e]);
   for(int k=0;k<sz;++k)for(int i=0;i<sz;++i)for(int j=0;j<sz;++j)d[i][j]=std::min(d[i][j],d[i][k]+d[k][j]);
   for(int i=0;i<sz;++i)for(int j=0;j<sz;++j)port[mem[begin+i]]+=d[i][j]*s.gas_compartments[mem[begin+j]].volume_m3/vol;}
  // Explicit numerical ablation: the hybrid already retains fine internal
  // membrane visits. Compare physical cut faces without the approximate
  // centre-to-port q^2 access closure; default remains the archived candidate.
  bool access_enabled=true;
  if(const char* mode=std::getenv("BATTERY_GAS_REGION_ACCESS")){
   if(std::string(mode)=="physical_faces")access_enabled=false;
   else if(std::string(mode)!="centre_paths")throw std::runtime_error("Unknown gas regional access mode");
  }
  if(!access_enabled)std::fill(port.begin(),port.end(),0.);
  std::map<std::pair<int,int>,std::vector<int>> bundles;
  std::vector<double> ar(ne);std::vector<int> signs(ne,1);
  for(int e=0;e<ne;++e){auto ch=original.edges[e];int a=own[ch.a],b=own[ch.b];ar[e]=port[ch.a]+port[ch.b];if(a==b)continue;if(a>b){std::swap(a,b);signs[e]=-1;}bundles[{a,b}].push_back(e);}
  kg::Network coarse;coarse.settings=original.settings;coarse.initial.resize(ng);for(int g=0;g<ng;++g){auto& a=coarse.initial[g];for(int j=off[g];j<off[g+1];++j){auto b=original.initial[mem[j]];a.mass+=b.mass;a.energy+=b.energy;a.volume+=b.volume;a.chemical+=b.chemical;a.oxidizer+=b.oxidizer;}}
  std::vector<int> face_offsets{0},face_ids;
  for(auto&[ends,ids]:bundles){kg::Edge edge;edge.a=ends.first;edge.b=ends.second;edge.cd=1.;edge.area=1.;coarse.edges.push_back(edge);face_ids.insert(face_ids.end(),ids.begin(),ids.end());face_offsets.push_back(face_ids.size());}
  std::vector<std::vector<int>> internal(ng);std::vector<double> area(ne);
  for(int e=0;e<ne;++e){area[e]=s.gas_channels[e].area_m2;auto t=original.edges[e];if(own[t.a]==own[t.b])internal[own[t.a]].push_back(e);}
  std::vector<int> internal_offsets{0},internal_edges;for(auto& row:internal){internal_edges.insert(internal_edges.end(),row.begin(),row.end());internal_offsets.push_back(internal_edges.size());}
  io=array(internal_offsets);ie=array(internal_edges);port_resistance=array(port);original_area=array(area);
  plan_committed=std::make_unique<DeviceArray<batched_gas::RegionPlan>>(ng);plan_candidate=std::make_unique<DeviceArray<batched_gas::RegionPlan>>(ng);fine_next=std::make_unique<DeviceArray<kg::Node>>(n);
  kg::schedule(coarse);std::vector<int> color_offsets{0},color_edges;
  for(const auto& color:coarse.colors){color_edges.insert(color_edges.end(),color.begin(),color.end());color_offsets.push_back(color_edges.size());}
  offsets=array(off);members=array(mem);owner=array(own);fo=array(face_offsets);faces=array(face_ids);sign=array(signs);co=array(color_offsets);ce=array(color_edges);parent=array(parents);tree=array(trees);access=array(ar);
  topology=array(coarse.edges);initial=std::make_unique<DeviceArray<kg::Node>>(ng);next=std::make_unique<DeviceArray<kg::Node>>(ng);clocks=std::make_unique<DeviceArray<kg::Clock>>(coarse.edges.size());channels=std::make_unique<DeviceArray<GasChannelState>>(coarse.edges.size());proposals=std::make_unique<DeviceArray<batched_gas::Proposal>>(coarse.edges.size());order=std::make_unique<DeviceArray<int>>(coarse.colors.size());weight=std::make_unique<DeviceArray<double>>(ne);flux=std::make_unique<DeviceArray<double>>(ne*6);subtree=std::make_unique<DeviceArray<double>>(n*6);
  view_={ng,int(coarse.edges.size()),int(coarse.colors.size()),offsets->p,members->p,owner->p,fo->p,faces->p,sign->p,co->p,ce->p,parent->p,tree->p,access->p,topology->p,initial->p,next->p,clocks->p,channels->p,proposals->p,order->p,weight->p,flux->p,subtree->p};
  view_.adaptive=std::getenv("BATTERY_GAS_REGION_ADAPTIVE")&&std::stoi(std::getenv("BATTERY_GAS_REGION_ADAPTIVE"))!=0;
  if(const char* mixing=std::getenv("BATTERY_GAS_REGION_MIXING")){
   if(std::string(mixing)=="interleaved")view_.interleaved_mixing=true;
   else if(std::string(mixing)!="deferred")throw std::runtime_error("Unknown regional mixing order");
  }
  if(const char* stages=std::getenv("BATTERY_GAS_REGION_FINITE_STAGES")){
   view_.finite_stages=std::stoi(stages);
   if(view_.finite_stages<0||view_.finite_stages>8)throw std::runtime_error("Regional finite stages must be 0..8");
  }
  if(const char* closure=std::getenv("BATTERY_GAS_REGION_MECHANICAL_ONLY")){
   const std::string value(closure);
   if(value!="0" && value!="1")throw std::runtime_error("Mechanical closure must be 0 or 1");
   view_.mechanical_only=value=="1";
   if(view_.mechanical_only && !view_.finite_stages)throw std::runtime_error("Mechanical closure requires finite endpoint");
  }
  view_.fine_next=fine_next->p;view_.internal_offsets=io->p;view_.internal_edges=ie->p;view_.port_resistance=port_resistance->p;view_.original_area=original_area->p;
  view_.active_regions=active_regions.p;
  if(const char* passes=std::getenv("BATTERY_GAS_FREE_SWEEPS"))view_.free_sweeps=std::stoi(passes);
  if(view_.free_sweeps<0||view_.free_sweeps>512)throw std::runtime_error("Free gas sweeps must be 0..512");
  if(const char* exposure=std::getenv("BATTERY_GAS_FREE_EXPOSURE_S")){
   view_.free_exposure=std::stod(exposure);
   if(!(view_.free_exposure>0.&&std::isfinite(view_.free_exposure)))throw std::runtime_error("Invalid free-gas numerical exposure");
   if(!view_.free_sweeps)throw std::runtime_error("Free exposure requires free-sweep mode");
  }
  if(const char* method=std::getenv("BATTERY_GAS_FREE_METHOD")){
   view_.free_parcel=std::string(method)=="parcel";
   if(!view_.free_parcel&&std::string(method)!="finite")throw std::runtime_error("Unknown free-gas method");
   if(view_.free_parcel&&!view_.free_sweeps)throw std::runtime_error("Free parcels require explicit revisit mode");
  }
  view_.free_quiet=std::getenv("BATTERY_GAS_FREE_QUIET")&&std::stoi(std::getenv("BATTERY_GAS_FREE_QUIET"))!=0;
  view_.free_busy=free_busy.p;
  if(view_.free_sweeps){
   if(!view_.finite_stages||!view_.mechanical_only||view_.interleaved_mixing)
    throw std::runtime_error("Free revisits require finite mechanical closure and deferred mixing");
   std::vector<int> free(n),ids;kg::Network graph;graph.initial=original.initial;
   for(int i=0;i<n;++i){free[i]=mass.bindings[i].thermal_volume<0;
    if(free[i]&&off[own[i]+1]-off[own[i]]!=1)throw std::runtime_error("Free revisit requires singleton free volumes");}
   for(int e=0;e<ne;++e){auto edge=original.edges[e];if(free[edge.a]&&free[edge.b]){graph.edges.push_back(edge);ids.push_back(e);}}
   kg::schedule(graph);std::vector<int> fc{0},fe;
   for(const auto& color:graph.colors){for(int e:color)fe.push_back(ids[e]);fc.push_back(fe.size());}
   free_nodes=array(free);free_co=array(fc);free_ce=array(fe);free_order=std::make_unique<DeviceArray<int>>(graph.colors.size());
   view_.free_colors=graph.colors.size();view_.free_nodes=free_nodes->p;
   view_.free_color_offsets=free_co->p;view_.free_color_edges=free_ce->p;view_.free_order=free_order->p;
  }
  reset();
  if(const char* file=std::getenv("BATTERY_GAS_REGION_LAYOUT")){J j={{"free_method",view_.free_parcel?"parcel":"finite"},{"free_exposure_s",view_.free_exposure},{"free_quiet",view_.free_quiet},{"free_sweeps",view_.free_sweeps},{"free_colors",view_.free_colors},{"pressure_closure",view_.mechanical_only?"mechanical_orifice_with_separate_diffusion":"kinetic_counterexchange"},{"finite_stages",view_.finite_stages},{"mixing_order",view_.interleaved_mixing?"interleaved":"deferred"},{"max_members",limit},{"nodes_before",n},{"regions",ng},{"faces_before",ne},{"membrane_bundles",coarse.edges.size()},{"colors",coarse.colors.size()},{"owner",own},{"members",mem},{"offsets",off},{"access_resistance",ar},{"access_mode",access_enabled?"centre_paths":"physical_faces"},{"scope","candidate hybrid; access closure explicit, no accuracy claim"}};std::ofstream f(file);f<<j.dump(2)<<'\n';if(!f)throw std::runtime_error("Cannot save explicit regional layout");}
 }
 batched_gas::RegionView view()const{auto v=view_;v.plans=plan_candidate->p;return v;}
};
