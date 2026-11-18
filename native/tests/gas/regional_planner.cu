#include "../../core/src/gas/transport/gas_device_context.cuh"
#include "../../core/src/gas/transport/gas_regions_types.cuh"
#include "../../core/src/gas/transport/region_planner.cuh"
#include <cstdio>
using namespace battery;
using namespace battery::batched_gas;
__host__ __device__ RegionPlan evaluate(int mode){
 kg::Node nodes[3];kg::Edge edges[2];GasChannelState channels[2];kg::Settings s;
 int offsets[]{0,2,3},members[]{0,1,2},io[]{0,1,1},ie[]{0},adj[]{0,1,3,4},inc[]{0,0,1,1};
 double area[]{mode==2?1e-14:(mode>=9?1e-9:1e-5),1e-5};RegionPlan plans[2];RegionView r;
 r.adaptive=true;r.offsets=offsets;r.members=members;r.internal_offsets=io;r.internal_edges=ie;r.original_area=area;r.plans=plans;
 for(int i=0;i<3;++i){double p=i==2?150000.:100000.;
  if(mode==0||mode==8)p=100000.;if(mode==9&&i==2)p=100101.;if(mode==11&&i==2)p=100050.;
  nodes[i].volume=1e-8;nodes[i].mass=p*1e-8/(s.R*300.);nodes[i].solid_capacity=1.;nodes[i].energy=(1.+s.cv*nodes[i].mass)*300.;}
 for(int e=0;e<2;++e){edges[e].a=e;edges[e].b=e+1;edges[e].cd=.7;channels[e].open=true;channels[e].effective_area_m2=area[e];}
 if(mode>=3&&mode<=8){plans[0].epoch=1;plans[0].next_check=10;plans[0].horizon=.005;plans[0].pressure_span=50000.;}
 if(mode==3){plans[0].merged=true;channels[0].open=false;}
 if(mode==5)plans[0].epoch=10;
 if(mode==6)plans[0].horizon=.01;
 if(mode==7){plans[0].pressure_span=1.;plans[0].next_check=1000;}
 if(mode==8)plans[0].merged=true;
 plan_region(0,r,nodes,edges,channels,adj,inc,s,.005);
 return plans[0];
}
__host__ __device__ bool check(int mode,const RegionPlan& p){
 bool expected=mode==1||mode==5||mode==6||mode==7;
 if(p.merged!=expected)return false;
 if((mode==0||mode==4||mode==8||mode==11)&&p.refreshes!=0)return false;
 if((mode==1||mode==5||mode==6||mode==7)&&p.refreshes!=1)return false;
 if(mode==9&&p.next_check-p.epoch<=evaluate(10).next_check-evaluate(10).epoch)return false;
 return true;
}
__global__ void run(RegionPlan* result){int i=threadIdx.x;if(i<12)result[i]=evaluate(i);}
int main(){RegionPlan*d;auto e=cudaMalloc(&d,12*sizeof(RegionPlan));if(e){puts(cudaGetErrorString(e));return 2;}
 run<<<1,32>>>(d);RegionPlan a[12];e=cudaMemcpy(a,d,sizeof(a),cudaMemcpyDeviceToHost);cudaFree(d);if(e){puts(cudaGetErrorString(e));return 2;}
 for(int i=0;i<12;++i){auto cpu=evaluate(i);if(!check(i,a[i])||!check(i,cpu)||cpu.next_check!=a[i].next_check||cpu.refreshes!=a[i].refreshes){printf("failed %d GPU%d CPU%d interval%u\n",i,check(i,a[i]),check(i,cpu),a[i].next_check-a[i].epoch);return 1;}}
 puts("{\"cpu_cuda_checks\":12,\"passed\":true,\"checks\":[\"equal pressure\",\"future inflow\",\"slow pore\",\"immediate closed membrane\",\"reuse plan\",\"scheduled refresh\",\"changed interval\",\"immediate front wake\",\"immediate quiet fallback\",\"low gradient slower refresh\",\"high gradient faster refresh\",\"near-uniform fine-only\"]}");}
