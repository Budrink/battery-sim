// All-CUDA global implicit gas-only mean endpoint. Isolated qualification.
// Same compressible/orifice/enthalpy equations as global_endpoint_reference.py.
// No stochastic sampler, no Sik, no coupled-core installation.
#define main block_lu_benchmark_main
#include "block_lu.cu"
#undef main
#include <chrono>
#include "global_mixing.hpp"

struct Face {double q,heat,c,mixing,dc[5],dh[5];};
struct Gas {int n,ne;double cv_r;const int2* edges;const int *offset;const int3* adj;const double *volume,*capacity,*conductance;const global_endpoint_mixing::Law* mixing=nullptr;const battery::kawasaki::Edge* physical_edges=nullptr;double mass_reference=0.;};
struct Local {double m,e,t,p,theta;};
__device__ Local local(const Gas& g,const double* z,int i){double m=exp(z[2*i]),e=exp(z[2*i+1]),t=e/(m+g.capacity[i]);return {m,e,t,m*t/g.volume[i],m/(m+g.capacity[i])};}
__device__ double force(const Gas& g,Local a,Local b){
 double gamma=1.+1./g.cv_r,sonic=gamma*pow(2./(gamma+1.),(gamma+1.)/(gamma-1.)),critical=pow(2./(gamma+1.),gamma/(gamma-1.));
 bool forward=a.p>=b.p;Local hi=forward?a:b,lo=forward?b:a;double lr=log(lo.p/hi.p);
 double f2=lo.p/hi.p<=critical?sonic:2.*gamma/(gamma-1.)*exp(2./gamma*lr)*(-expm1((gamma-1.)/gamma*lr));
 return (forward?1.:-1.)*hi.p*hi.p*f2/hi.t;
}
__device__ void maximum(double* value,double candidate){if(!isfinite(candidate))candidate=INFINITY;atomicMax((unsigned long long*)value,__double_as_longlong(candidate));}
__global__ void initialize_nodes(Gas g,const double* stock,double* z){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<2*g.n)z[i]=log(stock[i]);}
__global__ void initialize_faces(Gas g,double* z,double* pscale){int edge=blockIdx.x*blockDim.x+threadIdx.x;if(edge<g.ne){auto ij=g.edges[edge];auto a=local(g,z,ij.x),b=local(g,z,ij.y);double f=force(g,a,b);z[2*g.n+edge]=g.conductance[edge]>0.?copysign(sqrt(fabs(f)),f):0.;double p=fmax(a.p,b.p);pscale[edge]=p*p;}}
template<bool Jacobian> __global__ void faces(Gas g,const double* z,const double* pscale,Face* out,double* norm){
 int edge=blockIdx.x*blockDim.x+threadIdx.x;if(edge>=g.ne)return;
 auto ij=g.edges[edge];auto a=local(g,z,ij.x),b=local(g,z,ij.y);double k=g.conductance[edge],zq=z[2*g.n+edge],q=k*zq;
 if(k==0.){Face f{};f.c=zq;f.dc[4]=1.;out[edge]=f;maximum(norm,fabs(zq)/pscale[edge]);return;}
 double gamma=1.+1./g.cv_r,sonic=gamma*pow(2./(gamma+1.),(gamma+1.)/(gamma-1.)),critical=pow(2./(gamma+1.),gamma/(gamma-1.));
 double entropy=g.cv_r*log(b.t/a.t)+log(g.volume[ij.y]*a.m/(b.m*g.volume[ij.x]));
 double sa=fmin(0.,entropy+(g.cv_r+1.)*(a.t/b.t-1.)),sb=fmin(0.,-entropy+(g.cv_r+1.)*(b.t/a.t-1.));
 double exchange=k*sqrt(a.m*b.m/(g.volume[ij.x]*g.volume[ij.y])*sonic*sqrt(a.t*b.t)*exp(sa+sb));
 double hyp=hypot(q,2.*exchange),large=.5*(hyp+fabs(q)),small=large>0?exchange*exchange/large:0.;bool forward=q>=0;
 double ab=forward?large:small,ba=forward?small:large;
 bool positive=a.p>=b.p;Local hi=positive?a:b,lo=positive?b:a;double sign=positive?1.:-1.,lr=log(lo.p/hi.p),r1=exp(2./gamma*lr),r2=exp((gamma+1.)/gamma*lr);bool choked=lo.p/hi.p<=critical;
 double f2=choked?sonic:2.*gamma/(gamma-1.)*r1*(-expm1((gamma-1.)/gamma*lr));
 Face f{};f.q=q;f.heat=gamma*(a.t*ab-b.t*ba);f.c=zq*fabs(zq)-sign*hi.p*hi.p*f2/hi.t;
 global_endpoint_mixing::Value mix{};
 if(g.mixing){
  const auto& law=*g.mixing;auto ed=g.physical_edges[edge];double mr=g.mass_reference;
  ed.area=k*1e-6/(ed.cd*ed.stencil_weight)*sqrt(ed.hydraulic_resistance_factor/(law.settings.R*300.));
  battery::kawasaki::Node na{a.m*mr,a.e*mr*law.settings.cv*300.,g.volume[ij.x]*1e-6,g.capacity[ij.x]*mr*law.settings.cv};
  battery::kawasaki::Node nb{b.m*mr,b.e*mr*law.settings.cv*300.,g.volume[ij.y]*1e-6,g.capacity[ij.y]*mr*law.settings.cv};
  mix=global_endpoint_mixing::evaluate(na,nb,ed,law,q*mr);f.mixing=mix.g/mr;f.heat+=f.mixing*(a.t-b.t);
 }
 maximum(norm,fabs(f.c)/pscale[edge]);
 if constexpr(Jacobian){
  double df2=choked?0.:2.*gamma/(gamma-1.)*(2./gamma*r1-(gamma+1.)/gamma*r2);
  for(int j=0;j<5;++j){
   double lma=j==0,lmb=j==1,lta=(j==2)-a.theta*(j==0),ltb=(j==3)-b.theta*(j==1),lpa=lma+lta,lpb=lmb+ltb,dq=j==4?k:0.;
   double dsa=sa<0?((g.cv_r+1.)*a.t/b.t-g.cv_r)*(lta-ltb)+lma-lmb:0.;
   double dsb=sb<0?((g.cv_r+1.)*b.t/a.t-g.cv_r)*(ltb-lta)+lmb-lma:0.;
   double le=.5*(lma+lmb+.5*(lta+ltb)+dsa+dsb),safehyp=hyp>0?hyp:1.,safelarge=large>0?large:1.;
   double dl=.5*(q/safehyp+(q>=0?1.:-1.))*dq+2.*exchange*exchange/safehyp*le,ds=small*(2.*le-dl/safelarge),dab=forward?dl:ds,dba=forward?ds:dl;
   f.dh[j]=gamma*(a.t*(dab+ab*lta)-b.t*(dba+ba*ltb));
   if(g.mixing){double dg=(mix.log_mass_a*lma+mix.log_mass_b*lmb+mix.temperature_a*a.t*300.*lta+mix.temperature_b*b.t*300.*ltb)/g.mass_reference+mix.flow*dq;f.dh[j]+=f.mixing*(a.t*lta-b.t*ltb)+dg*(a.t-b.t);}
   double lph=positive?lpa:lpb,lpl=positive?lpb:lpa,lth=positive?lta:ltb;
   f.dc[j]=-sign*hi.p*hi.p/hi.t*(f2*(2.*lph-lth)+df2*(lpl-lph))+(j==4?2.*fabs(zq):0.);
  }
 }
 out[edge]=f;
}
__global__ void residual_nodes(Gas g,const double* z,const double* stock,const Face* f,double h,double* ru,double* norm){
 int node=blockIdx.x*blockDim.x+threadIdx.x;if(node>=g.n)return;double mass=0.,heat=0.;
 for(int pos=g.offset[node];pos<g.offset[node+1];++pos){auto adj=g.adj[pos];mass+=adj.y*f[adj.x].q;heat+=adj.y*f[adj.x].heat;}
 double rm=exp(z[2*node])-stock[2*node]-h*mass,re=exp(z[2*node+1])-stock[2*node+1]-h*heat;ru[2*node]=rm;ru[2*node+1]=re;
 maximum(norm,fmax(fabs(rm)/stock[2*node],fabs(re)/stock[2*node+1]));
}
__global__ void basis(Gas g,const double* z,const double* stock,Block* left,Block* right){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=g.n)return;auto v=local(g,z,i);double theta=v.theta,eta=theta/(g.cv_r+theta),lm=stock[2*i]/v.m,le=stock[2*i+1]/v.e;
 left[i]={(1.-theta)*lm,le,(-theta-eta*(1.-theta))*lm,(1.-eta)*le};right[i]={1.-eta,-1.,theta+(1.-theta)*eta,1.-theta};
}
__global__ void assemble(Gas g,Graph graph,const double* z,const double* stock,const Face* f,const double* ru,const double* pscale,double h,double damping,Block* values,double* b,const Block* left,const Block* right,int* invalid){
 int node=blockIdx.x*blockDim.x+threadIdx.x;if(node>=g.n)return;
 Block self{exp(z[2*node]),0.,0.,exp(z[2*node+1])};double bm=-ru[2*node],be=-ru[2*node+1];
 for(int pos=g.offset[node];pos<g.offset[node+1];++pos){auto adj=g.adj[pos];Face v=f[adj.x];auto ends=g.edges[adj.x];int neighbor=adj.y<0?ends.y:ends.x,selfcol=adj.y<0?0:1,othercol=1-selfcol;
  double d=v.dc[4]+damping*sqrt(pscale[adj.x]);if(!(d>0.)){atomicExch(invalid,1);continue;}
  double k=g.conductance[adj.x],fm[4],fe[4];for(int j=0;j<4;++j){fm[j]=-k*v.dc[j]/d;fe[j]=v.dh[j]-v.dh[4]*v.dc[j]/d;}
  double weight=-h*adj.y;
  self.a+=weight*fm[selfcol];self.b+=weight*fm[selfcol+2];self.c+=weight*fe[selfcol];self.d+=weight*fe[selfcol+2];
  Block off{weight*fm[othercol]/stock[2*node],weight*fm[othercol+2]/stock[2*node],weight*fe[othercol]/stock[2*node+1],weight*fe[othercol+2]/stock[2*node+1]};off=product(product(left[node],off),right[neighbor]);
  Block old=values[adj.z];old.a+=off.a;old.b+=off.b;old.c+=off.c;old.d+=off.d;values[adj.z]=old;
  bm+=weight*k*v.c/d;be+=weight*v.dh[4]*v.c/d;
 }
 self.a/=stock[2*node];self.b/=stock[2*node];self.c/=stock[2*node+1];self.d/=stock[2*node+1];values[graph.diag[node]]=product(product(left[node],self),right[node]);
 bm/=stock[2*node];be/=stock[2*node+1];Block l=left[node];b[2*node]=l.a*bm+l.b*be;b[2*node+1]=l.c*bm+l.d*be;
}
__global__ void delta_nodes(Gas g,const Block* right,const double* solution,double* delta,double* maxdu){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<g.n){Block r=right[i];double p=solution[2*i],s=solution[2*i+1];delta[2*i]=r.a*p+r.b*s;delta[2*i+1]=r.c*p+r.d*s;maximum(maxdu,fmax(fabs(delta[2*i]),fabs(delta[2*i+1])));}}
__global__ void delta_faces(Gas g,const Face* f,const double* pscale,double damping,double* delta){int edge=blockIdx.x*blockDim.x+threadIdx.x;if(edge<g.ne){Face v=f[edge];auto ij=g.edges[edge];double rhs=v.c+v.dc[0]*delta[2*ij.x]+v.dc[1]*delta[2*ij.y]+v.dc[2]*delta[2*ij.x+1]+v.dc[3]*delta[2*ij.y+1];delta[2*g.n+edge]=-rhs/(v.dc[4]+damping*sqrt(pscale[edge]));}}
__global__ void trial_coordinates(int size,const double* z,const double* delta,double alpha,double* trial){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<size)trial[i]=z[i]+alpha*delta[i];}
__global__ void reconstruct(Gas g,const double* z,const double* old,const Face* f,double h,double* next,double* law,int* invalid){
 int node=blockIdx.x*blockDim.x+threadIdx.x;if(node<g.n){double m=0.,e=0.;for(int pos=g.offset[node];pos<g.offset[node+1];++pos){auto adj=g.adj[pos];m+=adj.y*f[adj.x].q;e+=adj.y*f[adj.x].heat;}m=old[2*node]+h*m;e=old[2*node+1]+h*e;next[2*node]=m;next[2*node+1]=e;if(!(m>0.)||!(e>0.)||!isfinite(m)||!isfinite(e))atomicExch(invalid,1);}
 if(node<g.ne){auto ij=g.edges[node];double force0=force(g,local(g,z,ij.x),local(g,z,ij.y));double physical=g.conductance[node]*copysign(sqrt(fabs(force0)),force0);maximum(law,h*fabs(f[node].q-physical)/fmin(old[2*ij.x],old[2*ij.y]));}
}
template<class T> T* allocate(size_t n){T* v;CUDA(cudaMalloc(&v,n*sizeof(T)));return v;}
#ifndef GLOBAL_ENDPOINT_LIBRARY
int main(int argc,char** argv)try{
 if(argc!=6&&argc!=7)throw std::runtime_error("usage: global-be PATTERN GAS_INPUT DT STAGES OUTPUT_BINARY [MIXING_METADATA]");
 if(std::ifstream(argv[5]).good())throw std::runtime_error("output exists; preserve previous replay");
 Context c(argv[1],32);Graph graph=c.g;Gas g{};std::ifstream in(argv[2],std::ios::binary);auto h=read<int>(in,2);g.n=h[0];g.ne=h[1];g.cv_r=read<double>(in,1)[0];int n=g.n,ne=g.ne,size=2*n+ne;
 if(n!=graph.n)throw std::runtime_error("symbolic graph mismatch");auto host_edges=read<int2>(in,ne);g.edges=device(host_edges);g.offset=device(read<int>(in,n+1));g.adj=device(read<int3>(in,2*ne));auto perm=read<int>(in,n);
 auto volume=read<double>(in,n),capacity=read<double>(in,n);g.volume=device(volume);g.capacity=device(capacity);g.conductance=device(read<double>(in,ne));auto initial=read<double>(in,2*n);
 if(argc==7){
  std::ifstream metadata(argv[6],std::ios::binary);auto header=read<int>(metadata,5);if(header[0]!=1||header[1]!=n||header[2]!=ne||header[3]!=sizeof(battery::kawasaki::Settings)||header[4]!=sizeof(battery::kawasaki::Edge))throw std::runtime_error("physical mixing metadata shape/ABI mismatch");
  auto coefficients=read<double>(metadata,2);global_endpoint_mixing::Law law;law.molecular=coefficients[0];law.entrainment=coefficients[1];law.settings=read<battery::kawasaki::Settings>(metadata,1)[0];auto topology=read<battery::kawasaki::Edge>(metadata,ne);
  if(law.settings.mixing_connectivity.radiation_coefficient_w_per_k4!=0.||std::abs(law.settings.cv/law.settings.R-g.cv_r)>1e-12)throw std::runtime_error("unqualified mixing constitutive branch or gas constants");
  std::vector<int> inverse(n);for(int i=0;i<n;++i)inverse[perm[i]]=i;
  for(int e=0;e<ne;++e)if(inverse[topology[e].a]!=host_edges[e].x||inverse[topology[e].b]!=host_edges[e].y)throw std::runtime_error("mixing topology differs from pressure graph");
  g.mixing=device(std::vector<global_endpoint_mixing::Law>{law});g.physical_edges=device(topology);g.mass_reference=101325e-6/(law.settings.R*300.);
 }
 double *stock=device(initial),*next=allocate<double>(2*n),*z=allocate<double>(size),*trial=allocate<double>(size),*delta=allocate<double>(size),*pscale=allocate<double>(ne),*ru=allocate<double>(2*n),*trialru=allocate<double>(2*n),*normdev=allocate<double>(1);int* invalid=allocate<int>(1);
 Face *flux=allocate<Face>(ne),*trialflux=allocate<Face>(ne),*jac=allocate<Face>(ne);Block *left=allocate<Block>(n),*right=allocate<Block>(n);
 double dt=std::stod(argv[3]);int stages=std::stoi(argv[4]);auto start=std::chrono::steady_clock::now();int total_iterations=0,total_linear=0;
 auto evaluate=[&](const double* state,Face* f,double* residual,double step){CUDA(cudaMemset(normdev,0,sizeof(double)));faces<false><<<(ne+127)/128,128>>>(g,state,pscale,f,normdev);residual_nodes<<<(n+127)/128,128>>>(g,state,stock,f,step,residual,normdev);double norm;CUDA(cudaMemcpy(&norm,normdev,sizeof(double),cudaMemcpyDeviceToHost));return norm;};
 std::cout<<std::setprecision(17);
 for(int stage=0;stage<stages;++stage){double step=dt*(2.*stage+1.)/(stages*stages);
  initialize_nodes<<<(2*n+127)/128,128>>>(g,stock,z);initialize_faces<<<(ne+127)/128,128>>>(g,z,pscale);double norm=evaluate(z,flux,ru,step);int iteration=0;
  for(;iteration<60&&norm>=2e-10;++iteration){
   CUDA(cudaMemset(normdev,0,sizeof(double)));faces<true><<<(ne+127)/128,128>>>(g,z,pscale,jac,normdev);basis<<<(n+127)/128,128>>>(g,z,stock,left,right);bool accepted=false;
   for(double damping:{0.,1e-8,1e-6,1e-4,1e-2,1.}){
    CUDA(cudaMemset(invalid,0,sizeof(int)));CUDA(cudaMemset(c.a,0,graph.nnz*sizeof(Block)));assemble<<<(n+127)/128,128>>>(g,graph,z,stock,jac,ru,pscale,step,damping,c.a,c.rhs,left,right,invalid);int bad;CUDA(cudaMemcpy(&bad,invalid,sizeof(int),cudaMemcpyDeviceToHost));if(bad)continue;
    void* args[]={&graph,&c.a,&c.lu,&c.inv,&c.rhs,&c.x};CUDA(cudaLaunchCooperativeKernel((void*)factor_solve,32,128,args));void* rargs[]={&graph,&c.a,&c.lu,&c.inv,&c.rhs,&c.x,&c.r,&c.delta};for(int k=0;k<2;++k)CUDA(cudaLaunchCooperativeKernel((void*)refine,32,128,rargs));++total_linear;
    CUDA(cudaMemset(normdev,0,sizeof(double)));delta_nodes<<<(n+127)/128,128>>>(g,right,c.x,delta,normdev);delta_faces<<<(ne+127)/128,128>>>(g,jac,pscale,damping,delta);double maxdu;CUDA(cudaMemcpy(&maxdu,normdev,sizeof(double),cudaMemcpyDeviceToHost));if(!std::isfinite(maxdu))continue;double alpha=std::min(1.,2./std::max(2.,maxdu));
    for(int search=0;search<24;++search){trial_coordinates<<<(size+127)/128,128>>>(size,z,delta,alpha,trial);double nextnorm=evaluate(trial,trialflux,trialru,step);if(nextnorm<norm*(1.-1e-4*alpha)){std::swap(z,trial);std::swap(flux,trialflux);std::swap(ru,trialru);norm=nextnorm;accepted=true;break;}alpha*=.5;}
    if(accepted)break;
   }
   if(!accepted)throw std::runtime_error("original nonlinear residual failed line search at stage "+std::to_string(stage)+", iteration "+std::to_string(iteration)+", norm "+std::to_string(norm));
  }
  if(norm>=2e-10)throw std::runtime_error("original nonlinear iteration cap");
  CUDA(cudaMemset(invalid,0,sizeof(int)));CUDA(cudaMemset(normdev,0,sizeof(double)));reconstruct<<<(std::max(n,ne)+127)/128,128>>>(g,z,stock,flux,step,next,normdev,invalid);int bad;double law;CUDA(cudaMemcpy(&bad,invalid,sizeof(int),cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(&law,normdev,sizeof(double),cudaMemcpyDeviceToHost));if(bad)throw std::runtime_error("nonpositive conservative reconstruction");std::swap(stock,next);total_iterations+=iteration;
  std::cout<<"{\"stage\":"<<stage<<",\"iterations\":"<<iteration<<",\"nonlinear_residual\":"<<norm<<",\"face_mass_law_error\":"<<law<<"}\n"<<std::flush;
 }
 CUDA(cudaDeviceSynchronize());double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::vector<double> final(2*n);CUDA(cudaMemcpy(final.data(),stock,2*n*sizeof(double),cudaMemcpyDeviceToHost));
 std::array<long double,2> oldsum{},newsum{};std::vector<double> output(2*n);for(int i=0;i<n;++i){for(int j=0;j<2;++j){oldsum[j]+=initial[2*i+j];newsum[j]+=final[2*i+j];}double t=final[2*i+1]/(final[2*i]+capacity[i]);output[perm[i]]=300*t;output[n+perm[i]]=101325*final[2*i]*t/volume[i];}
 std::ofstream out(argv[5],std::ios::binary);out.write((char*)output.data(),output.size()*sizeof(double));if(!out)throw std::runtime_error("output write failed");
 std::cout<<"{\"scope\":\"all-CUDA frozen global BE mean only; no MC, momentum memory or coupled integration\",\"physical_mixing\":"<<(g.mixing?"true":"false")<<",\"success\":true,\"dt\":"<<dt<<",\"stages\":"<<stages<<",\"iterations\":"<<total_iterations<<",\"linear_solves\":"<<total_linear<<",\"wall_s\":"<<wall<<",\"balance\":["<<(double)(fabsl(newsum[0]-oldsum[0])/oldsum[0])<<","<<(double)(fabsl(newsum[1]-oldsum[1])/oldsum[1])<<"]}\n";
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
#endif
