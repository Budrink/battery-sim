// Live nonnegative carrier factors and categorical probabilities. No cached values.
__global__ void endpoint_weights(gm::Gas g,const double* z,const gm::Face* flux,double h,double2* w){
 int edge=blockIdx.x*blockDim.x+threadIdx.x;if(edge>=g.ne)return;
 auto ij=g.edges[edge];auto a=gm::local(g,z,ij.x),b=gm::local(g,z,ij.y);
 double k=g.conductance[edge],gamma=1.+1./g.cv_r,sonic=gamma*pow(2./(gamma+1.),(gamma+1.)/(gamma-1.));
 double entropy=g.cv_r*log(b.t/a.t)+log(g.volume[ij.y]*a.m/(b.m*g.volume[ij.x]));
 double sa=fmin(0.,entropy+(g.cv_r+1.)*(a.t/b.t-1.)),sb=fmin(0.,-entropy+(g.cv_r+1.)*(b.t/a.t-1.));
 double exchange=k*sqrt(a.m*b.m/(g.volume[ij.x]*g.volume[ij.y])*sonic*sqrt(a.t*b.t)*exp(sa+sb));
 double q=flux[edge].q,c=flux[edge].mixing,large=.5*(hypot(q,2.*exchange)+fabs(q)),small=large>0.?exchange*exchange/large:0.;
 double ab=q>=0.?large:small,ba=q>=0.?small:large;
 w[2*edge]={h*(ab+c)/a.m,h*(gamma*ab+c)*a.t/a.e};
 w[2*edge+1]={h*(ba+c)/b.m,h*(gamma*ba+c)*b.t/b.e};
}
__global__ void endpoint_matrix(gm::Gas g,gm::Graph graph,const double2* w,const double* stock,gm::Block* matrix,double* rhs){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=g.n)return;double dm=1.,de=1.;
 for(int p=g.offset[i];p<g.offset[i+1];++p){auto a=g.adj[p];int direction=a.y<0?0:1;auto outgoing=w[2*a.x+direction],incoming=w[2*a.x+1-direction];dm+=outgoing.x;de+=outgoing.y;auto v=matrix[a.z];v.a-=incoming.x;v.d-=incoming.y;matrix[a.z]=v;}
 matrix[graph.diag[i]]={dm,0.,0.,de};rhs[2*i]=stock[2*i];rhs[2*i+1]=stock[2*i+1];
}
__global__ void endpoint_lu(gm::Graph graph,const gm::Block* lu,const int* rowindex,double2* out,int* error){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=graph.nnz)return;auto v=lu[k];bool diag=graph.col[k]==rowindex[k];
 if(!isfinite(v.a)||!isfinite(v.d)||v.b!=0.||v.c!=0.||(diag?(v.a<=0.||v.d<=0.):(v.a>0.||v.d>0.)))atomicExch(error,1);
 out[k]={v.a,v.d};
}
__global__ void endpoint_cdf(int n,int direction,mc::Pass p,const int* offsets,const int* order,const int* slot,const int* rowindex,const int* diag,const double2* lu,double2* retained,int* error){
 int col=blockIdx.x*blockDim.x+threadIdx.x;if(col>=n)return;double m=0.,e=0.;
 for(int pos=offsets[col];pos<offsets[col+1];++pos){int arc=order[pos],k=slot[arc];auto v=lu[k];double bm=-v.x,be=-v.y;
  if(direction){int row=rowindex[k];auto dr=lu[diag[col]],wi=retained[row],wj=retained[col];bm*=wi.x/(dr.x*wj.x);be*=wi.y/(dr.y*wj.y);}
  if(!(bm>=0.)||!(be>=0.))atomicExch(error,2);
  const_cast<double*>(p.bm)[arc]=m;const_cast<double*>(p.be)[arc]=e;m+=bm;e+=be;const_cast<double*>(p.em)[arc]=m;const_cast<double*>(p.ee)[arc]=e;
 }
 const_cast<double*>(p.om)[col]=m;const_cast<double*>(p.oe)[col]=e;
 if(!(m<1.)||!(e<1.))atomicExch(error,3);if(!direction)retained[col]={1.-m,1.-e};
}
__global__ void endpoint_mean(int n,const double* initial,mc::Pass lower,mc::Pass upper,double* y,double* z){
 auto grid=cg::this_grid();int thread=blockIdx.x*blockDim.x+threadIdx.x,lane=thread%32,warp=thread/32,warps=gridDim.x*blockDim.x/32;
 for(int i=thread;i<n*6;i+=gridDim.x*blockDim.x)y[i]=initial[i];grid.sync();
 for(int pass=0;pass<2;++pass){auto p=pass?upper:lower;double* current=z+size_t(pass)*n*6;
  for(int level=0;level<p.levels;++level){
   for(int pos=p.offset[level]+warp;pos<p.offset[level+1];pos+=warps){int node=p.nodes[pos];double sum[6]{};
    for(int arc=p.row[node]+lane;arc<p.row[node+1];arc+=32){int j=p.donor[arc];double fm=p.em[arc]-p.bm[arc],fe=p.ee[arc]-p.be[arc];for(int f=0;f<6;++f)sum[f]+=(f==5?fe:fm)*current[j*6+f];}
    for(int f=0;f<6;++f)for(int offset=16;offset;offset/=2)sum[f]+=__shfl_down_sync(0xffffffff,sum[f],offset);
    if(!lane)for(int f=0;f<6;++f){sum[f]+=y[node*6+f];current[node*6+f]=sum[f];y[node*6+f]=(1.-(f==5?p.oe[node]:p.om[node]))*sum[f];}
   }grid.sync();
  }
 }
}
__global__ void endpoint_quantum(int n,const double* initial,const double* mean,const double* current,mc::Pass lower,int strata,double* quantum,int* error){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 for(int c=0;c<2;++c){int f=c?5:0;double intermediate=current[i*6+f]*(1.-(c?lower.oe[i]:lower.om[i]));double q=fmin(initial[i*6+f],fmin(intermediate,mean[i*6+f]))/strata;
  if(!(q>0.)||!isfinite(q)){atomicExch(error,4);continue;}atomicMin((unsigned long long*)(quantum+c),__double_as_longlong(q));}
}
__global__ void endpoint_counts(int n,const double* current,mc::Pass lower,mc::Pass upper,int strata,const double* quantum,int* error){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 // A shared absolute quantum can request >2^52 virtual packets for a large
 // reservoir. Bound ONLY this numerical integer budget, never an inventory
 // or flux, and still require the retained count at every node. The extra
 // categorical quadrature error must pass the same independent MC check.
 constexpr double maximum_packets=0x1p50;
 for(int direction=0;direction<2;++direction){auto p=direction?upper:lower;for(int c=0;c<2;++c){double count=fmin(maximum_packets,ceil(current[(size_t(direction)*n+i)*6+(c?5:0)]/quantum[c]));double absorb=1.-(c?p.oe[i]:p.om[i]);
  if(!(count>0.)||count>0x1p52||count*absorb<strata*.999999)atomicExch(error,5);const_cast<double*>(c?p.ke:p.km)[i]=count;}}
}
__global__ void endpoint_stock(int n,const double* payload,double* stock){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){stock[2*i]=payload[i*6];stock[2*i+1]=payload[i*6+5];}}
// Error scales are numerical controls, not physical inventory floors.
// T/P 0.5%, O2/vapor mass fraction 0.0025, chemical/latent potential 1 K.
__global__ void endpoint_compare(gm::Gas gas,const double* coarse,const double* fine,double accuracy,double* norm){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=gas.n)return;auto a=coarse+i*6,b=fine+i*6;double ma=a[0],mb=b[0],ta=a[5]/(ma+gas.capacity[i]),tb=b[5]/(mb+gas.capacity[i]);
 gm::maximum(norm,fabs(ta/tb-1.)/(.005*accuracy));gm::maximum(norm,fabs(ma*ta/(mb*tb)-1.)/(.005*accuracy));
 for(int f:{2,3})gm::maximum(norm+1,fabs(a[f]/ma-b[f]/mb)/(gas.mass_reference*.0025*accuracy));
 double capacity=(mb+gas.capacity[i])*gas.mass_reference*gas.mixing->settings.cv;
 for(int f:{1,4})gm::maximum(norm+2,fabs(a[f]-b[f])/(capacity*accuracy));
}
