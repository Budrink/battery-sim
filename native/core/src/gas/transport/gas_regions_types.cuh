#pragma once
namespace battery::batched_gas {
// All mutable region state is scratch reconstructed from the accepted fine
// state. Geometry is immutable for this qualification version.
struct RegionPlan {
 unsigned epoch=0; bool merged=false; double horizon=0.;
 unsigned next_check=0,refreshes=0;
 double pressure_span=0.;
};
struct RegionView {
 int count=0,edges=0,colors=0;
 const int *offsets=nullptr,*members=nullptr,*owner=nullptr;
 const int *face_offsets=nullptr,*faces=nullptr,*face_sign=nullptr;
 const int *color_offsets=nullptr,*color_edges=nullptr;
 const int *tree_parent=nullptr,*tree_face=nullptr;
 const double *access_resistance=nullptr;
 kawasaki::Edge* topology=nullptr;
 kawasaki::Node *initial=nullptr,*next=nullptr;
 kawasaki::Clock* clocks=nullptr;
 GasChannelState* channels=nullptr;
 Proposal* proposals=nullptr;
 int* order=nullptr;
 double* face_weight=nullptr;
 double* fine_flux=nullptr; // six extensive increments, from -> to
 double* subtree=nullptr;
 bool adaptive=false;
 bool interleaved_mixing=false;
 bool mechanical_only=false; // explicit alternative pressure closure; keep physical-face diffusion
 int finite_stages=0; // explicit research mode; zero preserves the prior MC
 RegionPlan* plans=nullptr;
 kawasaki::Node* fine_next=nullptr;
 const int *internal_offsets=nullptr,*internal_edges=nullptr;
 const double *port_resistance=nullptr,*original_area=nullptr;
 int* active_regions=nullptr;
 // Local free-volume network revisits. Static coloring is built once;
 // fine pressures and physical channel ledgers remain authoritative.
 int free_sweeps=0,free_colors=0;
 const int *free_nodes=nullptr,*free_color_offsets=nullptr,*free_color_edges=nullptr;
 int* free_order=nullptr;
 bool free_parcel=false;
 double free_exposure=0.;bool free_quiet=false;int* free_busy=nullptr;
};
}
