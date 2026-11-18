#include "battery_native/geometry/control_volume_geometry.hpp"
#include "battery_native/mechanics/deterministic_aperture.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace battery::geometry {
namespace {
constexpr double pi=3.14159265358979323846;
struct Point { double x,y; };
double cross(Point a,Point b) { return a.x*b.y-a.y*b.x; }
double dot(Point a,Point b) { return a.x*b.x+a.y*b.y; }
Point sub(Point a,Point b) { return {a.x-b.x,a.y-b.y}; }
Point at(Point a,Point d,double t) { return {a.x+t*d.x,a.y+t*d.y}; }
using Polygon=std::vector<Point>;
Polygon rectangle(const std::array<double,4>& b) {
    return {{b[0],b[2]},{b[1],b[2]},{b[1],b[3]},{b[0],b[3]}};
}
template<class Distance> Polygon clip(const Polygon& p,Distance distance) {
    Polygon result;
    if(p.empty()) return result;
    auto a=p.back(); double da=distance(a);
    for(auto b:p) {
        const double db=distance(b);
        if((da>=0)!=(db>=0)) result.push_back(at(a,sub(b,a),da/(da-db)));
        if(db>=0) result.push_back(b);
        a=b;da=db;
    }
    return result;
}
// Exact disk/polygon area: split each edge at circle crossings. Integrate a
// triangle inside the disk and a circular sector outside. No sampled area.
double disk_polygon_area(double radius,const Polygon& p) {
    if(radius<=0 || p.empty()) return 0;
    double area=0;
    auto a=p.back();
    for(auto b:p) {
        const auto d=sub(b,a);
        const double aa=dot(d,d),bb=2*dot(a,d),cc=dot(a,a)-radius*radius;
        std::vector<double> cuts{0,1};
        const double discriminant=bb*bb-4*aa*cc;
        if(aa>0 && discriminant>0) for(double sign:{-1.,1.}) {
            const double t=(-bb+sign*std::sqrt(discriminant))/(2*aa);
            if(t>0 && t<1) cuts.push_back(t);
        }
        std::sort(cuts.begin(),cuts.end());
        for(std::size_t i=1;i<cuts.size();++i) {
            const auto u=at(a,d,cuts[i-1]),v=at(a,d,cuts[i]);
            const auto m=at(a,d,(cuts[i-1]+cuts[i])/2);
            area+=dot(m,m)<=radius*radius ? cross(u,v)/2
                : radius*radius*std::atan2(cross(u,v),dot(u,v))/2;
        }
        a=b;
    }
    return std::abs(area);
}
// Centroids only use a fine polygon. Volume, contact and fracture areas above
// remain analytic. This avoids putting the centre of a cut pixel outside it.
Point centroid(double r,const std::array<double,4>& b) {
    Polygon p;
    for(int i=0;i<512;++i) p.push_back({r*std::cos(2*pi*i/512),r*std::sin(2*pi*i/512)});
    p=clip(p,[&](Point q){return q.x-b[0];});
    p=clip(p,[&](Point q){return b[1]-q.x;});
    p=clip(p,[&](Point q){return q.y-b[2];});
    p=clip(p,[&](Point q){return b[3]-q.y;});
    double area=0;Point sum{};
    if(p.empty()) throw std::runtime_error("Empty disk pixel centroid");
    auto a=p.back();
    for(auto c:p) { const double w=cross(a,c);area+=w;sum.x+=(a.x+c.x)*w;sum.y+=(a.y+c.y)*w;a=c; }
    return {sum.x/(3*area),sum.y/(3*area)};
}
}
double disk_rectangle_area(double r,const std::array<double,4>& b) {
    if(r<=0 || b[1]<=b[0] || b[3]<=b[2]) return 0;
    return clipped_disk_area(b[1]-b[0],b[3]-b[2],-(b[0]+b[1])/2,-(b[2]+b[3])/2,r);
}
double cap_pixel_overlap(const Face& a,const Face& b) {
    if(a.cartesian_cap && b.cartesian_cap) {
        const std::array<double,4> bounds{std::max(a.rectangle[0],b.rectangle[0]),
            std::min(a.rectangle[1],b.rectangle[1]),std::max(a.rectangle[2],b.rectangle[2]),
            std::min(a.rectangle[3],b.rectangle[3])};
        return disk_rectangle_area(std::min(a.chart[1],b.chart[1]),bounds);
    }
    const auto& square=a.cartesian_cap?a:b;
    const auto& sector=a.cartesian_cap?b:a;
    auto p=rectangle(square.rectangle);
    const Point lo{std::cos(sector.chart[2]),std::sin(sector.chart[2])},
                hi{std::cos(sector.chart[3]),std::sin(sector.chart[3])};
    if(sector.chart[3]-sector.chart[2]>pi+1e-12)
        throw std::invalid_argument("Cap sector overlap needs a convex angular sector");
    p=clip(p,[&](Point q){return cross(lo,q);});
    p=clip(p,[&](Point q){return cross(q,hi);});
    const double outer=std::min(square.chart[1],sector.chart[1]);
    return std::max(0.,disk_polygon_area(outer,p)-disk_polygon_area(std::min(outer,sector.chart[0]),p));
}
ControlVolumes pixel_disk(double r,double thickness,int n) {
    if(!std::isfinite(r) || !std::isfinite(thickness) || r<=0 || thickness<=0 || n<3 || n>255 || n%2==0)
        throw std::invalid_argument("Disk pixels need an odd grid of 3..255 cells across");
    ControlVolumes out;
    const double pitch=2*r/n;
    std::vector<int> ids(n*n,-1);
    for(int y=0;y<n;++y) for(int x=0;x<n;++x) {
        const std::array<double,4> b{-r+x*pitch,-r+(x+1)*pitch,-r+y*pitch,-r+(y+1)*pitch};
        const double area=disk_rectangle_area(r,b);
        if(area<=pitch*pitch*1e-12) continue;
        const auto c=centroid(r,b); const int id=int(out.volumes.size());ids[x+n*y]=id;
        out.volumes.push_back({{c.x,c.y,0},{b[0],b[2],-thickness/2},{b[1],b[3],thickness/2},area*thickness});
        for(int sign:{-1,1}) {
            Face f{id,-1,{c.x,c.y,sign*thickness/2},{0,0,double(sign)},area,thickness/2,0,2,
                sign>0?"+z":"-z",{0,r,0,2*pi,-thickness/2,thickness/2}};
            f.cartesian_cap=true;f.rectangle=b;out.faces.push_back(f);
        }
        // Exact circumference fragments, split at square edges and material
        // quadrant boundaries, preserve cap/barrel seam areas.
        std::vector<double> angles{0,2*pi};
        for(int k=0;k<4;++k) { double a=-pi/4+k*pi/2;if(a<0)a+=2*pi;angles.push_back(a); }
        for(double xx:{b[0],b[1]}) if(std::abs(xx)<r) { double a=std::acos(xx/r);angles.push_back(a);angles.push_back(2*pi-a); }
        for(double yy:{b[2],b[3]}) if(std::abs(yy)<r) { double a=std::asin(yy/r);if(a<0)a+=2*pi;angles.push_back(a);a=pi-std::asin(yy/r);if(a>=2*pi)a-=2*pi;angles.push_back(a); }
        std::sort(angles.begin(),angles.end());
        for(std::size_t k=1;k<angles.size();++k) {
            const double lo=angles[k-1],hi=angles[k],mid=(lo+hi)/2;
            if(hi-lo<1e-12)continue;
            const double xx=r*std::cos(mid),yy=r*std::sin(mid);
            if(xx<b[0]-1e-12 || xx>b[1]+1e-12 || yy<b[2]-1e-12 || yy>b[3]+1e-12)continue;
            constexpr const char* labels[]{"+x","+y","-x","-y"};
            const int q=int(std::fmod(mid+pi/4,2*pi)/(pi/2));
            const double distance=std::max(1e-12,(xx-c.x)*std::cos(mid)+(yy-c.y)*std::sin(mid));
            out.faces.push_back({id,-1,{xx,yy,0},{std::cos(mid),std::sin(mid),0},r*(hi-lo)*thickness,
                distance,0,0,labels[q],{r,r,lo,hi,-thickness/2,thickness/2}});
        }
    }
    for(int y=0;y<n;++y) for(int x=0;x<n;++x) {
        const int a=ids[x+n*y];if(a<0)continue;
        for(int axis=0;axis<2;++axis) {
            const int xx=x+(axis==0),yy=y+(axis==1);
            if(xx>=n || yy>=n)continue;
            const int b=ids[xx+n*yy];if(b<0)continue;
            const double cut=-r+(axis==0?x+1:y+1)*pitch;
            const double limit=std::sqrt(std::max(0.,r*r-cut*cut));
            const int along=axis==0?y:x;
            const double lo=std::max(-limit,-r+along*pitch),hi=std::min(limit,-r+(along+1)*pitch);
            if(hi<=lo)continue;
            const auto ca=out.volumes[a].center,cb=out.volumes[b].center;
            out.faces.push_back({a,b,axis==0?Vec3{cut,(lo+hi)/2,0}:Vec3{(lo+hi)/2,cut,0},
                axis==0?Vec3{1,0,0}:Vec3{0,1,0},(hi-lo)*thickness,
                cut-(axis==0?ca.x:ca.y),(axis==0?cb.x:cb.y)-cut,axis,"",{}});
        }
    }
    out.validate_and_index();return out;
}
}
