#pragma once
namespace battery {
// Bounded spatial interpolation of recorded/live gas values. The optical
// texture is advected by the accepted graph transfer, never by wall time.
inline constexpr const char* gas_fragment_shader = R"glsl(
#version 330 core
in vec3 vLocal;
out vec4 fragColor;
uniform vec3 uLocalEye,uCenter,uSize,uExcludeCenter,uExcludeSize;
uniform vec3 uClipLow,uClipHigh; // normalized to the original compartment
uniform int uPolygonCount;
uniform int uCylinderCount;
uniform vec4 uCylinders[64]; // world centre.xyz, radius
uniform float uCylinderHeights[64];
uniform vec2 uPolygon[12];
uniform vec3 uGradient,uDisplacement;
uniform vec2 uBounds,uRange,uViewport;
uniform float uTemperature,uDensity,uThreshold;
uniform float uBurnIntensity,uFlameOpacity,uFlameTime;
uniform float uFlameCorners[8];
uniform int uFlameOpenFaces;
uniform int uRaySteps;
uniform int uFastNoise;
uniform bool uHotOnly;
uniform sampler2D uPalette;
uniform sampler2D uSceneDepth;
uniform mat4 uInverseVP;
bool occupied(vec3 p) {
    for(int k=0;k<uCylinderCount;++k) {
        vec3 d=p-uCylinders[k].xyz;
        if(dot(d.xy,d.xy)<uCylinders[k].w*uCylinders[k].w && abs(d.z)<uCylinderHeights[k]*.5)return false;
    }
    if(uExcludeSize.x>0.0 && all(lessThan(abs(p-uExcludeCenter),uExcludeSize*0.5)))return false;
    if(uPolygonCount>0) {
        bool positive=false,negative=false;
        for(int k=0;k<uPolygonCount;++k) {
            vec2 a=uPolygon[k],b=uPolygon[(k+1)%uPolygonCount];
            float d=(b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);
            positive=positive||d>1e-8;negative=negative||d< -1e-8;
        }
        if(positive&&negative)return false;
    }
    return true;
}
float hash(vec3 p) {p=fract(p*.1031);p+=dot(p,p.yzx+33.33);return fract((p.x+p.y)*p.z);}
float noise(vec3 p) {
    vec3 a=floor(p),f=fract(p);f=f*f*(3.-2.*f);
    return mix(mix(mix(hash(a),hash(a+vec3(1,0,0)),f.x),mix(hash(a+vec3(0,1,0)),hash(a+vec3(1,1,0)),f.x),f.y),
               mix(mix(hash(a+vec3(0,0,1)),hash(a+vec3(1,0,1)),f.x),mix(hash(a+vec3(0,1,1)),hash(a+vec3(1,1,1)),f.x),f.y),f.z);
}
float flameField(vec3 p) {
    vec3 q=clamp((p-uCenter)/uSize+.5,0.,1.);
    float z0=mix(mix(uFlameCorners[0],uFlameCorners[1],q.x),
                 mix(uFlameCorners[2],uFlameCorners[3],q.x),q.y);
    float z1=mix(mix(uFlameCorners[4],uFlameCorners[5],q.x),
                 mix(uFlameCorners[6],uFlameCorners[7],q.x),q.y);
    float average=0.;for(int c=0;c<8;++c)average+=uFlameCorners[c]*.125;
    vec3 bubble=4.*q*(1.-q);
    float value=clamp(mix(z0,z1,q.z)+(uBurnIntensity-average)*bubble.x*bubble.y*bubble.z,0.,1.);
    // No cut-off cube at the edge of a plume. Connected faces share values;
    // outer/blocked faces fade INSIDE their own fluid support, never through a wall.
    float envelope=1.;
    for(int axis=0;axis<3;++axis) {
        if((uFlameOpenFaces & (1<<(2*axis)))==0) envelope*=smoothstep(0.,.16,q[axis]);
        if((uFlameOpenFaces & (1<<(2*axis+1)))==0) envelope*=smoothstep(0.,.16,1.-q[axis]);
    }
    return value*envelope;
}
void main() {
    vec3 d=normalize(vLocal-uLocalEye);
    vec3 safeD=mix(vec3(1e-8),d,greaterThan(abs(d),vec3(1e-8)));
    vec3 a=(uClipLow-uLocalEye)/safeD,b=(uClipHigh-uLocalEye)/safeD;
    vec3 lo=min(a,b),hi=max(a,b);
    float start=max(0.,max(lo.x,max(lo.y,lo.z))),end=min(hi.x,min(hi.y,hi.z));
    vec2 uv=gl_FragCoord.xy/uViewport;
    float depth=texture(uSceneDepth,uv).r;
    if(depth<.999999) {
        vec4 world=uInverseVP*vec4(uv*2.-1.,depth*2.-1.,1.);
        vec3 local=(world.xyz/world.w-uCenter)/uSize;
        end=min(end,dot(local-uLocalEye,d));
    }
    if(end<=start)discard;
    int steps=clamp(uRaySteps>0?uRaySteps:24,4,24);
    float ds=(end-start)/float(steps),worldDs=ds*length(d*uSize);
    vec4 sum=vec4(0);
    for(int k=0;k<steps;++k) {
        vec3 p=uCenter+(uLocalEye+d*(start+(float(k)+.5)*ds))*uSize;
        if(!occupied(p))continue;
        float t=clamp(uTemperature+dot(uGradient,p-uCenter),uBounds.x,uBounds.y);
        float hot=smoothstep(uThreshold,uThreshold+100.,t);
        // The volume contains a gas mixture, including the initial air. Cold
        // gas remains visible; temperature is colour, not existence of matter.
        if(!uHotOnly) hot=.18+.82*hot;
        float alpha=0.;
        vec3 rgb=vec3(0.);
        if(uDensity*hot>1e-5) {
            vec3 q=(p-uDisplacement)/.007;
            // A mottled optical density, not a simulated turbulent velocity field.
            // Low-density gaps keep the batteries readable through the plume.
            float nVal=uFastNoise!=0 ? noise(q) : (.72*noise(q)+.28*noise(q*2.1+7.));
            float cloud=.04+2.8*smoothstep(.30,.78,nVal);
            alpha=1.-exp(-uDensity*worldDs*hot*cloud);
            rgb=texture(uPalette,vec2((clamp((t-uRange.x)/(uRange.y-uRange.x),0.,1.)*255.+.5)/256.,0.5)).rgb;
        } else if(uFlameOpacity<=0.) {
            continue;
        }
        // Sparse luminous folds inside the SAME fluid mask/depth bounds.
        // They indicate measured local R3 activity, not a CFD flame front.
        // No additional ray march, particles, or opaque screen over batteries.
        if(uFlameOpacity>0.) {
            // World-space phase shared by neighbouring control volumes.
            vec3 flameQ=p/vec3(.007,.007,.018);
            flameQ.z-=uFlameTime*2.4;
            float shape=noise(flameQ+vec3(.4*sin(uFlameTime*2.),0,0));
            float tongues=smoothstep(.45,.75,shape);
            float flicker=.75+.25*sin(uFlameTime*7.+dot(p,vec3(123,319,211)));
            float fire=1.-exp(-uFlameOpacity*flameField(p)*tongues*flicker*worldDs/.025*8.);
            vec3 flameColor=mix(vec3(1.,.38,.045),vec3(1.,.94,.64),smoothstep(.6,.9,shape));
            float combined=alpha+(1.-alpha)*fire;
            rgb=(rgb*alpha+flameColor*(1.-alpha)*fire)/max(combined,1e-8);
            alpha=combined;
        }
        sum.rgb+=(1.-sum.a)*alpha*rgb;
        sum.a+=(1.-sum.a)*alpha;
        if(sum.a>.94)break;
    }
    if(sum.a<.002)discard;
    fragColor=vec4(sum.rgb/max(sum.a,1e-6),sum.a);
}
)glsl";
inline constexpr const char* gas_puff_vertex_shader = R"glsl(
#version 330 core
layout(location=0) in vec4 aPositionRadius;
layout(location=1) in vec4 aColor;
layout(location=2) in vec3 aDirection;
uniform mat4 uVP;
uniform float uPixelScale;
uniform vec2 uViewport;
out vec4 vColor;
out vec2 vHeading;
void main() {
    gl_Position=uVP*vec4(aPositionRadius.xyz,1);
    gl_PointSize=clamp(aPositionRadius.w*uPixelScale/max(gl_Position.w,.001),1.,64.);
    vColor=aColor;
    vec4 ahead=uVP*vec4(aPositionRadius.xyz+aDirection*aPositionRadius.w,1);
    vec2 heading=(ahead.xy/max(ahead.w,.001)-gl_Position.xy/max(gl_Position.w,.001))*uViewport;
    heading.y=-heading.y; // point coordinates have a top-left origin
    vHeading=length(heading)>1e-8 ? normalize(heading) : vec2(1,0);
}
)glsl";
inline constexpr const char* gas_puff_fragment_shader = R"glsl(
#version 330 core
in vec4 vColor;
in vec2 vHeading;
out vec4 fragColor;
void main() {
    vec2 q=gl_PointCoord*2.-1.;
    float along=dot(q,vHeading),across=dot(q,vec2(-vHeading.y,vHeading.x));
    // A soft tail makes the sign of accepted transfer readable in a still.
    vec2 ellipse=vec2((along-.25)/.75,across/.5);
    float r=dot(ellipse,ellipse);
    float head=exp(-3.5*r)*(1.-smoothstep(.5,1.,r));
    float tail=(1.-smoothstep(.05,.2,abs(across)))*smoothstep(-1.,-.1,along)*(1.-smoothstep(-.1,.4,along))*.4;
    float soft=max(head,tail); if(soft<.005)discard;
    fragColor=vec4(vColor.rgb,vColor.a*soft);
}
)glsl";
} // namespace battery
