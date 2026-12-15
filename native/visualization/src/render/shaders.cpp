// Layer 5 (Visualization): OpenGL 3.3 / WebGL2 ES 3.00 shader compilation
// and main lit surface/field shader program.

#include "render_internal.hpp"

#include <cstdio>
#include <string>

namespace battery::render_detail {

GLuint compile_shader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
#ifdef __EMSCRIPTEN__
    std::string src(source);
    const auto first_non_ws = src.find_first_not_of(" \t\r\n");
    if (first_non_ws != std::string::npos)
        src.erase(0, first_non_ws);
    auto replace_all = [&](const std::string& from, const std::string& to) {
        std::size_t pos = 0;
        while ((pos = src.find(from, pos)) != std::string::npos) {
            src.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all("#version 330 core",
                "#version 300 es\nprecision highp float;\nprecision highp int;\n"
                "precision highp sampler2D;\nprecision highp sampler3D;\n"
                "vec4 tungarFetch2D(sampler2D s, int idx) { return texelFetch(s, ivec2(idx & 1023, idx >> 10), 0); }\n");
    replace_all("uniform samplerBuffer ", "uniform sampler2D ");
    replace_all("texelFetch(uSamples,", "tungarFetch2D(uSamples,");
    replace_all("texelFetch(uSurfaceSamples,", "tungarFetch2D(uSurfaceSamples,");
    const char* ptr = src.c_str();
    glShaderSource(shader, 1, &ptr, nullptr);
#else
    glShaderSource(shader, 1, &source, nullptr);
#endif
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048]{};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "battery renderer shader error:\n%s\n", log);
    }
    return shader;
}

GLuint create_program() {
    static constexpr const char* vertex_source = R"glsl(
#version 330 core
layout(location=0) in vec3 aPosition;
layout(location=1) in vec3 aNormal;
layout(location=2) in mat4 aInstanceModel;
layout(location=6) in vec4 aInstanceColor;
layout(location=7) in vec4 aInk;
out vec4 vInk;
uniform bool uInstanced;
uniform mat4 uViewProjection;
uniform mat4 uMVP;
uniform mat4 uModel;
out vec3 vNormal;
out vec3 vWorld;
out vec4 vInstanceColor;
out vec3 vLocal;
void main() {
    vInk=aInk;
    mat4 model = uInstanced ? aInstanceModel : uModel;
    vec4 world = model * vec4(aPosition, 1.0);
    vWorld = world.xyz;
    vNormal = normalize(mat3(transpose(inverse(model))) * aNormal);
    vInstanceColor = aInstanceColor;
    vLocal=aPosition;
    gl_Position = uInstanced ? uViewProjection * world : uMVP * vec4(aPosition, 1.0);
}
)glsl";
    static constexpr const char* fragment_source = R"glsl(
#version 330 core
in vec3 vNormal;
in vec3 vWorld;
in vec4 vInstanceColor;
in vec3 vLocal;
in vec4 vInk;
uniform bool uRuptureInk;
uniform bool uInstanced;
out vec4 fragColor;
uniform vec4 uColor;
uniform vec3 uEye;
uniform vec3 uLight;
uniform float uEmissive;
uniform float uFresnel;
uniform bool uFieldSurface;
uniform samplerBuffer uSurfaceSamples;
uniform sampler2D uSurfacePalette;
uniform ivec3 uSurfaceGrid;
uniform bool uSurfaceCylindricalGrid;
uniform int uSurfaceOffset,uSurfaceLayer;
uniform vec2 uSurfaceRange;
uniform vec3 uSurfaceDestroyed;
uniform vec4 uSurfaceMaterialTint;
uniform float uDamage,uSpent;
vec4 surfaceSample(ivec3 p) {
    if(uSurfaceCylindricalGrid)p.y=(p.y%uSurfaceGrid.y+uSurfaceGrid.y)%uSurfaceGrid.y;
    p=clamp(p,ivec3(0),uSurfaceGrid-1);
    return texelFetch(uSurfaceSamples,uSurfaceOffset+p.x+uSurfaceGrid.x*(p.y+uSurfaceGrid.y*p.z));
}
vec3 fieldColor() {
    vec3 q=clamp((vLocal+.5)*vec3(uSurfaceGrid)-.5,vec3(0),vec3(uSurfaceGrid-1));
    if(uSurfaceCylindricalGrid) {
        q=vec3(length(vLocal.xy)*2.0,mod(atan(vLocal.y,vLocal.x)+.7853981634,6.2831853072)/6.2831853072,vLocal.z+.5)*vec3(uSurfaceGrid)-.5;
        q.x=clamp(q.x,0.0,float(uSurfaceGrid.x-1));q.z=clamp(q.z,0.0,float(uSurfaceGrid.z-1));
    }
    ivec3 p=ivec3(floor(q));vec3 f=fract(q);
    vec4 a=mix(mix(surfaceSample(p),surfaceSample(p+ivec3(1,0,0)),f.x),
        mix(surfaceSample(p+ivec3(0,1,0)),surfaceSample(p+ivec3(1,1,0)),f.x),f.y);
    vec4 b=mix(mix(surfaceSample(p+ivec3(0,0,1)),surfaceSample(p+ivec3(1,0,1)),f.x),
        mix(surfaceSample(p+ivec3(0,1,1)),surfaceSample(p+ivec3(1,1,1)),f.x),f.y);
    vec4 s=mix(a,b,f.z);
    if(uSurfaceLayer!=0 && surfaceSample(ivec3(floor(q+.5))).z>.5)return uSurfaceDestroyed;
    float value=uSurfaceLayer==0?(s.x-uSurfaceRange.x)/max(1.,uSurfaceRange.y-uSurfaceRange.x):s.y;
    vec3 rgb=texture(uSurfacePalette,vec2((clamp(value,0.,1.)*255.+.5)/256.,0.5)).rgb;
    if(uSurfaceMaterialTint.a>.5) {
        float mask=uSurfaceLayer==0?smoothstep(0.,.25,max(value,0.)):clamp(s.y,0.,1.);
        rgb=mix(uSurfaceMaterialTint.rgb,rgb,mask);
    }
    return rgb;
}
void main() {
    if(uRuptureInk) { if(vInk.a<.001)discard; fragColor=vInk; return; }
    vec3 N = normalize(vNormal);
    vec3 V = normalize(uEye - vWorld);
    float diffuse = max(dot(N, normalize(uLight)), 0.0);
    float fill = 0.30 + 0.70 * diffuse;
    float rim = pow(1.0 - abs(dot(N, V)), 2.2);
    float lighting = mix(fill, 1.0, clamp(uEmissive, 0.0, 1.0));
    vec4 color = uInstanced ? vInstanceColor : uColor;
    if(uFieldSurface)color.rgb=fieldColor();
    if(uFieldSurface && (uDamage>0.01 || uSpent>0.5)) {
        float phase=(vLocal.x+vLocal.y+vLocal.z)*5.;
        float aa=max(fwidth(phase),.015);
        float stripes=1.-smoothstep(.14-aa,.14+aa,abs(fract(phase)-.5));
        float strength=max(uSpent*.85,clamp(uDamage,0.,1.)*.75);
        color.rgb=mix(color.rgb,uSurfaceDestroyed,stripes*strength);
    }
    vec3 rgb = color.rgb * min(lighting + rim * uFresnel, 1.0);
    float alpha = color.a * (1.0 + rim * uFresnel * 0.55);
    fragColor = vec4(rgb, clamp(alpha, 0.0, 1.0));
}
)glsl";
    const GLuint vertex = compile_shader(GL_VERTEX_SHADER, vertex_source);
    const GLuint fragment = compile_shader(GL_FRAGMENT_SHADER, fragment_source);
    const GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048]{};
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        std::fprintf(stderr, "battery renderer program error:\n%s\n", log);
        glDeleteProgram(program);
        return 0;
    }
    return program;
}

} // namespace battery::render_detail
