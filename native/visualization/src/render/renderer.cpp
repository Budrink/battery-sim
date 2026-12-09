#include "battery_native/render/renderer.hpp"
#ifndef __EMSCRIPTEN__
#include "battery_native/render/cuda_gl_field.hpp"
#include <GLFW/glfw3.h>
#else
#include <GLES3/gl3.h>
namespace battery {
class CudaGlField {
  public:
    void attach(unsigned int, const std::vector<int>&, const std::vector<float>&) {}
    void update_samples(const ThermalState*) {}
    void detach() {}
};
} // namespace battery
#endif
#include "battery_native/render/shaders/volume_shader.hpp"
#include "battery_native/render/shaders/gas_visual_shader.hpp"
#include "battery_native/fields/gas_display.hpp"
#include "rupture_ink.hpp"
#include "battery_native/geometry/control_volume_geometry.hpp"
#include "curved_rupture.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace battery {
namespace {

constexpr float pi = 3.14159265358979323846f;

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec4 ink{};
};

struct Mesh {
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLsizei index_count = 0;
    GLenum mode = GL_TRIANGLES;

    void upload(const std::vector<Vertex>& vertices, const std::vector<unsigned int>& indices,
                GLenum draw_mode = GL_TRIANGLES) {
        mode = draw_mode;
        index_count = static_cast<GLsizei>(indices.size());
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glGenBuffers(1, &ebo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)),
                     vertices.data(), GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indices.size() * sizeof(unsigned int)),
                     indices.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(offsetof(Vertex, position)));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(offsetof(Vertex, normal)));
        glEnableVertexAttribArray(7);
        glVertexAttribPointer(7, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(offsetof(Vertex, ink)));
        glBindVertexArray(0);
    }

    void destroy() {
        if (ebo)
            glDeleteBuffers(1, &ebo);
        if (vbo)
            glDeleteBuffers(1, &vbo);
        if (vao)
            glDeleteVertexArrays(1, &vao);
        vao = vbo = ebo = 0;
        index_count = 0;
    }
};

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
    // Lighting may dim the scalar color, but must not clip its channels and
    // turn orange/yellow into white before the top of the temperature scale.
    float lighting = mix(fill, 1.0, clamp(uEmissive, 0.0, 1.0));
    vec4 color = uInstanced ? vInstanceColor : uColor;
    if(uFieldSurface)color.rgb=fieldColor();
    // Hatching is a damage indicator, NOT a claim of resolved crack geometry.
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

Mesh make_cube() {
    const std::array<glm::vec3, 8> corners = {
        glm::vec3{-0.5f, -0.5f, -0.5f}, glm::vec3{0.5f, -0.5f, -0.5f}, glm::vec3{0.5f, 0.5f, -0.5f},
        glm::vec3{-0.5f, 0.5f, -0.5f},  glm::vec3{-0.5f, -0.5f, 0.5f}, glm::vec3{0.5f, -0.5f, 0.5f},
        glm::vec3{0.5f, 0.5f, 0.5f},    glm::vec3{-0.5f, 0.5f, 0.5f},
    };
    struct Face {
        int a, b, c, d;
        glm::vec3 normal;
    };
    const std::array<Face, 6> faces = {{
        {0, 3, 2, 1, {0, 0, -1}},
        {4, 5, 6, 7, {0, 0, 1}},
        {0, 1, 5, 4, {0, -1, 0}},
        {3, 7, 6, 2, {0, 1, 0}},
        {0, 4, 7, 3, {-1, 0, 0}},
        {1, 2, 6, 5, {1, 0, 0}},
    }};
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (const auto& face : faces) {
        const unsigned int base = static_cast<unsigned int>(vertices.size());
        vertices.push_back({corners[face.a], face.normal});
        vertices.push_back({corners[face.b], face.normal});
        vertices.push_back({corners[face.c], face.normal});
        vertices.push_back({corners[face.d], face.normal});
        indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh make_box_outline() {
    std::vector<Vertex> vertices;
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x)
                vertices.push_back({{x - .5f, y - .5f, z - .5f}, {0, 0, 1}});
    std::vector<unsigned int> indices;
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned bit : {1u, 2u, 4u})
            if (!(i & bit)) {
                indices.push_back(i);
                indices.push_back(i | bit);
            }
    Mesh mesh;
    mesh.upload(vertices, indices, GL_LINES);
    return mesh;
}

Mesh make_cylinder(int segments = 48, bool caps = true) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int index = 0; index <= segments; ++index) {
        const float angle = 2.0f * pi * static_cast<float>(index) / static_cast<float>(segments);
        const float x = 0.5f * std::cos(angle);
        const float y = 0.5f * std::sin(angle);
        const glm::vec3 normal = glm::normalize(glm::vec3{x, y, 0.0f});
        vertices.push_back({{x, y, -0.5f}, normal});
        vertices.push_back({{x, y, 0.5f}, normal});
    }
    for (int index = 0; index < segments; ++index) {
        const unsigned int base = static_cast<unsigned int>(index * 2);
        indices.insert(indices.end(), {base, base + 3, base + 1, base, base + 2, base + 3});
    }
    for (int cap = 0; caps && cap < 2; ++cap) {
        const float z = cap == 0 ? -0.5f : 0.5f;
        const glm::vec3 normal{0.0f, 0.0f, cap == 0 ? -1.0f : 1.0f};
        const unsigned int center = static_cast<unsigned int>(vertices.size());
        vertices.push_back({{0, 0, z}, normal});
        for (int index = 0; index <= segments; ++index) {
            const float angle = 2.0f * pi * static_cast<float>(index) / static_cast<float>(segments);
            vertices.push_back({{0.5f * std::cos(angle), 0.5f * std::sin(angle), z}, normal});
        }
        for (int index = 0; index < segments; ++index) {
            const unsigned int a = center + 1 + static_cast<unsigned int>(index);
            const unsigned int b = a + 1;
            if (cap == 0)
                indices.insert(indices.end(), {center, b, a});
            else
                indices.insert(indices.end(), {center, a, b});
        }
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh make_cylinder_outline(int segments = 64) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int cap = 0; cap < 2; ++cap)
        for (int i = 0; i < segments; ++i) {
            const float a = 2 * pi * i / segments;
            vertices.push_back(
                {{.5f * std::cos(a), .5f * std::sin(a), cap ? .5f : -.5f}, {0, 0, cap ? 1.f : -1.f}});
            indices.insert(indices.end(),
                           {unsigned(cap * segments + i), unsigned(cap * segments + (i + 1) % segments)});
        }
    // Rings, not the triangulated surface rendered as a wire cage.
    Mesh mesh;
    mesh.upload(vertices, indices, GL_LINES);
    return mesh;
}

Mesh make_cone(int segments = 36) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int index = 0; index <= segments; ++index) {
        const float angle = 2.0f * pi * static_cast<float>(index) / static_cast<float>(segments);
        const float x = 0.5f * std::cos(angle);
        const float y = 0.5f * std::sin(angle);
        const glm::vec3 side_normal = glm::normalize(glm::vec3{x, y, 0.25f});
        vertices.push_back({{x, y, -0.5f}, side_normal});
        vertices.push_back({{0.0f, 0.0f, 0.5f}, side_normal});
    }
    for (int index = 0; index < segments; ++index) {
        const unsigned int base = static_cast<unsigned int>(index * 2);
        indices.insert(indices.end(), {base, base + 2, base + 1});
    }
    const unsigned int center = static_cast<unsigned int>(vertices.size());
    vertices.push_back({{0, 0, -0.5f}, {0, 0, -1}});
    for (int index = 0; index <= segments; ++index) {
        const float angle = 2.0f * pi * static_cast<float>(index) / static_cast<float>(segments);
        vertices.push_back({{0.5f * std::cos(angle), 0.5f * std::sin(angle), -0.5f}, {0, 0, -1}});
    }
    for (int index = 0; index < segments; ++index) {
        const unsigned int a = center + 1 + static_cast<unsigned int>(index);
        indices.insert(indices.end(), {center, a + 1, a});
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh make_sphere(int slices = 32, int stacks = 20) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int stack = 0; stack <= stacks; ++stack) {
        const float v = static_cast<float>(stack) / static_cast<float>(stacks);
        const float phi = pi * (v - 0.5f);
        const float z = 0.5f * std::sin(phi);
        const float radius = 0.5f * std::cos(phi);
        for (int slice = 0; slice <= slices; ++slice) {
            const float theta = 2.0f * pi * static_cast<float>(slice) / static_cast<float>(slices);
            const glm::vec3 position{radius * std::cos(theta), radius * std::sin(theta), z};
            vertices.push_back({position, glm::normalize(position)});
        }
    }
    for (int stack = 0; stack < stacks; ++stack) {
        for (int slice = 0; slice < slices; ++slice) {
            const unsigned int a = static_cast<unsigned int>(stack * (slices + 1) + slice);
            const unsigned int b = a + static_cast<unsigned int>(slices + 1);
            indices.insert(indices.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

glm::vec3 to_glm(const Vec3& value) {
    return {static_cast<float>(value.x), static_cast<float>(value.y), static_cast<float>(value.z)};
}

glm::vec3 to_glm_rgb(const Rgb& color) {
    return {color[0], color[1], color[2]};
}

glm::vec3 degradation_color(float normalized) {
    return to_glm_rgb(degradation_rgb(normalized));
}

// Deliberately outside both scalar palettes: unmistakable burnt/destroyed state.
constexpr glm::vec3 destroyed_color{destroyed_rgb[0], destroyed_rgb[1], destroyed_rgb[2]};

glm::mat4 cell_transform(const CellConfig& cell, float inset = 1.0f) {
    const auto& q = cell.orientation_xyzw;
    glm::mat4 model = glm::translate(glm::mat4(1.0f), to_glm(cell.position_m));
    model *= glm::toMat4(glm::normalize(glm::quat(static_cast<float>(q[3]), static_cast<float>(q[0]),
                                                  static_cast<float>(q[1]), static_cast<float>(q[2]))));
    if (cell.shape == ShapeKind::Cylinder) {
        const float diameter = static_cast<float>(cell.dimensions_m[0] * 2.0) * inset;
        model = glm::scale(model, {diameter, diameter, static_cast<float>(cell.dimensions_m[1]) * inset});
    } else {
        model = glm::scale(model, {
                                      static_cast<float>(cell.dimensions_m[0]) * inset,
                                      static_cast<float>(cell.dimensions_m[1]) * inset,
                                      static_cast<float>(cell.dimensions_m[2]) * inset,
                                  });
    }
    return model;
}

glm::vec3 probe_color(std::size_t index) {
    static constexpr std::array<glm::vec3, 8> colors = {{
        {1.00f, 0.38f, 0.36f},
        {0.38f, 1.00f, 0.48f},
        {0.30f, 0.66f, 1.00f},
        {1.00f, 0.86f, 0.30f},
        {0.86f, 0.38f, 1.00f},
        {0.30f, 1.00f, 0.94f},
        {1.00f, 0.58f, 0.18f},
        {0.80f, 0.80f, 0.80f},
    }};
    return colors[index % colors.size()];
}

struct SceneFrame {
    glm::vec3 minimum{0};
    glm::vec3 maximum{0};
    glm::vec3 center{0};
    glm::vec3 eye{0};
    float extent = 1.0f;
    glm::mat4 view_projection{1.0f};
};

SceneFrame make_scene_frame(const Scenario& scenario, const OrbitCamera& camera, int width, int height) {
    SceneFrame frame;
    frame.minimum = glm::vec3(std::numeric_limits<float>::max());
    frame.maximum = glm::vec3(-std::numeric_limits<float>::max());
    for (const auto& cell : scenario.cells) {
        const glm::vec3 position = to_glm(cell.position_m);
        glm::vec3 half;
        if (cell.shape == ShapeKind::Cylinder) {
            half = {static_cast<float>(cell.dimensions_m[0]), static_cast<float>(cell.dimensions_m[0]),
                    static_cast<float>(cell.dimensions_m[1] * 0.5)};
        } else {
            half = {static_cast<float>(cell.dimensions_m[0] * 0.5),
                    static_cast<float>(cell.dimensions_m[1] * 0.5),
                    static_cast<float>(cell.dimensions_m[2] * 0.5)};
        }
        frame.minimum = glm::min(frame.minimum, position - half);
        frame.maximum = glm::max(frame.maximum, position + half);
    }
    if (scenario.cells.empty()) {
        frame.minimum = {-0.5f, -0.5f, -0.5f};
        frame.maximum = {0.5f, 0.5f, 0.5f};
    }
    frame.center = 0.5f * (frame.minimum + frame.maximum);
    frame.extent = std::max(glm::length(frame.maximum - frame.minimum), 0.05f);
    const float cp = std::cos(camera.pitch);
    const glm::vec3 direction{cp * std::cos(camera.yaw), cp * std::sin(camera.yaw), std::sin(camera.pitch)};
    frame.eye = frame.center + direction * frame.extent * camera.distance;
    const glm::mat4 view = glm::lookAt(frame.eye, frame.center, glm::vec3{0, 0, 1});
    const glm::mat4 projection = glm::perspective(
        glm::radians(42.0f), static_cast<float>(std::max(width, 1)) / static_cast<float>(std::max(height, 1)),
        frame.extent * 0.002f, frame.extent * 30.0f);
    frame.view_projection = projection * view;
    return frame;
}

bool ray_unit_box(const glm::vec3& origin, const glm::vec3& direction, float& hit_t) {
    float near_t = 0.0f;
    float far_t = std::numeric_limits<float>::max();
    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(direction[axis]) < 1.0e-8f) {
            if (origin[axis] < -0.5f || origin[axis] > 0.5f)
                return false;
            continue;
        }
        float a = (-0.5f - origin[axis]) / direction[axis];
        float b = (0.5f - origin[axis]) / direction[axis];
        if (a > b)
            std::swap(a, b);
        near_t = std::max(near_t, a);
        far_t = std::min(far_t, b);
        if (near_t > far_t)
            return false;
    }
    hit_t = near_t;
    return far_t >= 0.0f;
}

bool ray_unit_cylinder(glm::vec3 o, glm::vec3 d, float& hit, bool sides_only = false) {
    if (sides_only) {
        const float a=d.x*d.x+d.y*d.y, b=o.x*d.x+o.y*d.y, c=o.x*o.x+o.y*o.y-.25f;
        if (a<1e-12f || b*b-a*c<0) return false;
        const float root=std::sqrt(b*b-a*c);
        for (float t : {(-b-root)/a,(-b+root)/a})
            if (t>=0 && std::abs(o.z+t*d.z)<=.5f) { hit=t; return true; }
        return false;
    }
    float lo = 0, hi = std::numeric_limits<float>::max();
    if (std::abs(d.z) < 1e-12f) {
        if (std::abs(o.z) > .5f)
            return false;
    } else {
        float a = (-.5f - o.z) / d.z, b = (.5f - o.z) / d.z;
        lo = std::max(lo, std::min(a, b));
        hi = std::min(hi, std::max(a, b));
    }
    const float a = d.x * d.x + d.y * d.y, b = o.x * d.x + o.y * d.y, c = o.x * o.x + o.y * o.y - .25f;
    if (a < 1e-12f) {
        if (c > 0)
            return false;
    } else {
        const float disc = b * b - a * c;
        if (disc < 0)
            return false;
        const float r = std::sqrt(disc);
        lo = std::max(lo, (-b - r) / a);
        hi = std::min(hi, (-b + r) / a);
    }
    hit = lo;
    return hi >= lo;
}

} // namespace

struct SceneRenderer::Impl {
    std::unique_ptr<CudaGlField> gpu_colors;
    const ThermalMesh* cached_mesh = nullptr;
    std::size_t cached_volume_count = 0;
    float cached_cutaway = -1;
    GLsizei instance_count = 0;
    GLuint instance_buffer = 0;
    GLuint color_buffer = 0;
    GLuint volume_program = 0, sample_texture = 0;
    GLuint gas_program = 0;
    std::unordered_map<std::string, GLint> gas_uniforms;
    std::unordered_map<std::string, GLint> volume_uniforms;
    std::unordered_map<std::string, GLint> surface_uniforms;
    const VisualGeometry* cached_gas_geometry = nullptr;
    std::unique_ptr<GasDisplayModel> gas_display;
    GasDisplaySmoother gas_smoother;
    bool cached_device = false;
    const VisualFrame* cached_sample_frame = nullptr;
    double cached_sample_time = -1;
    GLuint palettes[2]{};
    GLint u_instanced = -1;
    GLint u_view_projection = -1;
    GLuint program = 0;
    GLuint fbo = 0;
    GLuint color_texture = 0;
    GLuint depth_buffer = 0;
    int fbo_width = 0;
    int fbo_height = 0;
    Mesh cube;
    Mesh box_outline;
    Mesh cylinder;
    Mesh heater_sleeve;
    Mesh cylinder_outline;
    Mesh cone;
    Mesh sphere;
    GLint u_mvp = -1;
    GLint u_model = -1;
    GLint u_color = -1;
    GLint u_eye = -1;
    GLint u_light = -1;
    GLint u_emissive = -1;
    GLint u_fresnel = -1;

    void ensure_fbo(int width, int height) {
        if (fbo && width == fbo_width && height == fbo_height)
            return;
        if (fbo) {
            glDeleteFramebuffers(1, &fbo);
            glDeleteTextures(1, &color_texture);
            glDeleteTextures(1, &depth_buffer);
        }
        fbo_width = width;
        fbo_height = height;
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glGenTextures(1, &color_texture);
        glBindTexture(GL_TEXTURE_2D, color_texture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_texture, 0);
        glGenTextures(1, &depth_buffer);
        glBindTexture(GL_TEXTURE_2D, depth_buffer);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, width, height, 0, GL_DEPTH_COMPONENT,
                     GL_UNSIGNED_INT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth_buffer, 0);
        glBindTexture(GL_TEXTURE_2D, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    void draw(const Mesh& mesh, const glm::mat4& model, const glm::mat4& view_projection,
              const glm::vec4& color, const glm::vec3& eye, float emissive, float fresnel) const {
        glUniform1i(u_instanced, GL_FALSE);
        const glm::mat4 mvp = view_projection * model;
        glUniformMatrix4fv(u_mvp, 1, GL_FALSE, glm::value_ptr(mvp));
        glUniformMatrix4fv(u_model, 1, GL_FALSE, glm::value_ptr(model));
        glUniform4fv(u_color, 1, glm::value_ptr(color));
        glUniform3fv(u_eye, 1, glm::value_ptr(eye));
        glUniform1f(u_emissive, emissive);
        glUniform1f(u_fresnel, fresnel);
        glBindVertexArray(mesh.vao);
        glDrawElements(mesh.mode, mesh.index_count, GL_UNSIGNED_INT, nullptr);
    }
};

SceneRenderer::SceneRenderer() : impl_(std::make_unique<Impl>()) {}
SceneRenderer::~SceneRenderer() {
    destroy();
}

bool SceneRenderer::init() {
    impl_->program = create_program();
    if (!impl_->program)
        return false;
    glUseProgram(impl_->program);
    glUniform1i(glGetUniformLocation(impl_->program, "uSurfaceSamples"), 0);
    glUniform1i(glGetUniformLocation(impl_->program, "uSurfacePalette"), 1);
    glUseProgram(0);
    impl_->u_instanced = glGetUniformLocation(impl_->program, "uInstanced");
    impl_->u_view_projection = glGetUniformLocation(impl_->program, "uViewProjection");
    glGenBuffers(1, &impl_->instance_buffer);
    glGenBuffers(1, &impl_->color_buffer);
    impl_->gpu_colors = std::make_unique<CudaGlField>();
    const GLuint vs = compile_shader(GL_VERTEX_SHADER, volume_vertex_shader);
    const GLuint fs = compile_shader(GL_FRAGMENT_SHADER, volume_fragment_shader);
    impl_->volume_program = glCreateProgram();
    glAttachShader(impl_->volume_program, vs);
    glAttachShader(impl_->volume_program, fs);
    glLinkProgram(impl_->volume_program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint linked = 0;
    glGetProgramiv(impl_->volume_program, GL_LINK_STATUS, &linked);
    if (!linked)
        return false;
    const GLuint gas_vs = compile_shader(GL_VERTEX_SHADER, volume_vertex_shader);
    const GLuint gas_fs = compile_shader(GL_FRAGMENT_SHADER, gas_fragment_shader);
    impl_->gas_program = glCreateProgram();
    glAttachShader(impl_->gas_program, gas_vs);
    glAttachShader(impl_->gas_program, gas_fs);
    glLinkProgram(impl_->gas_program);
    glDeleteShader(gas_vs);
    glDeleteShader(gas_fs);
    glGetProgramiv(impl_->gas_program, GL_LINK_STATUS, &linked);
    if (!linked)
        return false;
    glGenTextures(1, &impl_->sample_texture);
    glGenTextures(2, impl_->palettes);
    for (int layer = 0; layer < 2; ++layer) {
        std::vector<unsigned char> colors;
        colors.reserve(256 * 4);
        for (int i = 0; i < 256; ++i) {
            auto c = field_rgb(static_cast<FieldLayer>(layer), i / 255.f, false);
            colors.push_back(static_cast<unsigned char>(std::clamp(c[0] * 255.f, 0.f, 255.f)));
            colors.push_back(static_cast<unsigned char>(std::clamp(c[1] * 255.f, 0.f, 255.f)));
            colors.push_back(static_cast<unsigned char>(std::clamp(c[2] * 255.f, 0.f, 255.f)));
            colors.push_back(255);
        }
        glBindTexture(GL_TEXTURE_2D, impl_->palettes[layer]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, colors.data());
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    impl_->u_mvp = glGetUniformLocation(impl_->program, "uMVP");
    impl_->u_model = glGetUniformLocation(impl_->program, "uModel");
    impl_->u_color = glGetUniformLocation(impl_->program, "uColor");
    impl_->u_eye = glGetUniformLocation(impl_->program, "uEye");
    impl_->u_light = glGetUniformLocation(impl_->program, "uLight");
    impl_->u_emissive = glGetUniformLocation(impl_->program, "uEmissive");
    impl_->u_fresnel = glGetUniformLocation(impl_->program, "uFresnel");
    impl_->cube = make_cube();
    impl_->box_outline = make_box_outline();
    impl_->cylinder = make_cylinder();
    impl_->heater_sleeve = make_cylinder(64, false);
    impl_->cylinder_outline = make_cylinder_outline();
    impl_->cone = make_cone();
    impl_->sphere = make_sphere();
    return true;
}

#ifndef __EMSCRIPTEN__
unsigned int SceneRenderer::render(int width, int height, const Scenario& scenario,
                                   const Simulation& simulation, const OrbitCamera& camera,
                                   const VisualSettings& settings, int selected_cell,
                                   const std::vector<int>& probed_cells) {
    return render(width, height, scenario, simulation.thermal_mesh(), capture_visual_frame(simulation), {},
                  camera, settings, selected_cell, probed_cells);
}
#endif

unsigned int SceneRenderer::render(int width, int height, const Scenario& scenario, const ThermalMesh& mesh,
                                   const VisualFrame& state, const VisualGeometry& geometry,
                                   const OrbitCamera& camera, const VisualSettings& settings,
                                   int selected_cell, const std::vector<int>& probed_cells, double animation_time_s) {
    using Clock = std::chrono::steady_clock;
    const bool profile = std::getenv("BATTERY_UI_PROFILE") != nullptr;
    auto mark = Clock::now();
    static std::array<double, 5> timings{};
    static unsigned measured = 0;
    auto stage = [&](int i) { auto now=Clock::now(); timings[i]+=std::chrono::duration<double,std::milli>(now-mark).count(); mark=now; };
    if (!impl_->program || width <= 0 || height <= 0)
        return 0;
    if (state.cells.size() != scenario.cells.size())
        throw std::runtime_error("Visual macro state mismatch");
    impl_->ensure_fbo(width, height);

    const SceneFrame frame = make_scene_frame(scenario, camera, width, height);
    const glm::vec3& eye = frame.eye;
    const float extent = frame.extent;
    const glm::mat4& view_projection = frame.view_projection;

    glBindFramebuffer(GL_FRAMEBUFFER, impl_->fbo);
    glViewport(0, 0, width, height);
    glClearColor(0.012f, 0.012f, 0.016f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(impl_->program);
    const glm::vec3 light = glm::normalize(glm::vec3{-0.35f, -0.55f, 0.78f});
    glUniform3fv(impl_->u_light, 1, glm::value_ptr(light));

    if (settings.show_interfaces) {
        for (std::size_t index = 0; index < scenario.interfaces.size(); ++index) {
            const auto& edge = scenario.interfaces[index];
            const auto& edge_state = state.interfaces[index];
            const glm::vec3 a = to_glm(edge.point_a_m);
            const glm::vec3 b = to_glm(edge.point_b_m);
            const glm::vec3 delta = b - a;
            const float length = glm::length(delta);
            if (length <= 1.0e-8f)
                continue;
            const float ratio = static_cast<float>(edge_state.l_m / std::max(edge_state.l0_m, 1.0e-12));
            const float activation = 1.0f / (1.0f + std::exp(-7.0f * (ratio - 1.0f)));
            const glm::quat rotation = glm::rotation(glm::vec3{0, 0, 1}, glm::normalize(delta));
            float patch_side = extent * 0.10f;
            for (const auto& port : scenario.ports) {
                if (port.id == edge.port_a || port.id == edge.port_b) {
                    patch_side = std::max(static_cast<float>(std::sqrt(port.area_m2)), extent * 0.025f);
                    break;
                }
            }

            // The interface is real material, so it participates in the same
            // temperature field. Slices interpolate only inside that material;
            // no glyph is emitted into empty space.
            glDepthMask(GL_FALSE);
            constexpr int slices = 14;
            const float ta = static_cast<float>(state.cells[edge.cell_a].temperature_k);
            const float tb = static_cast<float>(state.cells[edge.cell_b].temperature_k);
            for (int slice = 0; slice < slices; ++slice) {
                const float u0 = static_cast<float>(slice) / static_cast<float>(slices);
                const float u1 = static_cast<float>(slice + 1) / static_cast<float>(slices);
                const float um = 0.5f * (u0 + u1);
                const float temperature = ta + (tb - ta) * um;
                const float normalized =
                    (temperature - settings.temperature_min_k) /
                    std::max(settings.temperature_max_k - settings.temperature_min_k, 1.0f);
                const glm::vec3 field_color = to_glm_rgb(field_rgb(
                    settings.field_layer,
                    settings.field_layer == FieldLayer::Temperature ? normalized
                                                                    : static_cast<float>(edge_state.damage),
                    edge_state.phase == EdgePhase::Destroyed));
                glm::mat4 model = glm::translate(glm::mat4(1), a + delta * um);
                model *= glm::toMat4(rotation);
                model = glm::scale(model, {patch_side, patch_side, length / static_cast<float>(slices)});
                impl_->draw(impl_->cube, model, view_projection,
                            {field_color, settings.field_opacity * 0.90f}, eye, 0.85f, 0.06f);
            }

            // l/l0 remains a property of the element, shown on its boundary,
            // not as a fictitious object floating beside the contour.
            glm::vec3 edge_color =
                settings.field_layer == FieldLayer::Temperature
                    ? glm::mix(glm::vec3{0.20f, 0.21f, 0.23f}, glm::vec3{0.55f, 0.53f, 0.49f}, activation)
                    : degradation_color(static_cast<float>(edge_state.damage));
            if (edge_state.phase == EdgePhase::Destroyed)
                edge_color = destroyed_color;
            glm::mat4 outline_model = glm::translate(glm::mat4(1), 0.5f * (a + b));
            outline_model *= glm::toMat4(rotation);
            outline_model = glm::scale(outline_model, {patch_side, patch_side, length});
#ifndef __EMSCRIPTEN__
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
#endif
            glLineWidth(edge_state.phase == EdgePhase::Destroyed ? 2.6f : 1.4f);
            impl_->draw(impl_->box_outline, outline_model, view_projection,
                        {edge_color, edge_state.phase == EdgePhase::Destroyed ? 0.96f : 0.50f}, eye, 0.80f,
                        0.12f);
#ifndef __EMSCRIPTEN__
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
#endif
            glDepthMask(GL_TRUE);
        }
    }

    // One continuous optical volume per physical object. The solver's zone
    // boundaries have no optical walls, gaps or per-zone opacity.
    const bool device = state.device_samples != nullptr;
    if (impl_->cached_mesh != &mesh || impl_->cached_volume_count != mesh.volumes.size() ||
        impl_->cached_device != device) {
        impl_->gpu_colors->detach();
        std::vector<int> ids(mesh.volumes.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<float> aging;
        for (const auto& v : mesh.volumes)
            aging.push_back(static_cast<float>(scenario.cells[v.object].aging_fraction));
        glBindBuffer(GL_ARRAY_BUFFER, impl_->color_buffer);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(ids.size() * sizeof(glm::vec4)), nullptr,
                     GL_DYNAMIC_DRAW);
        if (device)
            impl_->gpu_colors->attach(impl_->color_buffer, ids, aging);
#ifndef __EMSCRIPTEN__
        glBindTexture(GL_TEXTURE_BUFFER, impl_->sample_texture);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, impl_->color_buffer);
#else
        const int rows = std::max(1, static_cast<int>((ids.size() + 1023) / 1024));
        glBindTexture(GL_TEXTURE_2D, impl_->sample_texture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 1024, rows, 0, GL_RGBA, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
#endif
        impl_->cached_mesh = &mesh;
        impl_->cached_volume_count = mesh.volumes.size();
        impl_->cached_device = device;
        impl_->cached_sample_frame = nullptr;
    }
    const bool upload_samples = animation_time_s < 0 || impl_->cached_sample_frame != &state ||
                               impl_->cached_sample_time != state.time_s;
    if (upload_samples && device)
        impl_->gpu_colors->update_samples(state.device_samples);
    else if (upload_samples) {
        if (state.samples.size() != mesh.volumes.size())
            throw std::runtime_error("Visual sample count mismatch");
#ifndef __EMSCRIPTEN__
        glBindBuffer(GL_ARRAY_BUFFER, impl_->color_buffer);
        glBufferSubData(GL_ARRAY_BUFFER, 0, state.samples.size() * sizeof(state.samples[0]),
                        state.samples.data());
#else
        const int rows = std::max(1, static_cast<int>((state.samples.size() + 1023) / 1024));
        std::vector<std::array<float, 4>> padded(static_cast<std::size_t>(rows) * 1024, {0.f, 0.f, 0.f, 0.f});
        std::copy(state.samples.begin(), state.samples.end(), padded.begin());
        glBindTexture(GL_TEXTURE_2D, impl_->sample_texture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1024, rows, GL_RGBA, GL_FLOAT, padded.data());
#endif
    }
    impl_->cached_sample_frame=&state;
    impl_->cached_sample_time=state.time_s;
    const GLuint vp = impl_->volume_program;
    glUseProgram(vp);
    auto uniform = [&](const char* name) {
        auto [it, inserted] = impl_->volume_uniforms.try_emplace(name, -1);
        if (inserted)
            it->second = glGetUniformLocation(vp, name);
        return it->second;
    };
    glActiveTexture(GL_TEXTURE0);
#ifndef __EMSCRIPTEN__
    glBindTexture(GL_TEXTURE_BUFFER, impl_->sample_texture);
#else
    glBindTexture(GL_TEXTURE_2D, impl_->sample_texture);
#endif
    glUniform1i(uniform("uSamples"), 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, impl_->palettes[settings.field_layer == FieldLayer::Temperature ? 0 : 1]);
    glUniform1i(uniform("uPalette"), 1);
    glUniform1i(uniform("uLayer"), static_cast<int>(settings.field_layer));
    glUniform2f(uniform("uRange"), settings.temperature_min_k, settings.temperature_max_k);
    glUniform1f(uniform("uOpacity"), std::clamp(settings.field_opacity, 0.f, 1.f));
    glUniform1f(uniform("uCut"), std::clamp(settings.cutaway_fraction, 0.001f, 1.f));
    glUniform3fv(uniform("uDestroyed"), 1, glm::value_ptr(destroyed_color));
    glUniform1i(uniform("uMaterialDamage"), settings.show_damage);
    // Transparent, non-overlapping macro volumes: back-to-front compositing.
    std::vector<std::size_t> order(scenario.cells.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return glm::length(to_glm(scenario.cells[a].position_m) - eye) >
               glm::length(to_glm(scenario.cells[b].position_m) - eye);
    });
    glDepthMask(GL_FALSE);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_FRONT);
    glBindVertexArray(impl_->cube.vao);
    for (auto index : order) {
        if (!geometry.hidden_planar_shells.empty() && geometry.hidden_planar_shells[index])
            continue;
        const auto& cell =
            geometry.solid_proxies.empty() ? scenario.cells[index] : geometry.solid_proxies[index];
        glUniform1i(uniform("uCylinder"), cell.shape == ShapeKind::Cylinder);
        glUniform1i(uniform("uCylindricalGrid"), scenario.cells[index].shape == ShapeKind::Cylinder && bool(scenario.cells[index].control_volumes));
        const auto material = geometry.solid_materials.empty() ? VisualMaterialKind::Unspecified
                                                               : geometry.solid_materials[index];
        if (material == VisualMaterialKind::Heater) continue; // dedicated visible apparatus pass
        const bool pad = material == VisualMaterialKind::Insulation || material == VisualMaterialKind::ThermalConductor;
        const auto tint = material == VisualMaterialKind::Insulation ? glm::vec3{.65f, .32f, .12f}
                                                                     : glm::vec3{.92f, .92f, .89f};
        glUniform4f(uniform("uMaterialTint"), tint.x, tint.y, tint.z, pad ? 1.f : 0.f);
        const bool enclosure = !pad && !cell.is_battery && cell.shell_contents_id.empty();
        const bool shell = !cell.shell_contents_id.empty();
        const auto layer = shell ? settings.field_layer : FieldLayer::Temperature;
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, impl_->palettes[layer == FieldLayer::Temperature ? 0 : 1]);
        glUniform1i(uniform("uLayer"), int(layer));
        glUniform1i(uniform("uMaterialDamage"), settings.show_damage && shell);
        glUniform1i(uniform("uPlateAxis"), cell.shell_contents_id.empty() ? -1 : cell.id.back() - 'x');
        if (pad && !settings.show_pads)
            continue;
        if (enclosure && !settings.show_enclosure)
            continue;
        if (cell.is_battery && settings.battery_surface_opacity >= 0.85f && settings.cutaway_fraction > .999f)
            continue;
        glUniform1f(uniform("uOpacity"), pad         ? settings.pad_opacity
                                         : enclosure ? settings.enclosure_opacity
                                                     : settings.field_opacity);
        if (cell.shape == ShapeKind::Cylinder)
            glUniform3f(uniform("uDimensions"), 2*cell.dimensions_m[0], 2*cell.dimensions_m[0], cell.dimensions_m[1]);
        else
            glUniform3f(uniform("uDimensions"), cell.dimensions_m[0], cell.dimensions_m[1], cell.dimensions_m[2]);
        std::vector<glm::vec4> holes;
        std::vector<glm::vec2> bounds;
        int axis = 2;
        for (const auto& opening : geometry.case_openings)
            if (opening.wall == int(index)) {
                axis = opening.axis;
                const auto local = to_glm(opening.center) - to_glm(cell.position_m);
                holes.emplace_back(local, opening.circle ? float(opening.size[0] / 2) : -1.f);
                bounds.emplace_back(opening.size[0] / 2, opening.size[1] / 2);
            }
        // Shell rupture uses a soft surface overlay below; only manufactured
        // enclosure openings are literal ray-marching cutouts.
        if (holes.size() > 64)
            throw std::runtime_error("Visual shell exceeds 64 local apertures");
        glUniform1i(uniform("uHoleCount"), int(holes.size()));
        glUniform1i(uniform("uHoleAxis"), axis);
        if (!holes.empty()) {
            glUniform4fv(uniform("uHoles"), holes.size(), glm::value_ptr(holes[0]));
            glUniform2fv(uniform("uHoleBounds"), bounds.size(), glm::value_ptr(bounds[0]));
        }
        const auto model = cell_transform(cell);
        const auto mvp = view_projection * model;
        const auto local_eye = glm::vec3(glm::inverse(model) * glm::vec4(eye, 1));
        glUniformMatrix4fv(uniform("uMVP"), 1, GL_FALSE, glm::value_ptr(mvp));
        glUniform3fv(uniform("uLocalEye"), 1, glm::value_ptr(local_eye));
        glUniform3i(uniform("uGrid"), cell.thermal_divisions[0], cell.thermal_divisions[1],
                    cell.thermal_divisions[2]);
        glm::vec3 first{}, second{}, last{}, penultimate{}, cut{}, spacing{};
        const int base = mesh.object_offsets[index];
        int stride = 1;
        for (int d = 0; d < 3; ++d) {
            const int n = cell.thermal_divisions[d];
            const auto& start = mesh.volumes[base];
            const auto& next = mesh.volumes[base + (n > 1 ? stride : 0)];
            first[d] = to_glm(start.local_center_m)[d];
            second[d] = to_glm(next.local_center_m)[d];
            last[d] = to_glm(mesh.volumes[base + (n-1)*stride].local_center_m)[d];
            penultimate[d] = to_glm(mesh.volumes[base + std::max(0,n-2)*stride].local_center_m)[d];
            cut[d] = first[d] + to_glm(start.size_m)[d] / 2;
            spacing[d] = to_glm(next.size_m)[d];
            stride *= n;
        }
        glUniform3fv(uniform("uFirstCenter"), 1, glm::value_ptr(first));
        glUniform3fv(uniform("uSecondCenter"), 1, glm::value_ptr(second));
        glUniform3fv(uniform("uLastCenter"), 1, glm::value_ptr(last));
        glUniform3fv(uniform("uPenultimateCenter"), 1, glm::value_ptr(penultimate));
        glUniform3fv(uniform("uFirstCut"), 1, glm::value_ptr(cut));
        glUniform3fv(uniform("uGridSpacing"), 1, glm::value_ptr(spacing));
        glUniform1i(uniform("uOffset"), mesh.object_offsets[index]);
        glDrawElements(GL_TRIANGLES, impl_->cube.index_count, GL_UNSIGNED_INT, nullptr);
    }
    glDisable(GL_CULL_FACE);
    glActiveTexture(GL_TEXTURE0);
    glUseProgram(impl_->program);

    glDepthMask(GL_FALSE);
    for (std::size_t index = 0; index < scenario.cells.size(); ++index) {
        if (!geometry.hidden_planar_shells.empty() && geometry.hidden_planar_shells[index])
            continue;
        const auto& cell =
            geometry.solid_proxies.empty() ? scenario.cells[index] : geometry.solid_proxies[index];
        const auto& cell_state = state.cells[index];
        const auto material = geometry.solid_materials.empty() ? VisualMaterialKind::Unspecified
                                                               : geometry.solid_materials[index];
        if (material == VisualMaterialKind::Heater) continue; // dedicated visible apparatus pass
        const bool pad = material == VisualMaterialKind::Insulation || material == VisualMaterialKind::ThermalConductor;
        const bool enclosure = !pad && !cell.is_battery && cell.shell_contents_id.empty();
        if (pad && !settings.show_pads)
            continue;
        if (enclosure && !settings.show_enclosure)
            continue;
        const Mesh& body_mesh = cell.shape == ShapeKind::Cylinder ? impl_->cylinder : impl_->cube;
        const float selected = static_cast<int>(index) == selected_cell ? 1.0f : 0.0f;
        auto probe_it = std::find(probed_cells.begin(), probed_cells.end(), static_cast<int>(index));
        const bool probed = probe_it != probed_cells.end();
        glm::vec3 outline =
            probed ? probe_color(static_cast<std::size_t>(std::distance(probed_cells.begin(), probe_it)))
                   : glm::mix(glm::vec3{0.45f, 0.47f, 0.49f}, glm::vec3{0.92f}, selected);
        if (pad && selected == 0.f && !probed)
            outline =
                material == VisualMaterialKind::Insulation ? glm::vec3{.65f, .32f, .12f} : glm::vec3{.92f};
        // Chemistry status is shown in diagnostics, never as a damaged casing.
        // The actual thin casing is already drawn, with holes, by the volume
        // pass. Never cover it with an intact optical box afterwards.
        if (((cell.is_battery && settings.battery_surface_opacity > 0) || (pad && settings.pad_opacity > 0)) && settings.cutaway_fraction > .999f) {
            const auto surface_color =
                field_rgb(FieldLayer::Temperature,
                          float((cell_state.temperature_k - settings.temperature_min_k) /
                                std::max(1.f, settings.temperature_max_k - settings.temperature_min_k)), false);
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, impl_->palettes[0]);
            glActiveTexture(GL_TEXTURE0);
            // A readable macro silhouette, not another set of numerical
            // voxel surfaces. Back faces must not wash out the front face.
            glEnable(GL_CULL_FACE);
            glCullFace(GL_BACK);
            glDepthMask(pad ? GL_FALSE : GL_TRUE);
            auto su = [&](const char* name) {
                auto [it, inserted] = impl_->surface_uniforms.try_emplace(name, -1);
                if (inserted)
                    it->second = glGetUniformLocation(impl_->program, name);
                return it->second;
            };
            glUniform1i(su("uFieldSurface"), 1);
            glUniform1i(su("uSurfaceCylindricalGrid"), scenario.cells[index].shape == ShapeKind::Cylinder && bool(scenario.cells[index].control_volumes));
            glUniform1i(su("uSurfaceSamples"), 0);
            glUniform1i(su("uSurfacePalette"), 1);
            glUniform3i(su("uSurfaceGrid"), cell.thermal_divisions[0], cell.thermal_divisions[1],
                        cell.thermal_divisions[2]);
            glUniform1i(su("uSurfaceOffset"), mesh.object_offsets[index]);
            glUniform1i(su("uSurfaceLayer"), int(FieldLayer::Temperature));
            glUniform2f(su("uSurfaceRange"), settings.temperature_min_k, settings.temperature_max_k);
            glUniform3fv(su("uSurfaceDestroyed"), 1, glm::value_ptr(destroyed_color));
            const auto tint = material == VisualMaterialKind::Insulation ? glm::vec3{.65f,.32f,.12f} : glm::vec3{.92f,.92f,.89f};
            glUniform4f(su("uSurfaceMaterialTint"), tint.x, tint.y, tint.z, pad ? 1.f : 0.f);
            glUniform1f(su("uDamage"), 0.f);
            glUniform1f(su("uSpent"), 0.f);
            impl_->draw(body_mesh, cell_transform(cell, .998f), view_projection,
                        {to_glm_rgb(surface_color), pad ? settings.pad_opacity * .65f : settings.battery_surface_opacity},
                        eye, pad ? .65f : .22f, pad ? .12f : .35f);
            glUniform1i(su("uFieldSurface"), 0);
            glDepthMask(GL_FALSE);
            glDisable(GL_CULL_FACE);
        }
#ifndef __EMSCRIPTEN__
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
#endif
        glLineWidth(probed ? 2.8f : (selected > 0.0f ? 2.3f : 1.0f));
        // Physical can panels do not need six extra nested wire boxes around
        // every battery. Keep one continuous battery silhouette.
        if (cell.shell_contents_id.empty())
            impl_->draw(cell.shape == ShapeKind::Cylinder ? impl_->cylinder_outline : impl_->box_outline,
                        cell_transform(cell, 1.006f), view_projection,
                        {outline, enclosure ? 0.13f
                                            : (probed ? 0.96f : 0.30f + selected * 0.48f)},
                        eye, probed ? 0.9f : 0.42f, 0.20f);
#ifndef __EMSCRIPTEN__
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
#endif
    }

    if (profile) stage(0);
    if ((settings.show_gas || settings.show_combustion) && !geometry.gas.empty()) {
        if (impl_->cached_gas_geometry != &geometry) {
            impl_->gas_display = std::make_unique<GasDisplayModel>(scenario, mesh, geometry);
            impl_->gas_smoother = {};
            impl_->cached_gas_geometry = &geometry;
        }
        const auto raw_display = impl_->gas_display->sample(state, false);
        const auto& display = animation_time_s >= 0
            ? impl_->gas_smoother.sample(raw_display, state.time_s, animation_time_s) : raw_display;
        const auto gp = impl_->gas_program;
        glUseProgram(gp);
        auto gu = [&](const char* n) {
            auto [it, inserted] = impl_->gas_uniforms.try_emplace(n, -1);
            if (inserted)
                it->second = glGetUniformLocation(gp, n);
            return it->second;
        };
        glUniform1f(gu("uCut"), 1);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_FRONT);
        glDisable(GL_DEPTH_TEST);
        // Detach sampled depth from the draw FBO to avoid a texture feedback
        // loop. Reattach before drawing depth-tested flow particles.
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, impl_->depth_buffer);
        glUniform1i(gu("uSceneDepth"), 2);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, impl_->palettes[0]);
        glUniform1i(gu("uPalette"), 1);
        const auto inverse_vp = glm::inverse(view_projection);
        glUniformMatrix4fv(gu("uInverseVP"), 1, GL_FALSE, glm::value_ptr(inverse_vp));
        glUniform2f(gu("uViewport"), width, height);
        glUniform2f(gu("uRange"), settings.temperature_min_k, settings.temperature_max_k);
        glUniform1f(gu("uThreshold"), settings.temperature_min_k + settings.gas_threshold_k);
        glUniform1i(gu("uHotOnly"), settings.hot_gas_only);
        glUniform1f(gu("uFlameTime"), float(std::fmod(animation_time_s >= 0 ? animation_time_s : state.time_s, 4096.0)));
        glUniform1f(gu("uFlameOpacity"), settings.show_combustion ? settings.flame_opacity : 0.f);
        std::vector<const GasVisualRegion*> gas_order;
        for (const auto& g : geometry.gas) {
            const auto& spatial = display.regions[std::size_t(&g - geometry.gas.data())];
            const bool burning = settings.show_combustion && settings.flame_opacity > 0 &&
                                 (spatial.combustion_power_w > 0 ||
                                  *std::max_element(spatial.flame_corners.begin(),spatial.flame_corners.end())>0);
            if (g.compartment < int(state.process.gas.size()) &&
                (settings.show_far_gas || !g.case_clipped || !g.case_clips.empty()) &&
                spatial.mass_kg > 0 &&
                (burning || (settings.show_gas && (!settings.hot_gas_only ||
                    spatial.temperature_k >
                        settings.temperature_min_k + settings.gas_threshold_k))))
                gas_order.push_back(&g);
        }
        std::stable_sort(gas_order.begin(), gas_order.end(), [&](auto a, auto b) {
            return glm::distance(to_glm(a->center), eye) > glm::distance(to_glm(b->center), eye);
        });
        glBindVertexArray(impl_->cube.vao);
        for (const auto* g : gas_order) {
            const auto& spatial = display.regions[std::size_t(g - geometry.gas.data())];
            const float temperature = spatial.temperature_k;
            // Fixed optical scale (1 W/ml), never normalized to the hottest
            // compartment: weak reactions must not look like intense burning.
            const double power_density = spatial.combustion_power_density_w_m3;
            glUniform1f(gu("uBurnIntensity"), float(power_density / (power_density + 1e6)));
            glUniform1fv(gu("uFlameCorners"),8,spatial.flame_corners.data());
            glUniform1i(gu("uFlameOpenFaces"),spatial.flame_open_faces);
            const auto model =
                glm::translate(glm::mat4(1), to_glm(g->center)) * glm::scale(glm::mat4(1), to_glm(g->size));
            const auto mvp = view_projection * model, inverse = glm::inverse(model);
            const auto local_eye = glm::vec3(inverse * glm::vec4(eye, 1));
            glUniformMatrix4fv(gu("uMVP"), 1, GL_FALSE, glm::value_ptr(mvp));
            glUniform3fv(gu("uLocalEye"), 1, glm::value_ptr(local_eye));
            glUniform3f(gu("uCenter"), g->center.x, g->center.y, g->center.z);
            glUniform3f(gu("uSize"), g->size.x, g->size.y, g->size.z);
            glUniform3f(gu("uExcludeCenter"), g->excluded_center.x, g->excluded_center.y,
                        g->excluded_center.z);
            glUniform3f(gu("uExcludeSize"), g->excluded_size.x, g->excluded_size.y, g->excluded_size.z);
            if (g->excluded_cylinders.size() > 64)
                throw std::runtime_error("Visual gas region exceeds 64 cylinder exclusions");
            std::vector<glm::vec4> cylinder_bounds;
            std::vector<float> cylinder_heights;
            for (const auto& c : g->excluded_cylinders) {
                cylinder_bounds.emplace_back(to_glm(c.center), float(c.radius_m));
                cylinder_heights.push_back(c.height_m);
            }
            glUniform1i(gu("uCylinderCount"), cylinder_bounds.size());
            if (!cylinder_bounds.empty()) {
                glUniform4fv(gu("uCylinders"), cylinder_bounds.size(), glm::value_ptr(cylinder_bounds[0]));
                glUniform1fv(gu("uCylinderHeights"), cylinder_heights.size(), cylinder_heights.data());
            }
            if (g->polygon.size() > 12)
                throw std::runtime_error("Visual gas polygon exceeds 12 sides");
            glUniform1i(gu("uPolygonCount"), g->polygon.size());
            if (!g->polygon.empty())
                glUniform2fv(gu("uPolygon"), g->polygon.size(), g->polygon[0].data());
            glUniform1f(gu("uTemperature"), temperature);
            glUniform2f(gu("uBounds"), spatial.minimum_k, spatial.maximum_k);
            glUniform3f(gu("uGradient"), spatial.temperature_gradient.x, spatial.temperature_gradient.y,
                        spatial.temperature_gradient.z);
            const auto displacement = settings.show_flux ? spatial.displacement : Vec3{};
            glUniform3f(gu("uDisplacement"), displacement.x, displacement.y, displacement.z);
            // Optical gain is a display setting, not a gas density claim.
            // Coarse distant chamber cells must not become an opaque screen.
            const float optical_length =
                std::max({float(g->size.x), float(g->size.y), float(g->size.z), .02f});
            const double initial_mass = scenario.gas_compartments[g->compartment].initial_mass_kg;
            const double mass = spatial.mass_kg;
            const float density =
                mass > 0 && initial_mass > 0 ? std::clamp(float(mass / initial_mass), .1f, 4.f) : 1.f;
            glUniform1f(gu("uDensity"),
                        settings.show_gas ? settings.gas_opacity * 30.f * density *
                            std::min(1.f, .04f / optical_length) : 0.f);
            if (settings.show_far_gas || !g->case_clipped) {
                glUniform3f(gu("uClipLow"), -.5f, -.5f, -.5f);
                glUniform3f(gu("uClipHigh"), .5f, .5f, .5f);
                glDrawElements(GL_TRIANGLES, impl_->cube.index_count, GL_UNSIGNED_INT, nullptr);
            } else for (const auto& clip : g->case_clips) {
                glUniform3f(gu("uClipLow"), (clip.low[0]-g->center.x)/g->size.x,
                            (clip.low[1]-g->center.y)/g->size.y, (clip.low[2]-g->center.z)/g->size.z);
                glUniform3f(gu("uClipHigh"), (clip.high[0]-g->center.x)/g->size.x,
                            (clip.high[1]-g->center.y)/g->size.y, (clip.high[2]-g->center.z)/g->size.z);
                glDrawElements(GL_TRIANGLES, impl_->cube.index_count, GL_UNSIGNED_INT, nullptr);
            }
        }
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, impl_->depth_buffer, 0);
        glActiveTexture(GL_TEXTURE0);
        glDisable(GL_CULL_FACE);
        glEnable(GL_DEPTH_TEST);
        glUseProgram(impl_->program);
    }

    // Accepted openings form one soft irregular mark per physical plate.
    // Cyan outlines are reserved for the case holes and still-closed valves.
    // Batch all outlines; do not allocate/delete hundreds of GL meshes/frame.
    std::vector<Vertex> aperture_vertices;
    std::vector<unsigned int> aperture_indices;
    if (profile) stage(1);
    std::vector<Vertex> rupture_vertices;
    std::vector<unsigned int> rupture_indices;
    if (settings.show_enclosure)
        for (const auto& hole : geometry.case_openings) {
            const int u = (hole.axis + 1) % 3, v = (hole.axis + 2) % 3;
            glm::vec3 normal{}; normal[hole.axis] = hole.sign;
            const int count = hole.circle ? 64 : 4;
            const auto offset = static_cast<unsigned int>(aperture_vertices.size());
            for (int i = 0; i < count; ++i) {
                auto p = to_glm(hole.center) + normal * extent * .0006f;
                const double angle = 2 * pi * i / count;
                p[u] += hole.size[0] / 2 * (hole.circle ? std::cos(angle) : (i == 0 || i == 3 ? -1 : 1));
                p[v] += hole.size[1] / 2 * (hole.circle ? std::sin(angle) : (i < 2 ? -1 : 1));
                aperture_vertices.push_back({p, normal});
                aperture_indices.push_back(offset + i);
                aperture_indices.push_back(offset + (i + 1) % count);
            }
        }
    // Closed valves are geometry annotations, not damage. Show their outlines
    // only when ports are explicitly requested (e.g. the editor preview).
    if (settings.show_ports)
        for (std::size_t k = 0; k < scenario.gas_channels.size(); ++k) {
            const auto& c = scenario.gas_channels[k];
            if (!c.rupture || c.shell_object < 0 || c.shell_thermal_volume < 0 ||
                k >= state.process.channels.size())
                continue;
            const auto& aperture = state.process.channels[k];
            const bool closed_valve = aperture.effective_area_m2 <= 0 && c.opening.valve_radius_m > 0;
            if (!closed_valve)
                continue;
            const auto port = std::find_if(scenario.ports.begin(), scenario.ports.end(),
                                           [&](auto& p) { return p.id == c.port_id; });
            if (port == scenario.ports.end())
                continue;
            const auto& shell = scenario.cells[c.shell_object];
            if (shell.control_volumes) continue; // curved valve/rupture is drawn in its surface chart
            const auto& patch = mesh.volumes[mesh.object_offsets[c.shell_object] + c.shell_thermal_volume];
            const auto normal = glm::normalize(to_glm(port->normal));
            auto center = to_glm(shell.position_m) + to_glm(patch.local_center_m);
            const int axis = port->surface[1] - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
            center[axis] = to_glm(port->centroid_m)[axis];
            const auto size = to_glm(patch.size_m);
            const auto patch_center = center;
            center[u] += c.opening.valve_u_m;
            center[v] += c.opening.valve_v_m;
            const float radius = c.opening.valve_radius_m;
            // Clipped circle perimeter: same patch boundaries as the solver.
            std::vector<Vertex> vertices;
            std::vector<unsigned int> indices;
            for (int n = 0; n < 48; ++n) {
                const float angle = 2 * pi * n / 48;
                auto p = center;
                p[u] = std::clamp(center[u] + radius * std::cos(angle), patch_center[u] - size[u] / 2,
                                  patch_center[u] + size[u] / 2);
                p[v] = std::clamp(center[v] + radius * std::sin(angle), patch_center[v] - size[v] / 2,
                                  patch_center[v] + size[v] / 2);
                vertices.push_back({p, normal});
            }
            for (int n = 0; n < 48; ++n) {
                indices.push_back(n);
                indices.push_back((n + 1) % 48);
            }
            const auto offset = static_cast<unsigned int>(aperture_vertices.size());
            for (auto& vertex : vertices) {
                const auto p = vertex.position;
                const auto mapped = map_visual_shell_point(scenario, geometry, c.shell_object,
                    {p.x, p.y, p.z}, {normal.x, normal.y, normal.z}, extent * .0006f);
                vertex.position = to_glm(mapped.position);
                vertex.normal = to_glm(mapped.normal);
            }
            aperture_vertices.insert(aperture_vertices.end(), vertices.begin(), vertices.end());
            for (auto i : indices)
                aperture_indices.push_back(offset + i);
        }
    // Index accepted openings once. A closed plate has nothing to paint;
    // scanning the entire gas graph for each surface tile dominated UI time.
    std::vector<std::vector<std::size_t>> open_channels(scenario.cells.size());
    std::vector<std::vector<std::size_t>> open_pixels(scenario.cells.size());
    if (settings.show_ruptures)
        for (std::size_t k=0;k<state.process.fracture_pixels.size();++k) {
            const auto& p=state.process.fracture_pixels[k];
            if (p.object>=0 && p.object<int(scenario.cells.size()) && p.opening_fraction>0.)
                open_pixels[p.object].push_back(k);
        }
    if (settings.show_ruptures)
        for (std::size_t k=0; k<scenario.gas_channels.size() && k<state.process.channels.size(); ++k) {
            const auto& ch=scenario.gas_channels[k];
            if (ch.shell_object >= 0 && ch.shell_thermal_volume >= 0 &&
                state.process.channels[k].opening_fraction > 0)
                open_channels[ch.shell_object].push_back(k);
        }
    if (settings.show_ruptures)
        for (std::size_t object=0; object<scenario.cells.size(); ++object) {
            const auto& shell=scenario.cells[object];
            if(shell.shell_contents_id.empty() || (open_channels[object].empty() && open_pixels[object].empty()))continue;
            if(shell.control_volumes) {
                append_curved_rupture<Vertex>(scenario,state,int(object),extent*.0006f,
                                             open_pixels[object],rupture_vertices,rupture_indices);
                continue;
            }
            const int axis=shell.id.back()-'x',u=(axis+1)%3,v=(axis+2)%3;
            if(axis<0 || axis>2)continue;
            std::vector<rupture_ink::Site> sites;
            glm::vec3 normal{};glm::vec3 origin=to_glm(shell.position_m);
            for(const auto k : open_channels[object]) {
                const auto& c=scenario.gas_channels[k];const auto& aperture=state.process.channels[k];
                if(c.shell_object!=int(object) || c.shell_thermal_volume<0 || aperture.effective_area_m2<=0)continue;
                const auto port=std::find_if(scenario.ports.begin(),scenario.ports.end(),[&](const auto& p){return p.id==c.port_id;});
                if(port==scenario.ports.end())continue;
                normal=to_glm(port->normal);
                origin[axis]=to_glm(port->centroid_m)[axis];
                const auto& tile=mesh.volumes[mesh.object_offsets[object]+c.shell_thermal_volume];
                const auto p=to_glm(tile.local_center_m),size=to_glm(tile.size_m);
                const float fraction=std::clamp(float(aperture.opening_fraction),0.f,1.f);
                sites.push_back({{p[u]+float(c.opening.valve_u_m)*(1-fraction),
                                  p[v]+float(c.opening.valve_v_m)*(1-fraction)},
                                 {size[u]/2,size[v]/2},fraction});
            }
            if(sites.empty())continue;
            sites=rupture_ink::prepare(sites);
            const rupture_ink::Sampler ink(sites);
            const glm::vec2 dimensions{shell.dimensions_m[u],shell.dimensions_m[v]};
            const auto base=static_cast<unsigned>(rupture_vertices.size());
            constexpr unsigned resolution=48;
            for(unsigned y=0;y<=resolution;++y)for(unsigned x=0;x<=resolution;++x) {
                const auto uv=(glm::vec2(x,y)/float(resolution)-.5f)*dimensions;
                auto p=origin;p[u]+=uv.x;p[v]+=uv.y;
                const auto mapped=map_visual_shell_point(scenario,geometry,object,{p.x,p.y,p.z},
                    {normal.x,normal.y,normal.z},extent*.0006f);
                rupture_vertices.push_back({to_glm(mapped.position),to_glm(mapped.normal),
                    ink.sample(uv,dimensions)});
            }
            for(unsigned y=0;y<resolution;++y)for(unsigned x=0;x<resolution;++x) {
                const unsigned i=base+y*(resolution+1)+x;
                for(unsigned index:{i,i+1,i+resolution+1,i+1,i+resolution+2,i+resolution+1})
                    rupture_indices.push_back(index);
            }
        }
    if (!aperture_indices.empty()) {
        Mesh rings;
        rings.upload(aperture_vertices, aperture_indices, GL_LINES);
        glLineWidth(1.0f);
        impl_->draw(rings, glm::mat4(1), view_projection, {.28f, .84f, 1.f, .45f}, eye, 1, 0);
        rings.destroy();
    }
    if (profile) stage(2);
    if (!rupture_indices.empty()) {
        Mesh spots;
        spots.upload(rupture_vertices, rupture_indices, GL_TRIANGLES);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glUniform1i(glGetUniformLocation(impl_->program,"uRuptureInk"),1);
        impl_->draw(spots, glm::mat4(1), view_projection, {1.f,1.f,1.f,1.f}, eye, 1, 0);
        glUniform1i(glGetUniformLocation(impl_->program,"uRuptureInk"),0);
        spots.destroy();
    }

    if (settings.show_ports) {
        const float diameter = extent * 0.025f;
        for (const auto& port : scenario.ports) {
            const glm::vec3 color =
                port.kind == "vent" ? glm::vec3{1.0f, 0.24f, 0.04f} : glm::vec3{0.1f, 0.85f, 0.95f};
            const glm::mat4 model = glm::translate(glm::mat4(1), to_glm(port.centroid_m)) *
                                    glm::scale(glm::mat4(1), glm::vec3(diameter));
            impl_->draw(impl_->sphere, model, view_projection, {color, 0.88f}, eye, 1.1f, 0.6f);
        }
    }
    // Apparatus locator, deliberately x-ray: a 0.2 mm heater buried between
    // a cell and a pad must remain discoverable. Geometry is NOT enlarged and
    // this orange annotation is not a thermal-palette measurement.
    if (settings.show_heaters && !geometry.solid_materials.empty()) {
        glUseProgram(impl_->program);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
            if (geometry.solid_materials[i] != VisualMaterialKind::Heater) continue;
            const auto& cell = geometry.solid_proxies.empty() ? scenario.cells[i] : geometry.solid_proxies[i];
            const int mount = geometry.heater_shapes.empty() ? 0 : geometry.heater_shapes[i];
            bool stopped = false;
            for (std::size_t p = 0; p < scenario.heating_protocols.size() && p < state.heaters.size(); ++p)
                if (scenario.heating_protocols[p].heater_id == scenario.cells[i].id)
                    stopped |= state.heaters[p].stopped;
            const auto fill = stopped ? glm::vec4{.06f,.06f,.06f,.18f} : glm::vec4{1.f,.65f,.03f,.24f};
            const auto line = stopped ? glm::vec4{0.f,0.f,0.f,1.f} : glm::vec4{1.f,.9f,.02f,1.f};
            impl_->draw(mount == 1 ? impl_->heater_sleeve : mount == 2 ? impl_->cylinder : impl_->cube,
                         cell_transform(cell), view_projection, fill, eye, 1.f, 0.f);
            glLineWidth(3.f);
            impl_->draw(mount ? impl_->cylinder_outline : impl_->box_outline, cell_transform(cell),
                         view_projection, line, eye, 1.f, 0.f);
        }
        glEnable(GL_DEPTH_TEST);
    }
    glDepthMask(GL_TRUE);
    glLineWidth(1.0f);
    glBindVertexArray(0);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
#ifdef __EMSCRIPTEN__
    glBindFramebuffer(GL_READ_FRAMEBUFFER, impl_->fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
#endif
    if (profile) {
        stage(3);
        if (++measured % 60 == 0) {
            std::fprintf(stderr,"Render ms: solid=%.3f gas=%.3f rupture=%.3f other=%.3f GL=%s\n",timings[0]/60,timings[1]/60,timings[2]/60,timings[3]/60,glGetString(GL_RENDERER));
            timings.fill(0);
        }
    }
    return impl_->color_texture;
}

int SceneRenderer::pick_cell(float x_px, float y_px, int width, int height, const Scenario& scenario,
                             const OrbitCamera& camera, const VisualGeometry* geometry,
                             const VisualSettings* settings, bool pick_enclosure) const {
    if (width <= 0 || height <= 0 || scenario.cells.empty())
        return -1;
    const SceneFrame frame = make_scene_frame(scenario, camera, width, height);
    const float ndc_x = 2.0f * x_px / static_cast<float>(width) - 1.0f;
    const float ndc_y = 1.0f - 2.0f * y_px / static_cast<float>(height);
    const glm::mat4 inverse_vp = glm::inverse(frame.view_projection);
    glm::vec4 near_point = inverse_vp * glm::vec4(ndc_x, ndc_y, -1.0f, 1.0f);
    glm::vec4 far_point = inverse_vp * glm::vec4(ndc_x, ndc_y, 1.0f, 1.0f);
    near_point /= near_point.w;
    far_point /= far_point.w;
    const glm::vec3 ray_origin = glm::vec3(near_point);
    const glm::vec3 ray_direction = glm::normalize(glm::vec3(far_point - near_point));

    int best_cell = -1;
    float best_t = std::numeric_limits<float>::max();
    for (std::size_t index = 0; index < scenario.cells.size(); ++index) {
        // Select physical objects, not the six generated shell panels of a battery.
        if (!scenario.cells[index].shell_contents_id.empty())
            continue;
        const auto material = geometry && !geometry->solid_materials.empty() ? geometry->solid_materials[index] : VisualMaterialKind::Unspecified;
        const bool pad = material == VisualMaterialKind::Insulation || material == VisualMaterialKind::ThermalConductor;
        if (material == VisualMaterialKind::Heater && settings && !settings->show_heaters) continue;
        if (material == VisualMaterialKind::Enclosure && !pick_enclosure) continue;
        if (settings && ((pad && !settings->show_pads) || (!pad && material != VisualMaterialKind::Heater && !scenario.cells[index].is_battery && !settings->show_enclosure))) continue;
        const auto& cell = geometry && !geometry->solid_proxies.empty() ? geometry->solid_proxies[index]
                                                                        : scenario.cells[index];
        const glm::mat4 inverse_model = glm::inverse(cell_transform(cell));
        const glm::vec3 local_origin = glm::vec3(inverse_model * glm::vec4(ray_origin, 1.0f));
        const glm::vec3 local_direction = glm::vec3(inverse_model * glm::vec4(ray_direction, 0.0f));
        float hit_t = 0.0f;
        const bool sleeve = geometry && !geometry->heater_shapes.empty() && geometry->heater_shapes[index]==1;
        if ((cell.shape == ShapeKind::Cylinder ? ray_unit_cylinder(local_origin, local_direction, hit_t, sleeve)
                                               : ray_unit_box(local_origin, local_direction, hit_t)) &&
            hit_t >= 0.0f && hit_t < best_t) {
            best_t = hit_t;
            best_cell = static_cast<int>(index);
        }
    }
    return best_cell;
}

bool SceneRenderer::pick_horizontal_plane(float x, float y, int width, int height, const Scenario& scenario,
                                          const OrbitCamera& camera, double z, Vec3& point) const {
    if (width <= 0 || height <= 0 || !std::isfinite(z)) return false;
    const auto frame = make_scene_frame(scenario, camera, width, height);
    const auto inverse = glm::inverse(frame.view_projection);
    auto near = inverse * glm::vec4(2*x/width-1, 1-2*y/height, -1, 1);
    auto far = inverse * glm::vec4(2*x/width-1, 1-2*y/height, 1, 1);
    if (near.w == 0 || far.w == 0) return false;
    near /= near.w; far /= far.w;
    const auto origin = glm::vec3(near), direction = glm::normalize(glm::vec3(far-near));
    if (std::abs(direction.z) < 1e-6f) return false;
    const auto t = (float(z) - origin.z) / direction.z;
    if (t < 0 || !std::isfinite(t)) return false;
    const auto hit = origin + direction*t;
    point = {hit.x, hit.y, z};
    return std::isfinite(hit.x) && std::isfinite(hit.y);
}

int SceneRenderer::pick_case_surface(float x, float y, int width, int height, const Scenario& scenario,
                                     const OrbitCamera& camera, const VisualGeometry& geometry, Vec3& point) const {
    if (width <= 0 || height <= 0) return -1;
    const auto frame = make_scene_frame(scenario, camera, width, height);
    const auto inverse = glm::inverse(frame.view_projection);
    auto near = inverse * glm::vec4(2*x/width-1, 1-2*y/height, -1, 1);
    auto far = inverse * glm::vec4(2*x/width-1, 1-2*y/height, 1, 1);
    near /= near.w; far /= far.w;
    const auto origin = glm::vec3(near), direction = glm::normalize(glm::vec3(far-near));
    int best = -1;
    float distance = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
        if (geometry.solid_materials.empty() || geometry.solid_materials[i] != VisualMaterialKind::Enclosure) continue;
        const auto transform = glm::inverse(cell_transform(scenario.cells[i]));
        const auto local = glm::vec3(transform * glm::vec4(origin, 1));
        const auto ray = glm::vec3(transform * glm::vec4(direction, 0));
        float t;
        if (ray_unit_box(local, ray, t) && t >= 0 && t < distance) { distance = t; best = int(i); }
    }
    if (best >= 0) {
        const auto p = origin + distance * direction;
        point = {p.x, p.y, p.z};
    }
    return best;
}

void SceneRenderer::destroy() {
    if (!impl_)
        return;
    impl_->gas_uniforms.clear();
    impl_->volume_uniforms.clear();
    impl_->surface_uniforms.clear();
    impl_->gpu_colors.reset();
    impl_->cached_mesh = nullptr;
    impl_->cached_volume_count = 0;
    impl_->cached_cutaway = -1;
    impl_->cube.destroy();
    impl_->box_outline.destroy();
    impl_->cylinder.destroy();
    impl_->cylinder_outline.destroy();
    impl_->cone.destroy();
    impl_->sphere.destroy();
    if (impl_->instance_buffer)
        glDeleteBuffers(1, &impl_->instance_buffer);
    impl_->instance_buffer = 0;
    if (impl_->color_buffer)
        glDeleteBuffers(1, &impl_->color_buffer);
    impl_->color_buffer = 0;
    if (impl_->sample_texture)
        glDeleteTextures(1, &impl_->sample_texture);
    glDeleteTextures(2, impl_->palettes);
    if (impl_->volume_program)
        glDeleteProgram(impl_->volume_program);
    if (impl_->gas_program)
        glDeleteProgram(impl_->gas_program);
    impl_->gas_display.reset();
    impl_->cached_gas_geometry = nullptr;
    impl_->gas_program = 0;
    impl_->sample_texture = impl_->volume_program = 0;
    impl_->palettes[0] = impl_->palettes[1] = 0;
    if (impl_->program)
        glDeleteProgram(impl_->program);
    if (impl_->fbo)
        glDeleteFramebuffers(1, &impl_->fbo);
    if (impl_->color_texture)
        glDeleteTextures(1, &impl_->color_texture);
    if (impl_->depth_buffer)
        glDeleteTextures(1, &impl_->depth_buffer);
    impl_->program = impl_->fbo = impl_->color_texture = impl_->depth_buffer = 0;
}

} // namespace battery
