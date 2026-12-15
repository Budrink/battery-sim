#pragma once

// Layer 5 (Visualization — Internal Renderer Module Interface):
// Shared GL/GLES3 types, procedural mesh builders, shader compilers,
// transform/color helpers, and camera/ray-picking utilities used by both
// Desktop OpenGL 3.3 and Emscripten WebGL2 builds.

#include "battery_native/render/renderer.hpp"
#ifndef __EMSCRIPTEN__
#include <GLFW/glfw3.h>
#else
#include <GLES3/gl3.h>
#endif

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/quaternion.hpp>

#include <array>
#include <vector>

namespace battery::render_detail {

constexpr float pi = 3.14159265358979323846f;

// Deliberately outside both scalar palettes: unmistakable burnt/destroyed state.
constexpr glm::vec3 destroyed_color{destroyed_rgb[0], destroyed_rgb[1], destroyed_rgb[2]};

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
                GLenum draw_mode = GL_TRIANGLES);
    void destroy();
};

struct SceneFrame {
    glm::vec3 minimum{0};
    glm::vec3 maximum{0};
    glm::vec3 center{0};
    glm::vec3 eye{0};
    float extent = 1.0f;
    glm::mat4 view_projection{1.0f};
};

inline glm::vec3 to_glm(const Vec3& value) {
    return {static_cast<float>(value.x), static_cast<float>(value.y), static_cast<float>(value.z)};
}

inline glm::vec3 to_glm_rgb(const Rgb& color) {
    return {color[0], color[1], color[2]};
}

inline glm::vec3 degradation_color(float normalized) {
    return to_glm_rgb(degradation_rgb(normalized));
}

inline glm::vec3 probe_color(std::size_t index) {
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

inline glm::mat4 cell_transform(const CellConfig& cell, float inset = 1.0f) {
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

// Rigid local frame for a pouch cell with X always along the thinner horizontal axis
// (so the pillow faces, perimeter heat-seal flange, and dual top tabs orient properly even if dy < dx).
inline glm::mat4 pouch_local_frame(const CellConfig& cell, float& thin_m, float& wide_m, float& height_m) {
    const auto& q = cell.orientation_xyzw;
    glm::mat4 frame = glm::translate(glm::mat4(1.0f), to_glm(cell.position_m));
    frame *= glm::toMat4(glm::normalize(glm::quat(static_cast<float>(q[3]), static_cast<float>(q[0]),
                                                  static_cast<float>(q[1]), static_cast<float>(q[2]))));
    const float dx = static_cast<float>(cell.dimensions_m[0]);
    const float dy = static_cast<float>(cell.dimensions_m[1]);
    height_m = static_cast<float>(cell.dimensions_m[2]);
    if (dy < dx) {
        frame = glm::rotate(frame, pi * 0.5f, glm::vec3{0.0f, 0.0f, 1.0f});
        thin_m = dy;
        wide_m = dx;
    } else {
        thin_m = dx;
        wide_m = dy;
    }
    return frame;
}

// Shader compilation & main surface program (shaders.cpp)
GLuint compile_shader(GLenum type, const char* source);
GLuint create_program();

// Procedural 3D mesh builders (mesh_primitives.cpp)
Mesh make_cube();
Mesh make_box_outline();
Mesh make_cylinder(int segments = 48, bool caps = true);
Mesh make_cylinder_outline(int segments = 64);
Mesh make_cone(int segments = 36);
Mesh make_sphere(int slices = 32, int stacks = 20);
Mesh make_pouch_body();

// Camera framing & ray intersection (camera_picking.cpp)
SceneFrame make_scene_frame(const Scenario& scenario, const OrbitCamera& camera, int width, int height);
bool ray_unit_box(const glm::vec3& origin, const glm::vec3& direction, float& hit_t);
bool ray_unit_cylinder(glm::vec3 o, glm::vec3 d, float& hit, bool sides_only = false);

} // namespace battery::render_detail
