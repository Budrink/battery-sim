// Layer 5 (Visualization): Orbit camera framing and 3D ray picking
// (cells, horizontal placement planes, and enclosure surfaces).

#include "render_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace battery {
namespace render_detail {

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

bool ray_unit_cylinder(glm::vec3 o, glm::vec3 d, float& hit, bool sides_only) {
    if (sides_only) {
        const float a = d.x * d.x + d.y * d.y, b = o.x * d.x + o.y * d.y, c = o.x * o.x + o.y * o.y - .25f;
        if (a < 1e-12f || b * b - a * c < 0)
            return false;
        const float root = std::sqrt(b * b - a * c);
        for (float t : {(-b - root) / a, (-b + root) / a})
            if (t >= 0 && std::abs(o.z + t * d.z) <= .5f) {
                hit = t;
                return true;
            }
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

} // namespace render_detail

int SceneRenderer::pick_cell(float x_px, float y_px, int width, int height, const Scenario& scenario,
                             const OrbitCamera& camera, const VisualGeometry* geometry,
                             const VisualSettings* settings, bool pick_enclosure) const {
    using namespace render_detail;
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
        const auto material = geometry && !geometry->solid_materials.empty() ? geometry->solid_materials[index]
                                                                             : VisualMaterialKind::Unspecified;
        const bool pad =
            material == VisualMaterialKind::Insulation || material == VisualMaterialKind::ThermalConductor;
        if (material == VisualMaterialKind::Heater && settings && !settings->show_heaters)
            continue;
        if (material == VisualMaterialKind::Enclosure && !pick_enclosure)
            continue;
        if (settings && ((pad && !settings->show_pads) ||
                         (!pad && material != VisualMaterialKind::Heater && !scenario.cells[index].is_battery &&
                          !settings->show_enclosure)))
            continue;
        const auto& cell = geometry && !geometry->solid_proxies.empty() ? geometry->solid_proxies[index]
                                                                        : scenario.cells[index];
        const glm::mat4 inverse_model = glm::inverse(cell_transform(cell));
        const glm::vec3 local_origin = glm::vec3(inverse_model * glm::vec4(ray_origin, 1.0f));
        const glm::vec3 local_direction = glm::vec3(inverse_model * glm::vec4(ray_direction, 0.0f));
        float hit_t = 0.0f;
        const bool sleeve = geometry && !geometry->heater_shapes.empty() && geometry->heater_shapes[index] == 1;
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
    using namespace render_detail;
    if (width <= 0 || height <= 0 || !std::isfinite(z))
        return false;
    const auto frame = make_scene_frame(scenario, camera, width, height);
    const auto inverse = glm::inverse(frame.view_projection);
    auto near = inverse * glm::vec4(2 * x / width - 1, 1 - 2 * y / height, -1, 1);
    auto far = inverse * glm::vec4(2 * x / width - 1, 1 - 2 * y / height, 1, 1);
    if (near.w == 0 || far.w == 0)
        return false;
    near /= near.w;
    far /= far.w;
    const auto origin = glm::vec3(near), direction = glm::normalize(glm::vec3(far - near));
    if (std::abs(direction.z) < 1e-6f)
        return false;
    const auto t = (float(z) - origin.z) / direction.z;
    if (t < 0 || !std::isfinite(t))
        return false;
    const auto hit = origin + direction * t;
    point = {hit.x, hit.y, z};
    return std::isfinite(hit.x) && std::isfinite(hit.y);
}

int SceneRenderer::pick_case_surface(float x, float y, int width, int height, const Scenario& scenario,
                                     const OrbitCamera& camera, const VisualGeometry& geometry,
                                     Vec3& point) const {
    using namespace render_detail;
    if (width <= 0 || height <= 0)
        return -1;
    const auto frame = make_scene_frame(scenario, camera, width, height);
    const auto inverse = glm::inverse(frame.view_projection);
    auto near = inverse * glm::vec4(2 * x / width - 1, 1 - 2 * y / height, -1, 1);
    auto far = inverse * glm::vec4(2 * x / width - 1, 1 - 2 * y / height, 1, 1);
    near /= near.w;
    far /= far.w;
    const auto origin = glm::vec3(near), direction = glm::normalize(glm::vec3(far - near));
    int best = -1;
    float distance = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
        if (geometry.solid_materials.empty() || geometry.solid_materials[i] != VisualMaterialKind::Enclosure)
            continue;
        const auto transform = glm::inverse(cell_transform(scenario.cells[i]));
        const auto local = glm::vec3(transform * glm::vec4(origin, 1));
        const auto ray = glm::vec3(transform * glm::vec4(direction, 0));
        float t;
        if (ray_unit_box(local, ray, t) && t >= 0 && t < distance) {
            distance = t;
            best = int(i);
        }
    }
    if (best >= 0) {
        const auto p = origin + distance * direction;
        point = {p.x, p.y, p.z};
    }
    return best;
}

} // namespace battery
