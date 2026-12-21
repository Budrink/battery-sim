#include "render_internal.hpp"
#ifndef __EMSCRIPTEN__
#include "battery_native/render/cuda_gl_field.hpp"
#else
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
using namespace render_detail;

struct VolUniforms {
    GLint samples = -1, palette = -1, layer = -1, range = -1, opacity = -1, cut = -1, destroyed = -1;
    GLint material_damage = -1, cylinder = -1, cylindrical_grid = -1, material_tint = -1, plate_axis = -1;
    GLint dimensions = -1, hole_count = -1, hole_axis = -1, holes = -1, hole_bounds = -1, mvp = -1;
    GLint local_eye = -1, grid = -1, first_center = -1, second_center = -1, last_center = -1;
    GLint penultimate_center = -1, first_cut = -1, grid_spacing = -1, offset = -1, volume_steps = -1;

    void resolve(GLuint p) {
        samples = glGetUniformLocation(p, "uSamples");
        palette = glGetUniformLocation(p, "uPalette");
        layer = glGetUniformLocation(p, "uLayer");
        range = glGetUniformLocation(p, "uRange");
        opacity = glGetUniformLocation(p, "uOpacity");
        cut = glGetUniformLocation(p, "uCut");
        destroyed = glGetUniformLocation(p, "uDestroyed");
        material_damage = glGetUniformLocation(p, "uMaterialDamage");
        cylinder = glGetUniformLocation(p, "uCylinder");
        cylindrical_grid = glGetUniformLocation(p, "uCylindricalGrid");
        material_tint = glGetUniformLocation(p, "uMaterialTint");
        plate_axis = glGetUniformLocation(p, "uPlateAxis");
        dimensions = glGetUniformLocation(p, "uDimensions");
        hole_count = glGetUniformLocation(p, "uHoleCount");
        hole_axis = glGetUniformLocation(p, "uHoleAxis");
        holes = glGetUniformLocation(p, "uHoles");
        hole_bounds = glGetUniformLocation(p, "uHoleBounds");
        mvp = glGetUniformLocation(p, "uMVP");
        local_eye = glGetUniformLocation(p, "uLocalEye");
        grid = glGetUniformLocation(p, "uGrid");
        first_center = glGetUniformLocation(p, "uFirstCenter");
        second_center = glGetUniformLocation(p, "uSecondCenter");
        last_center = glGetUniformLocation(p, "uLastCenter");
        penultimate_center = glGetUniformLocation(p, "uPenultimateCenter");
        first_cut = glGetUniformLocation(p, "uFirstCut");
        grid_spacing = glGetUniformLocation(p, "uGridSpacing");
        offset = glGetUniformLocation(p, "uOffset");
        volume_steps = glGetUniformLocation(p, "uVolumeSteps");
    }
};

struct SurfUniforms {
    GLint field_surface = -1, cylindrical_grid = -1, samples = -1, palette = -1, grid = -1, offset = -1;
    GLint layer = -1, range = -1, destroyed = -1, material_tint = -1, damage = -1, spent = -1;
    GLint rupture_ink = -1;

    void resolve(GLuint p) {
        field_surface = glGetUniformLocation(p, "uFieldSurface");
        cylindrical_grid = glGetUniformLocation(p, "uSurfaceCylindricalGrid");
        samples = glGetUniformLocation(p, "uSurfaceSamples");
        palette = glGetUniformLocation(p, "uSurfacePalette");
        grid = glGetUniformLocation(p, "uSurfaceGrid");
        offset = glGetUniformLocation(p, "uSurfaceOffset");
        layer = glGetUniformLocation(p, "uSurfaceLayer");
        range = glGetUniformLocation(p, "uSurfaceRange");
        destroyed = glGetUniformLocation(p, "uSurfaceDestroyed");
        material_tint = glGetUniformLocation(p, "uSurfaceMaterialTint");
        damage = glGetUniformLocation(p, "uDamage");
        spent = glGetUniformLocation(p, "uSpent");
        rupture_ink = glGetUniformLocation(p, "uRuptureInk");
    }
};

struct GasUniforms {
    GLint cut = -1, scene_depth = -1, palette = -1, inverse_vp = -1, viewport = -1, range = -1;
    GLint threshold = -1, hot_only = -1, flame_time = -1, flame_opacity = -1, burn_intensity = -1;
    GLint flame_corners = -1, flame_open_faces = -1, mvp = -1, local_eye = -1, center = -1, size = -1;
    GLint exclude_center = -1, exclude_size = -1, cylinder_count = -1, cylinders = -1;
    GLint cylinder_heights = -1, polygon_count = -1, polygon = -1, temperature = -1, bounds = -1;
    GLint gradient = -1, displacement = -1, density = -1, clip_low = -1, clip_high = -1;
    GLint ray_steps = -1, fast_noise = -1;

    void resolve(GLuint p) {
        cut = glGetUniformLocation(p, "uCut");
        scene_depth = glGetUniformLocation(p, "uSceneDepth");
        palette = glGetUniformLocation(p, "uPalette");
        inverse_vp = glGetUniformLocation(p, "uInverseVP");
        viewport = glGetUniformLocation(p, "uViewport");
        range = glGetUniformLocation(p, "uRange");
        threshold = glGetUniformLocation(p, "uThreshold");
        hot_only = glGetUniformLocation(p, "uHotOnly");
        flame_time = glGetUniformLocation(p, "uFlameTime");
        flame_opacity = glGetUniformLocation(p, "uFlameOpacity");
        burn_intensity = glGetUniformLocation(p, "uBurnIntensity");
        flame_corners = glGetUniformLocation(p, "uFlameCorners");
        flame_open_faces = glGetUniformLocation(p, "uFlameOpenFaces");
        mvp = glGetUniformLocation(p, "uMVP");
        local_eye = glGetUniformLocation(p, "uLocalEye");
        center = glGetUniformLocation(p, "uCenter");
        size = glGetUniformLocation(p, "uSize");
        exclude_center = glGetUniformLocation(p, "uExcludeCenter");
        exclude_size = glGetUniformLocation(p, "uExcludeSize");
        cylinder_count = glGetUniformLocation(p, "uCylinderCount");
        cylinders = glGetUniformLocation(p, "uCylinders");
        cylinder_heights = glGetUniformLocation(p, "uCylinderHeights");
        polygon_count = glGetUniformLocation(p, "uPolygonCount");
        polygon = glGetUniformLocation(p, "uPolygon");
        temperature = glGetUniformLocation(p, "uTemperature");
        bounds = glGetUniformLocation(p, "uBounds");
        gradient = glGetUniformLocation(p, "uGradient");
        displacement = glGetUniformLocation(p, "uDisplacement");
        density = glGetUniformLocation(p, "uDensity");
        clip_low = glGetUniformLocation(p, "uClipLow");
        clip_high = glGetUniformLocation(p, "uClipHigh");
        ray_steps = glGetUniformLocation(p, "uRaySteps");
        fast_noise = glGetUniformLocation(p, "uFastNoise");
    }
};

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
    VolUniforms vu;
    SurfUniforms su;
    GasUniforms gu;
    const VisualGeometry* cached_gas_geometry = nullptr;
    std::unique_ptr<GasDisplayModel> gas_display;
    GasDisplaySmoother gas_smoother;
    const VisualFrame* cached_gas_frame = nullptr;
    double cached_gas_time = -1.0;
    GasDisplayState cached_raw_gas_display;
    bool cached_device = false;
    const VisualFrame* cached_sample_frame = nullptr;
    double cached_sample_time = -1;
    std::vector<std::array<float, 4>> padded_samples;
    // Persistent overlay meshes: rebuilt only when frame/flags change, never on camera orbit.
    Mesh cached_aperture_mesh;
    Mesh cached_rupture_mesh;
    const VisualFrame* cached_overlay_frame = nullptr;
    double cached_overlay_time = -1.0;
    bool cached_overlay_enclosure = false;
    bool cached_overlay_ports = false;
    bool cached_overlay_ruptures = false;
    std::size_t cached_overlay_channels = 0;
    std::size_t cached_overlay_pixels = 0;
    std::uint64_t cached_overlay_geometry_hash = 0;
    // Reusable per-frame scratch buffers (zero heap churn on orbit)
    std::vector<std::size_t> scratch_order;
    std::vector<const GasVisualRegion*> scratch_gas_order;
    std::vector<glm::vec4> scratch_holes;
    std::vector<glm::vec2> scratch_bounds;
    std::vector<glm::vec4> scratch_cyl_bounds;
    std::vector<float> scratch_cyl_heights;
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
    Mesh pouch_body;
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
    impl_->su.resolve(impl_->program);
    impl_->vu.resolve(impl_->volume_program);
    impl_->gu.resolve(impl_->gas_program);
    impl_->cube = make_cube();
    impl_->pouch_body = make_pouch_body();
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
        const std::size_t need = static_cast<std::size_t>(rows) * 1024;
        if (impl_->padded_samples.size() != need)
            impl_->padded_samples.assign(need, {0.f, 0.f, 0.f, 0.f});
        std::copy(state.samples.begin(), state.samples.end(), impl_->padded_samples.begin());
        glBindTexture(GL_TEXTURE_2D, impl_->sample_texture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1024, rows, GL_RGBA, GL_FLOAT, impl_->padded_samples.data());
#endif
    }
    impl_->cached_sample_frame=&state;
    impl_->cached_sample_time=state.time_s;
    const GLuint vp = impl_->volume_program;
    const auto& vu = impl_->vu;
    glUseProgram(vp);
    glActiveTexture(GL_TEXTURE0);
#ifndef __EMSCRIPTEN__
    glBindTexture(GL_TEXTURE_BUFFER, impl_->sample_texture);
#else
    glBindTexture(GL_TEXTURE_2D, impl_->sample_texture);
#endif
    glUniform1i(vu.samples, 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, impl_->palettes[settings.field_layer == FieldLayer::Temperature ? 0 : 1]);
    glUniform1i(vu.palette, 1);
    glUniform1i(vu.layer, static_cast<int>(settings.field_layer));
    glUniform2f(vu.range, settings.temperature_min_k, settings.temperature_max_k);
    glUniform1f(vu.opacity, std::clamp(settings.field_opacity, 0.f, 1.f));
    glUniform1f(vu.cut, std::clamp(settings.cutaway_fraction, 0.001f, 1.f));
    glUniform3fv(vu.destroyed, 1, glm::value_ptr(destroyed_color));
    glUniform1i(vu.material_damage, settings.show_damage);
    // Transparent, non-overlapping macro volumes: back-to-front compositing.
    auto& order = impl_->scratch_order;
    order.resize(scenario.cells.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return glm::length(to_glm(scenario.cells[a].position_m) - eye) >
               glm::length(to_glm(scenario.cells[b].position_m) - eye);
    });
    glDepthMask(GL_FALSE);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_FRONT);
    glBindVertexArray(impl_->cube.vao);
    auto& holes = impl_->scratch_holes;
    auto& bounds = impl_->scratch_bounds;
    for (auto index : order) {
        if (!geometry.hidden_planar_shells.empty() && geometry.hidden_planar_shells[index])
            continue;
        const auto& cell =
            geometry.solid_proxies.empty() ? scenario.cells[index] : geometry.solid_proxies[index];
        const auto material = geometry.solid_materials.empty() ? VisualMaterialKind::Unspecified
                                                               : geometry.solid_materials[index];
        if (material == VisualMaterialKind::Heater) continue; // dedicated visible apparatus pass
        const bool pad = material == VisualMaterialKind::Insulation || material == VisualMaterialKind::ThermalConductor;
        const bool enclosure = !pad && !cell.is_battery && cell.shell_contents_id.empty();
        const bool shell = !cell.shell_contents_id.empty();
        if (pad && !settings.show_pads)
            continue;
        if (enclosure && !settings.show_enclosure)
            continue;
        if (cell.is_battery && settings.battery_surface_opacity >= 0.85f && settings.cutaway_fraction > .999f)
            continue;
        glUniform1i(vu.cylinder, cell.shape == ShapeKind::Cylinder);
        glUniform1i(vu.cylindrical_grid, scenario.cells[index].shape == ShapeKind::Cylinder && bool(scenario.cells[index].control_volumes));
        const auto tint = material == VisualMaterialKind::Insulation ? glm::vec3{.65f, .32f, .12f}
                                                                     : glm::vec3{.92f, .92f, .89f};
        glUniform4f(vu.material_tint, tint.x, tint.y, tint.z, pad ? 1.f : 0.f);
        const auto layer = (shell || cell.is_battery) ? settings.field_layer : FieldLayer::Temperature;
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, impl_->palettes[layer == FieldLayer::Temperature ? 0 : 1]);
        glUniform1i(vu.layer, int(layer));
        glUniform1i(vu.material_damage, settings.show_damage && shell);
        glUniform1i(vu.plate_axis, cell.shell_contents_id.empty() ? -1 : cell.id.back() - 'x');
        glUniform1f(vu.opacity, pad         ? settings.pad_opacity
                                : enclosure ? settings.enclosure_opacity
                                            : settings.field_opacity);
        const bool thin_plate = shell || enclosure ||
            cell.thermal_divisions[0] == 1 || cell.thermal_divisions[1] == 1 || cell.thermal_divisions[2] == 1;
#ifdef __EMSCRIPTEN__
        glUniform1i(vu.volume_steps, thin_plate ? 4 : 12);
#else
        glUniform1i(vu.volume_steps, thin_plate ? 6 : 24);
#endif
        if (cell.shape == ShapeKind::Cylinder)
            glUniform3f(vu.dimensions, 2*cell.dimensions_m[0], 2*cell.dimensions_m[0], cell.dimensions_m[1]);
        else
            glUniform3f(vu.dimensions, cell.dimensions_m[0], cell.dimensions_m[1], cell.dimensions_m[2]);
        holes.clear();
        bounds.clear();
        int axis = 2;
        for (const auto& opening : geometry.case_openings)
            if (opening.wall == int(index)) {
                axis = opening.axis;
                const auto local = to_glm(opening.center) - to_glm(cell.position_m);
                holes.emplace_back(local, opening.circle ? float(opening.size[0] / 2) : -1.f);
                bounds.emplace_back(opening.size[0] / 2, opening.size[1] / 2);
            }
        if (holes.size() > 64)
            throw std::runtime_error("Visual shell exceeds 64 local apertures");
        glUniform1i(vu.hole_count, int(holes.size()));
        glUniform1i(vu.hole_axis, axis);
        if (!holes.empty()) {
            glUniform4fv(vu.holes, holes.size(), glm::value_ptr(holes[0]));
            glUniform2fv(vu.hole_bounds, bounds.size(), glm::value_ptr(bounds[0]));
        }
        const auto model = cell_transform(cell);
        const auto mvp = view_projection * model;
        const auto local_eye = glm::vec3(glm::inverse(model) * glm::vec4(eye, 1));
        glUniformMatrix4fv(vu.mvp, 1, GL_FALSE, glm::value_ptr(mvp));
        glUniform3fv(vu.local_eye, 1, glm::value_ptr(local_eye));
        glUniform3i(vu.grid, cell.thermal_divisions[0], cell.thermal_divisions[1],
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
        glUniform3fv(vu.first_center, 1, glm::value_ptr(first));
        glUniform3fv(vu.second_center, 1, glm::value_ptr(second));
        glUniform3fv(vu.last_center, 1, glm::value_ptr(last));
        glUniform3fv(vu.penultimate_center, 1, glm::value_ptr(penultimate));
        glUniform3fv(vu.first_cut, 1, glm::value_ptr(cut));
        glUniform3fv(vu.grid_spacing, 1, glm::value_ptr(spacing));
        glUniform1i(vu.offset, mesh.object_offsets[index]);
        glDrawElements(GL_TRIANGLES, impl_->cube.index_count, GL_UNSIGNED_INT, nullptr);
    }
    glDisable(GL_CULL_FACE);
    glActiveTexture(GL_TEXTURE0);
    glUseProgram(impl_->program);

    // Precompute per-battery top-cap (+Z) rupture opening fraction so top terminals stay visible
    // on all intact cells and only pop off on cells whose top cap actually ruptures.
    std::vector<float> battery_rupture(scenario.cells.size(), 0.0f);
    if (!state.process.channels.empty() || !state.process.fracture_pixels.empty()) {
        std::unordered_map<std::string, std::size_t> battery_index_by_id;
        battery_index_by_id.reserve(scenario.cells.size());
        for (std::size_t i = 0; i < scenario.cells.size(); ++i) {
            if (scenario.cells[i].is_battery)
                battery_index_by_id.emplace(scenario.cells[i].id, i);
        }
        auto record_top_shell_opening = [&](int shell_obj, float frac) {
            if (frac <= 0.0f || shell_obj < 0 || shell_obj >= int(scenario.cells.size()))
                return;
            const auto& sh = scenario.cells[shell_obj];
            // Only real casing shells (never internal battery pore channels).
            if (sh.is_battery || sh.shell_contents_id.empty())
                return;
            const bool is_top_cap =
                sh.control_volumes ||
                (sh.id.size() >= 2 && sh.id.compare(sh.id.size() - 2, 2, "+z") == 0);
            if (!is_top_cap)
                return;
            auto it = battery_index_by_id.find(sh.shell_contents_id);
            if (it != battery_index_by_id.end())
                battery_rupture[it->second] = std::max(battery_rupture[it->second], frac);
        };
        for (std::size_t k = 0; k < scenario.gas_channels.size() && k < state.process.channels.size(); ++k) {
            const auto& ch = scenario.gas_channels[k];
            if (ch.internal || ch.passage || !ch.rupture || ch.shell_object < 0 || ch.shell_thermal_volume < 0)
                continue;
            const auto& ap = state.process.channels[k];
            if (ap.effective_area_m2 > 0.0 && ap.opening_fraction > 0.0)
                record_top_shell_opening(ch.shell_object, static_cast<float>(ap.opening_fraction));
        }
        for (const auto& px : state.process.fracture_pixels) {
            const float f = static_cast<float>(px.opening_fraction);
            if (px.object >= 0 && f > 0.0f)
                record_top_shell_opening(px.object, f);
        }
    }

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
        const bool is_pouch = cell.is_battery && cell.shape == ShapeKind::Pouch;
        const Mesh& body_mesh = cell.shape == ShapeKind::Cylinder
                                    ? impl_->cylinder
                                    : (is_pouch ? impl_->pouch_body : impl_->cube);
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
            const auto surf_layer = cell.is_battery ? settings.field_layer : FieldLayer::Temperature;
            const float surf_val = surf_layer == FieldLayer::Temperature
                ? float((cell_state.temperature_k - settings.temperature_min_k) /
                        std::max(1.f, settings.temperature_max_k - settings.temperature_min_k))
                : float(cell_state.damage);
            const auto surface_color = field_rgb(surf_layer, surf_val, false);
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, impl_->palettes[surf_layer == FieldLayer::Temperature ? 0 : 1]);
            glActiveTexture(GL_TEXTURE0);
            // A readable macro silhouette, not another set of numerical
            // voxel surfaces. Back faces must not wash out the front face.
            glEnable(GL_CULL_FACE);
            glCullFace(GL_BACK);
            glDepthMask(pad ? GL_FALSE : GL_TRUE);
            const auto& su = impl_->su;
            glUniform1i(su.field_surface, 1);
            glUniform1i(su.cylindrical_grid, scenario.cells[index].shape == ShapeKind::Cylinder && bool(scenario.cells[index].control_volumes));
            glUniform1i(su.samples, 0);
            glUniform1i(su.palette, 1);
            glUniform3i(su.grid, cell.thermal_divisions[0], cell.thermal_divisions[1],
                        cell.thermal_divisions[2]);
            glUniform1i(su.offset, mesh.object_offsets[index]);
            glUniform1i(su.layer, int(surf_layer));
            glUniform2f(su.range, settings.temperature_min_k, settings.temperature_max_k);
            glUniform3fv(su.destroyed, 1, glm::value_ptr(destroyed_color));
            const auto tint = material == VisualMaterialKind::Insulation ? glm::vec3{.65f,.32f,.12f} : glm::vec3{.92f,.92f,.89f};
            glUniform4f(su.material_tint, tint.x, tint.y, tint.z, pad ? 1.f : 0.f);
            glUniform1f(su.damage, 0.f);
            glUniform1f(su.spent, 0.f);
            if (is_pouch) {
                float thin_m = 0.008f, wide_m = 0.08f, height_m = 0.12f;
                const glm::mat4 pframe = pouch_local_frame(cell, thin_m, wide_m, height_m);
                const glm::mat4 pbody = glm::scale(pframe, {thin_m * .998f, wide_m * .998f, height_m * .998f});
                impl_->draw(body_mesh, pbody, view_projection,
                            {to_glm_rgb(surface_color), settings.battery_surface_opacity},
                            eye, .24f, .42f);
                glUniform1i(su.field_surface, 0);
                // Heat-sealed metallic aluminum-polymer perimeter flange collar
                const float flange_t = std::clamp(thin_m * 0.11f, 0.0004f, 0.0022f);
                const glm::mat4 flange_m = glm::scale(pframe, {flange_t, wide_m * 1.015f, height_m * 1.01f});
                impl_->draw(impl_->cube, flange_m, view_projection,
                            {glm::vec3{0.66f, 0.70f, 0.75f}, 0.96f}, eye, .28f, .45f);
                // Dual top (+Z) metallic collector foil tabs: + Aluminum (left, red seal tape) & - Copper/Ni (right, dark seal tape)
                const float tab_w = std::clamp(wide_m * 0.18f, 0.003f, 0.032f);
                const float tab_h = std::clamp(height_m * 0.105f, 0.0035f, 0.018f);
                const float tab_t = std::clamp(thin_m * 0.08f, 0.0003f, 0.0014f);
                const float tab_y = wide_m * 0.24f;
                const float tape_h = tab_h * 0.28f;
                const float z_seam = height_m * 0.505f;
                // + tab seal tape (coral-red) & aluminum foil tab
                impl_->draw(impl_->cube,
                            glm::scale(glm::translate(pframe, {0.0f, -tab_y, z_seam + tape_h * 0.45f}),
                                       {tab_t * 1.7f, tab_w * 1.12f, tape_h}),
                            view_projection, {glm::vec3{0.86f, 0.24f, 0.24f}, 0.98f}, eye, .35f, .25f);
                impl_->draw(impl_->cube,
                            glm::scale(glm::translate(pframe, {0.0f, -tab_y, z_seam + tab_h * 0.55f}),
                                       {tab_t, tab_w, tab_h}),
                            view_projection, {glm::vec3{0.84f, 0.88f, 0.92f}, 0.98f}, eye, .32f, .55f);
                // - tab seal tape (dark charcoal) & copper/nickel foil tab
                impl_->draw(impl_->cube,
                            glm::scale(glm::translate(pframe, {0.0f, tab_y, z_seam + tape_h * 0.45f}),
                                       {tab_t * 1.7f, tab_w * 1.12f, tape_h}),
                            view_projection, {glm::vec3{0.18f, 0.21f, 0.26f}, 0.98f}, eye, .22f, .25f);
                impl_->draw(impl_->cube,
                            glm::scale(glm::translate(pframe, {0.0f, tab_y, z_seam + tab_h * 0.55f}),
                                       {tab_t, tab_w, tab_h}),
                            view_projection, {glm::vec3{0.82f, 0.54f, 0.34f}, 0.98f}, eye, .32f, .55f);
            } else {
                impl_->draw(body_mesh, cell_transform(cell, .998f), view_projection,
                            {to_glm_rgb(surface_color), pad ? settings.pad_opacity * .65f : settings.battery_surface_opacity},
                            eye, pad ? .65f : .22f, pad ? .12f : .35f);
                glUniform1i(su.field_surface, 0);
                // Visual-only cell terminals (zero impact on physics geometry).
                // Automatically pop off / char / step back on rupture or in Shell Damage view so
                // top-cap fracture ink and damage gradients remain 100% unobstructed.
                if (cell.is_battery && settings.battery_surface_opacity > 0.25f) {
                    const float rupt = battery_rupture[index];
                    const float dmg = std::clamp(static_cast<float>(cell_state.damage), 0.0f, 1.0f);
                    const float heat_char = std::clamp(
                        static_cast<float>((cell_state.temperature_k - 423.15) / 300.0), 0.0f, 1.0f);
                    const float scorch = std::max(dmg, heat_char * 0.75f);
                    const bool damage_view = settings.field_layer == FieldLayer::Degradation;

                    if (cell.shape == ShapeKind::Cylinder) {
                        // Pop off cylinder top button cap as soon as the vent/cap ruptures or degrades,
                        // and keep the surrounding top face open (no wide gasket/collar occluding +Z).
                        const bool cap_intact =
                            rupt < 0.02f && dmg < (damage_view ? 0.04f : 0.35f);
                        if (cap_intact) {
                            const float dia_m = static_cast<float>(cell.dimensions_m[0] * 2.0);
                            const float height_m = static_cast<float>(cell.dimensions_m[1]);
                            const auto& q = cell.orientation_xyzw;
                            glm::mat4 cframe = glm::translate(glm::mat4(1.0f), to_glm(cell.position_m));
                            cframe *= glm::toMat4(glm::normalize(glm::quat(
                                static_cast<float>(q[3]), static_cast<float>(q[0]),
                                static_cast<float>(q[1]), static_cast<float>(q[2]))));
                            const float z_top = height_m * 0.5f;
                            const float cap_h = std::clamp(height_m * 0.025f, 0.0012f, 0.0026f);
                            const glm::vec3 cap_col = glm::mix(
                                glm::vec3{0.84f, 0.87f, 0.91f}, glm::vec3{0.22f, 0.20f, 0.20f}, scorch);
                            const float cap_alpha = damage_view ? 0.55f : 0.96f;
                            // Compact positive (+) nickel-plated button cap only (leaves ~85% of top cap clear)
                            impl_->draw(impl_->cylinder,
                                        glm::scale(glm::translate(cframe, {0.0f, 0.0f, z_top + cap_h * 0.55f}),
                                                   {dia_m * 0.38f, dia_m * 0.38f, cap_h}),
                                        view_projection, {cap_col, cap_alpha}, eye, .32f, .60f);
                        }
                    } else if (cell.shape == ShapeKind::Prismatic) {
                        // Edge-only + / - terminal posts (NO full lid plate or central vent plate,
                        // so the central top surface & safety burst vent rupture remain 100% visible).
                        if (!(damage_view && (rupt > 0.02f || dmg > 0.25f))) {
                            float thin_m = 0.03f, wide_m = 0.14f, height_m = 0.10f;
                            const glm::mat4 bframe = pouch_local_frame(cell, thin_m, wide_m, height_m);
                            const float z_top = height_m * 0.5f;
                            const float collar_h = std::clamp(height_m * 0.014f, 0.0008f, 0.0024f);
                            const float post_h = std::clamp(height_m * 0.032f, 0.0018f, 0.0058f);
                            const float post_d = std::clamp(std::min(thin_m * 0.38f, wide_m * 0.11f), 0.0025f, 0.0145f);
                            const float post_y = wide_m * 0.34f;
                            const float alpha = damage_view ? 0.60f : 0.96f;
                            const glm::vec3 red_collar = glm::mix(
                                glm::vec3{0.84f, 0.24f, 0.24f}, glm::vec3{0.18f, 0.16f, 0.17f}, scorch);
                            const glm::vec3 dark_collar = glm::vec3{0.17f, 0.19f, 0.22f};
                            const glm::vec3 al_post = glm::mix(
                                glm::vec3{0.85f, 0.88f, 0.92f}, glm::vec3{0.24f, 0.22f, 0.22f}, scorch);
                            const glm::vec3 cu_post = glm::mix(
                                glm::vec3{0.82f, 0.56f, 0.36f}, glm::vec3{0.26f, 0.20f, 0.18f}, scorch);
                            // Positive (+) edge insulator & aluminum terminal post
                            impl_->draw(impl_->cube,
                                        glm::scale(glm::translate(bframe, {0.0f, -post_y, z_top + collar_h * 0.5f}),
                                                   {post_d * 1.32f, post_d * 1.32f, collar_h}),
                                        view_projection, {red_collar, alpha}, eye, .30f, .24f);
                            impl_->draw(impl_->cylinder,
                                        glm::scale(glm::translate(bframe, {0.0f, -post_y, z_top + post_h * 0.52f}),
                                                   {post_d, post_d, post_h}),
                                        view_projection, {al_post, alpha}, eye, .30f, .58f);
                            // Negative (-) edge insulator & copper-nickel terminal post
                            impl_->draw(impl_->cube,
                                        glm::scale(glm::translate(bframe, {0.0f, post_y, z_top + collar_h * 0.5f}),
                                                   {post_d * 1.32f, post_d * 1.32f, collar_h}),
                                        view_projection, {dark_collar, alpha}, eye, .22f, .24f);
                            impl_->draw(impl_->cylinder,
                                        glm::scale(glm::translate(bframe, {0.0f, post_y, z_top + post_h * 0.52f}),
                                                   {post_d, post_d, post_h}),
                                        view_projection, {cu_post, alpha}, eye, .30f, .56f);
                        }
                    }
                }
            }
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
            impl_->cached_gas_frame = nullptr;
            impl_->cached_gas_time = -1.0;
        }
        if (animation_time_s < 0 || impl_->cached_gas_frame != &state ||
            impl_->cached_gas_time != state.time_s) {
            impl_->cached_raw_gas_display = impl_->gas_display->sample(state, false);
            impl_->cached_gas_frame = &state;
            impl_->cached_gas_time = state.time_s;
        }
        const auto& raw_display = impl_->cached_raw_gas_display;
        const auto& display = animation_time_s >= 0
            ? impl_->gas_smoother.sample(raw_display, state.time_s, animation_time_s) : raw_display;
        const auto gp = impl_->gas_program;
        const auto& gu = impl_->gu;
        glUseProgram(gp);
        glUniform1f(gu.cut, 1);
#ifdef __EMSCRIPTEN__
        glUniform1i(gu.fast_noise, 1);
#else
        glUniform1i(gu.fast_noise, 0);
#endif
        glEnable(GL_CULL_FACE);
        glCullFace(GL_FRONT);
        glDisable(GL_DEPTH_TEST);
        // Detach sampled depth from the draw FBO to avoid a texture feedback
        // loop. Reattach before drawing depth-tested flow particles.
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, impl_->depth_buffer);
        glUniform1i(gu.scene_depth, 2);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, impl_->palettes[0]);
        glUniform1i(gu.palette, 1);
        const auto inverse_vp = glm::inverse(view_projection);
        glUniformMatrix4fv(gu.inverse_vp, 1, GL_FALSE, glm::value_ptr(inverse_vp));
        glUniform2f(gu.viewport, width, height);
        glUniform2f(gu.range, settings.temperature_min_k, settings.temperature_max_k);
        glUniform1f(gu.threshold, settings.temperature_min_k + settings.gas_threshold_k);
        glUniform1i(gu.hot_only, settings.hot_gas_only);
        glUniform1f(gu.flame_time, float(std::fmod(animation_time_s >= 0 ? animation_time_s : state.time_s, 4096.0)));
        auto& gas_order = impl_->scratch_gas_order;
        gas_order.clear();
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
        auto& cylinder_bounds = impl_->scratch_cyl_bounds;
        auto& cylinder_heights = impl_->scratch_cyl_heights;
        for (const auto* g : gas_order) {
            const auto& spatial = display.regions[std::size_t(g - geometry.gas.data())];
            const float temperature = spatial.temperature_k;
            const double power_density = spatial.combustion_power_density_w_m3;
            const bool burning = settings.show_combustion && settings.flame_opacity > 0 &&
                                 (spatial.combustion_power_w > 0 ||
                                  *std::max_element(spatial.flame_corners.begin(), spatial.flame_corners.end()) > 0);
            // Skip flame 3D noise completely on non-burning regions!
            glUniform1f(gu.flame_opacity, burning ? settings.flame_opacity : 0.f);
#ifdef __EMSCRIPTEN__
            glUniform1i(gu.ray_steps, burning ? 10 : 8);
#else
            glUniform1i(gu.ray_steps, 24);
#endif
            glUniform1f(gu.burn_intensity, float(power_density / (power_density + 1e6)));
            glUniform1fv(gu.flame_corners, 8, spatial.flame_corners.data());
            glUniform1i(gu.flame_open_faces, spatial.flame_open_faces);
            const auto model =
                glm::translate(glm::mat4(1), to_glm(g->center)) * glm::scale(glm::mat4(1), to_glm(g->size));
            const auto mvp = view_projection * model, inverse = glm::inverse(model);
            const auto local_eye = glm::vec3(inverse * glm::vec4(eye, 1));
            glUniformMatrix4fv(gu.mvp, 1, GL_FALSE, glm::value_ptr(mvp));
            glUniform3fv(gu.local_eye, 1, glm::value_ptr(local_eye));
            glUniform3f(gu.center, g->center.x, g->center.y, g->center.z);
            glUniform3f(gu.size, g->size.x, g->size.y, g->size.z);
            glUniform3f(gu.exclude_center, g->excluded_center.x, g->excluded_center.y,
                        g->excluded_center.z);
            glUniform3f(gu.exclude_size, g->excluded_size.x, g->excluded_size.y, g->excluded_size.z);
            if (g->excluded_cylinders.size() > 64)
                throw std::runtime_error("Visual gas region exceeds 64 cylinder exclusions");
            cylinder_bounds.clear();
            cylinder_heights.clear();
            const float gx0 = float(g->center.x - g->size.x * 0.5);
            const float gx1 = float(g->center.x + g->size.x * 0.5);
            const float gy0 = float(g->center.y - g->size.y * 0.5);
            const float gy1 = float(g->center.y + g->size.y * 0.5);
            const float gz0 = float(g->center.z - g->size.z * 0.5);
            const float gz1 = float(g->center.z + g->size.z * 0.5);
            for (const auto& c : g->excluded_cylinders) {
                const float r = float(c.radius_m);
                const float hz = float(c.height_m) * 0.5f;
                if (c.center.x + r < gx0 || c.center.x - r > gx1 ||
                    c.center.y + r < gy0 || c.center.y - r > gy1 ||
                    c.center.z + hz < gz0 || c.center.z - hz > gz1)
                    continue;
                cylinder_bounds.emplace_back(to_glm(c.center), r);
                cylinder_heights.push_back(c.height_m);
            }
            glUniform1i(gu.cylinder_count, static_cast<GLint>(cylinder_bounds.size()));
            if (!cylinder_bounds.empty()) {
                glUniform4fv(gu.cylinders, cylinder_bounds.size(), glm::value_ptr(cylinder_bounds[0]));
                glUniform1fv(gu.cylinder_heights, cylinder_heights.size(), cylinder_heights.data());
            }
            if (g->polygon.size() > 12)
                throw std::runtime_error("Visual gas polygon exceeds 12 sides");
            glUniform1i(gu.polygon_count, static_cast<GLint>(g->polygon.size()));
            if (!g->polygon.empty())
                glUniform2fv(gu.polygon, g->polygon.size(), g->polygon[0].data());
            glUniform1f(gu.temperature, temperature);
            glUniform2f(gu.bounds, spatial.minimum_k, spatial.maximum_k);
            glUniform3f(gu.gradient, spatial.temperature_gradient.x, spatial.temperature_gradient.y,
                        spatial.temperature_gradient.z);
            const auto displacement = settings.show_flux ? spatial.displacement : Vec3{};
            glUniform3f(gu.displacement, displacement.x, displacement.y, displacement.z);
            const float optical_length =
                std::max({float(g->size.x), float(g->size.y), float(g->size.z), .02f});
            const double initial_mass = scenario.gas_compartments[g->compartment].initial_mass_kg;
            const double mass = spatial.mass_kg;
            const float density =
                mass > 0 && initial_mass > 0 ? std::clamp(float(mass / initial_mass), .1f, 4.f) : 1.f;
            glUniform1f(gu.density,
                        settings.show_gas ? settings.gas_opacity * 30.f * density *
                            std::min(1.f, .04f / optical_length) : 0.f);
            if (settings.show_far_gas || !g->case_clipped) {
                glUniform3f(gu.clip_low, -.5f, -.5f, -.5f);
                glUniform3f(gu.clip_high, .5f, .5f, .5f);
                glDrawElements(GL_TRIANGLES, impl_->cube.index_count, GL_UNSIGNED_INT, nullptr);
            } else for (const auto& clip : g->case_clips) {
                glUniform3f(gu.clip_low, (clip.low[0]-g->center.x)/g->size.x,
                            (clip.low[1]-g->center.y)/g->size.y, (clip.low[2]-g->center.z)/g->size.z);
                glUniform3f(gu.clip_high, (clip.high[0]-g->center.x)/g->size.x,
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
    // Cache both overlay meshes across frames so camera orbiting does ZERO CPU work & ZERO GL allocs.
    if (profile) stage(1);
    std::uint64_t overlay_geom_hash = 14695981039346656037ULL;
    auto mix_hash = [&](std::uint64_t v) {
        overlay_geom_hash ^= v;
        overlay_geom_hash *= 1099511628211ULL;
    };
    mix_hash(geometry.case_openings.size());
    mix_hash(scenario.cells.size());
    mix_hash(scenario.gas_channels.size());
    for (const auto& h : geometry.case_openings) {
        mix_hash(static_cast<std::uint64_t>(h.axis + 16));
        mix_hash(static_cast<std::uint64_t>(h.sign + 16));
        mix_hash(h.circle ? 1ULL : 2ULL);
        mix_hash(static_cast<std::uint64_t>(std::llround(h.center.x * 1e6)));
        mix_hash(static_cast<std::uint64_t>(std::llround(h.center.y * 1e6)));
        mix_hash(static_cast<std::uint64_t>(std::llround(h.center.z * 1e6)));
        mix_hash(static_cast<std::uint64_t>(std::llround(h.size[0] * 1e6)));
        mix_hash(static_cast<std::uint64_t>(std::llround(h.size[1] * 1e6)));
        for (unsigned char ch : h.role) mix_hash(ch);
    }
    const bool rebuild_overlays =
        animation_time_s < 0 || impl_->cached_overlay_frame != &state ||
        impl_->cached_overlay_time != state.time_s ||
        impl_->cached_overlay_enclosure != settings.show_enclosure ||
        impl_->cached_overlay_ports != settings.show_ports ||
        impl_->cached_overlay_ruptures != settings.show_ruptures ||
        impl_->cached_overlay_channels != state.process.channels.size() ||
        impl_->cached_overlay_pixels != state.process.fracture_pixels.size() ||
        impl_->cached_overlay_geometry_hash != overlay_geom_hash;
    if (rebuild_overlays) {
        impl_->cached_aperture_mesh.destroy();
        impl_->cached_rupture_mesh.destroy();
        std::vector<Vertex> aperture_vertices;
        std::vector<unsigned int> aperture_indices;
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
                if (shell.control_volumes) continue;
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
        std::vector<std::vector<std::size_t>> open_channels(scenario.cells.size());
        std::vector<std::vector<std::size_t>> open_pixels(scenario.cells.size());
        if (settings.show_ruptures)
            for (std::size_t k = 0; k < state.process.fracture_pixels.size(); ++k) {
                const auto& p = state.process.fracture_pixels[k];
                if (p.object >= 0 && p.object < int(scenario.cells.size()) && p.opening_fraction > 0.)
                    open_pixels[p.object].push_back(k);
            }
        if (settings.show_ruptures)
            for (std::size_t k = 0; k < scenario.gas_channels.size() && k < state.process.channels.size(); ++k) {
                const auto& ch = scenario.gas_channels[k];
                if (ch.shell_object >= 0 && ch.shell_thermal_volume >= 0 &&
                    state.process.channels[k].opening_fraction > 0)
                    open_channels[ch.shell_object].push_back(k);
            }
        if (settings.show_ruptures)
            for (std::size_t object = 0; object < scenario.cells.size(); ++object) {
                const auto& shell = scenario.cells[object];
                if (shell.shell_contents_id.empty() ||
                    (open_channels[object].empty() && open_pixels[object].empty()))
                    continue;
                if (shell.control_volumes) {
                    append_curved_rupture<Vertex>(scenario, state, int(object), extent * .0006f,
                                                  open_pixels[object], rupture_vertices, rupture_indices);
                    continue;
                }
                const int axis = shell.id.back() - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
                if (axis < 0 || axis > 2) continue;
                std::vector<rupture_ink::Site> sites;
                glm::vec3 normal{}; glm::vec3 origin = to_glm(shell.position_m);
                for (const auto k : open_channels[object]) {
                    const auto& c = scenario.gas_channels[k];
                    const auto& aperture = state.process.channels[k];
                    if (c.shell_object != int(object) || c.shell_thermal_volume < 0 ||
                        aperture.effective_area_m2 <= 0)
                        continue;
                    const auto port = std::find_if(scenario.ports.begin(), scenario.ports.end(),
                                                   [&](const auto& p) { return p.id == c.port_id; });
                    if (port == scenario.ports.end()) continue;
                    normal = to_glm(port->normal);
                    origin[axis] = to_glm(port->centroid_m)[axis];
                    const auto& tile = mesh.volumes[mesh.object_offsets[object] + c.shell_thermal_volume];
                    const auto p = to_glm(tile.local_center_m), size = to_glm(tile.size_m);
                    const float fraction = std::clamp(float(aperture.opening_fraction), 0.f, 1.f);
                    sites.push_back({{p[u] + float(c.opening.valve_u_m) * (1 - fraction),
                                      p[v] + float(c.opening.valve_v_m) * (1 - fraction)},
                                     {size[u] / 2, size[v] / 2}, fraction});
                }
                if (sites.empty()) continue;
                sites = rupture_ink::prepare(sites);
                const rupture_ink::Sampler ink(sites);
                const glm::vec2 dimensions{shell.dimensions_m[u], shell.dimensions_m[v]};
                const auto base = static_cast<unsigned>(rupture_vertices.size());
#ifdef __EMSCRIPTEN__
                constexpr unsigned resolution = 24;
#else
                constexpr unsigned resolution = 48;
#endif
                for (unsigned y = 0; y <= resolution; ++y)
                    for (unsigned x = 0; x <= resolution; ++x) {
                        const auto uv = (glm::vec2(x, y) / float(resolution) - .5f) * dimensions;
                        auto p = origin; p[u] += uv.x; p[v] += uv.y;
                        const auto mapped = map_visual_shell_point(scenario, geometry, object, {p.x, p.y, p.z},
                            {normal.x, normal.y, normal.z}, extent * .0006f);
                        rupture_vertices.push_back({to_glm(mapped.position), to_glm(mapped.normal),
                            ink.sample(uv, dimensions)});
                    }
                for (unsigned y = 0; y < resolution; ++y)
                    for (unsigned x = 0; x < resolution; ++x) {
                        const unsigned i = base + y * (resolution + 1) + x;
                        for (unsigned index : {i, i + 1, i + resolution + 1, i + 1, i + resolution + 2, i + resolution + 1})
                            rupture_indices.push_back(index);
                    }
            }
        if (!aperture_indices.empty())
            impl_->cached_aperture_mesh.upload(aperture_vertices, aperture_indices, GL_LINES);
        if (!rupture_indices.empty())
            impl_->cached_rupture_mesh.upload(rupture_vertices, rupture_indices, GL_TRIANGLES);
        impl_->cached_overlay_frame = &state;
        impl_->cached_overlay_time = state.time_s;
        impl_->cached_overlay_enclosure = settings.show_enclosure;
        impl_->cached_overlay_ports = settings.show_ports;
        impl_->cached_overlay_ruptures = settings.show_ruptures;
        impl_->cached_overlay_channels = state.process.channels.size();
        impl_->cached_overlay_pixels = state.process.fracture_pixels.size();
        impl_->cached_overlay_geometry_hash = overlay_geom_hash;
    }
    if (impl_->cached_aperture_mesh.index_count > 0) {
        glLineWidth(1.0f);
        impl_->draw(impl_->cached_aperture_mesh, glm::mat4(1), view_projection, {.28f, .84f, 1.f, .45f}, eye, 1, 0);
    }
    if (profile) stage(2);
    if (impl_->cached_rupture_mesh.index_count > 0) {
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glUniform1i(impl_->su.rupture_ink, 1);
        impl_->draw(impl_->cached_rupture_mesh, glm::mat4(1), view_projection, {1.f, 1.f, 1.f, 1.f}, eye, 1, 0);
        glUniform1i(impl_->su.rupture_ink, 0);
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
    // Helper: rotation aligning +Z primitive (cylinder / cone) along arbitrary unit vector dir
    auto align_z_to = [&](const glm::vec3& dir) -> glm::mat4 {
        const glm::vec3 d = glm::normalize(dir);
        const glm::vec3 z{0.f, 0.f, 1.f};
        const float c = glm::dot(z, d);
        if (c > 0.9999f)
            return glm::mat4(1.f);
        if (c < -0.9999f)
            return glm::rotate(glm::mat4(1.f), pi, glm::vec3{0.f, 1.f, 0.f});
        return glm::rotate(glm::mat4(1.f), std::acos(std::clamp(c, -1.f, 1.f)), glm::normalize(glm::cross(z, d)));
    };

    // Role-colored enclosure port indicators (IN = teal inward arrow, OUT = amber outward arrow, PRV = crimson valve)
    if (settings.show_enclosure && !geometry.case_openings.empty()) {
        glUseProgram(impl_->program);
        glUniform1i(impl_->su.field_surface, 0);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        const float anim_t_ports = animation_time_s >= 0.0 ? float(animation_time_s) : 0.f;
        const bool flow_live =
            (settings.show_immersion_flow && settings.immersion_flow_l_min > 0.05f) ||
            (geometry.enclosure_flow.present && geometry.enclosure_flow.forced_active &&
             geometry.enclosure_flow.effective_flow_l_min > 0.05f);
        const float pulse = flow_live ? (0.80f + 0.20f * std::sin(anim_t_ports * 4.5f)) : 0.72f;
        for (const auto& hole : geometry.case_openings) {
            if (hole.role != "inlet" && hole.role != "outlet" && hole.role != "pressure_relief")
                continue;
            glm::vec3 outward{0.f, 0.f, 0.f};
            outward[hole.axis] = float(hole.sign);
            const glm::vec3 pos = to_glm(hole.center);
            const float port_r = std::max(0.004f, 0.5f * float(std::min(hole.size[0], hole.size[1])));
            const float collar_len = std::clamp(extent * 0.012f, 0.003f, 0.010f);
            if (hole.role == "pressure_relief") {
                const glm::vec3 col{0.92f, 0.26f, 0.28f};
                const glm::mat4 rot = align_z_to(outward);
                impl_->draw(impl_->cylinder,
                            glm::translate(glm::mat4(1), pos + outward * (0.5f * collar_len)) * rot *
                                glm::scale(glm::mat4(1), {port_r * 1.05f, port_r * 1.05f, collar_len}),
                            view_projection, {col, 0.65f}, eye, 1.15f, 0.25f);
                impl_->draw(impl_->sphere,
                            glm::translate(glm::mat4(1), pos + outward * (collar_len * 0.9f)) *
                                glm::scale(glm::mat4(1), glm::vec3(port_r * 0.45f)),
                            view_projection, {col * 1.15f, 0.85f}, eye, 1.3f, 0.30f);
                continue;
            }
            const bool is_inlet = (hole.role == "inlet");
            const glm::vec3 col = is_inlet ? glm::vec3{0.10f, 0.84f, 0.76f} : glm::vec3{0.98f, 0.62f, 0.16f};
            const glm::vec3 arrow_dir = is_inlet ? -outward : outward;
            const glm::mat4 rot_out = align_z_to(outward);
            const glm::mat4 rot_arr = align_z_to(arrow_dir);
            // Low-profile port flange collar flush on the enclosure wall
            const float slim_collar = collar_len * 0.70f;
            impl_->draw(impl_->cylinder,
                        glm::translate(glm::mat4(1), pos + outward * (0.45f * slim_collar)) * rot_out *
                            glm::scale(glm::mat4(1), {port_r * 1.04f, port_r * 1.04f, slim_collar}),
                        view_projection, {col, 0.50f * pulse}, eye, 1.15f, 0.25f);
            // Sleek compact directional marker just outside the port showing IN vs OUT
            const float arr_len = std::clamp(extent * 0.042f, 0.011f, 0.030f);
            const float shaft_r = std::clamp(port_r * 0.15f, 0.0012f, 0.0038f);
            const float head_len = arr_len * 0.44f;
            const glm::vec3 anchor = pos + outward * (slim_collar + arr_len * 0.72f);
            impl_->draw(impl_->cylinder,
                        glm::translate(glm::mat4(1), anchor - arrow_dir * (0.26f * arr_len)) * rot_arr *
                            glm::scale(glm::mat4(1), {shaft_r, shaft_r, arr_len * 0.62f}),
                        view_projection, {col, 0.62f * pulse}, eye, 1.20f, 0.25f);
            impl_->draw(impl_->cone,
                        glm::translate(glm::mat4(1), anchor + arrow_dir * (0.24f * arr_len)) * rot_arr *
                            glm::scale(glm::mat4(1), {shaft_r * 1.95f, shaft_r * 1.95f, head_len}),
                        view_projection, {col * 1.12f, 0.78f * pulse}, eye, 1.30f, 0.30f);
        }
    }

    // Animated 3D cavity medium bath & streamlines (supports both dielectric liquid & forced gas along real IN->OUT vector).
    const bool contract_visual_flow =
        geometry.enclosure_flow.present &&
        (geometry.enclosure_flow.is_liquid ||
         (geometry.enclosure_flow.forced_active && geometry.enclosure_flow.effective_flow_l_min > 0.05f));
    const bool show_flow_overlay = settings.show_immersion_flow || contract_visual_flow;
    if (show_flow_overlay && !scenario.cells.empty()) {
        const bool is_liquid =
            settings.show_immersion_flow ? settings.immersion_is_liquid : geometry.enclosure_flow.is_liquid;
        const float flow = settings.show_immersion_flow
                               ? std::max(0.f, settings.immersion_flow_l_min)
                               : (geometry.enclosure_flow.forced_active
                                      ? std::max(0.f, geometry.enclosure_flow.effective_flow_l_min)
                                      : 0.f);
        glm::vec3 raw_dir{1.f, 0.f, 0.f};
        if (geometry.enclosure_flow.present && geometry.enclosure_flow.has_flow_direction) {
            raw_dir = to_glm(geometry.enclosure_flow.flow_dir);
        } else if (settings.show_immersion_flow) {
            raw_dir = {settings.immersion_flow_dir[0], settings.immersion_flow_dir[1],
                       settings.immersion_flow_dir[2]};
        }
        const glm::vec3 fdir = glm::length(raw_dir) > 1e-4f ? glm::normalize(raw_dir) : glm::vec3{1.f, 0.f, 0.f};
        const glm::vec3 up_ref = std::abs(fdir.z) < 0.9f ? glm::vec3{0.f, 0.f, 1.f} : glm::vec3{0.f, 1.f, 0.f};
        const glm::vec3 t1 = glm::normalize(glm::cross(up_ref, fdir));
        const glm::vec3 t2 = glm::normalize(glm::cross(fdir, t1));

        struct FlowObstacle {
            bool is_cylinder = false;
            glm::vec3 center{0.f};
            glm::vec3 half{0.01f};
            float radius = 0.01f;
        };
        std::vector<FlowObstacle> obstacles;
        obstacles.reserve(scenario.cells.size());

        glm::vec3 b_lo(1e9f), b_hi(-1e9f);
        float p_lo = 1e9f, p_hi = -1e9f, u_lo = 1e9f, u_hi = -1e9f, v_lo = 1e9f, v_hi = -1e9f;
        float max_cell_half_u = 0.f, max_cell_half_v = 0.f;
        std::vector<float> u_centers, v_centers;
        for (const auto& c : scenario.cells) {
            const glm::vec3 p = to_glm(c.position_m);
            glm::vec3 half{0.02f, 0.02f, 0.04f};
            bool is_cyl = false;
            float rad = 0.01f;
            if (c.shape == ShapeKind::Cylinder && c.dimensions_m.size() >= 2) {
                is_cyl = true;
                rad = float(c.dimensions_m[0]);
                half = {rad, rad, float(0.5 * c.dimensions_m[1])};
            } else if (c.dimensions_m.size() >= 3) {
                half = {float(0.5 * c.dimensions_m[0]), float(0.5 * c.dimensions_m[1]), float(0.5 * c.dimensions_m[2])};
            }
            if (c.is_battery) {
                obstacles.push_back({is_cyl, p, half, rad});
                b_lo = glm::min(b_lo, p - half);
                b_hi = glm::max(b_hi, p + half);
                const float ext_f = std::abs(fdir.x) * half.x + std::abs(fdir.y) * half.y + std::abs(fdir.z) * half.z;
                const float ext_u = std::abs(t1.x) * half.x + std::abs(t1.y) * half.y + std::abs(t1.z) * half.z;
                const float ext_v = std::abs(t2.x) * half.x + std::abs(t2.y) * half.y + std::abs(t2.z) * half.z;
                max_cell_half_u = std::max(max_cell_half_u, ext_u);
                max_cell_half_v = std::max(max_cell_half_v, ext_v);
                const float pf = glm::dot(p, fdir);
                const float pu = glm::dot(p, t1);
                const float pv = glm::dot(p, t2);
                p_lo = std::min(p_lo, pf - ext_f);
                p_hi = std::max(p_hi, pf + ext_f);
                u_lo = std::min(u_lo, pu - ext_u);
                u_hi = std::max(u_hi, pu + ext_u);
                v_lo = std::min(v_lo, pv - ext_v);
                v_hi = std::max(v_hi, pv + ext_v);
                u_centers.push_back(pu);
                v_centers.push_back(pv);
            }
        }
        if (b_hi.x > b_lo.x && b_hi.y > b_lo.y && b_hi.z > b_lo.z) {
            const float span_z = std::max(0.03f, b_hi.z - b_lo.z);
            glm::vec3 bath_lo, bath_hi;
            if (geometry.enclosure_flow.has_interior_box) {
                const glm::vec3 ilo = to_glm(geometry.enclosure_flow.interior_low_m);
                const glm::vec3 ihi = to_glm(geometry.enclosure_flow.interior_high_m);
                const glm::vec3 ispan = glm::max(ihi - ilo, glm::vec3(0.004f));
                const glm::vec3 inset = glm::min(glm::vec3(0.0008f), ispan * 0.02f);
                bath_lo = ilo + inset;
                bath_hi = {ihi.x - inset.x, ihi.y - inset.y, ilo.z + ispan.z * (is_liquid ? 0.965f : 0.99f)};
            } else {
                const float pad_xy = std::max(0.012f, 0.03f * std::max(b_hi.x - b_lo.x, b_hi.y - b_lo.y));
                bath_lo = {b_lo.x - pad_xy, b_lo.y - pad_xy, b_lo.z};
                bath_hi = {b_hi.x + pad_xy, b_hi.y + pad_xy, b_lo.z + span_z * (is_liquid ? 0.965f : 0.99f)};
            }

            // Project interior cavity bounds onto (fdir, t1, t2) so streamlines stay strictly inside the case.
            auto box_axis_range = [](const glm::vec3& lo, const glm::vec3& hi, const glm::vec3& axis) {
                const glm::vec3 c = 0.5f * (lo + hi);
                const glm::vec3 h = 0.5f * (hi - lo);
                const float mid = glm::dot(c, axis);
                const float rad = std::abs(axis.x) * h.x + std::abs(axis.y) * h.y + std::abs(axis.z) * h.z;
                return std::pair<float, float>{mid - rad, mid + rad};
            };
            const auto [cav_f0, cav_f1] = box_axis_range(bath_lo, bath_hi, fdir);
            const auto [cav_u0, cav_u1] = box_axis_range(bath_lo, bath_hi, t1);
            const auto [cav_v0, cav_v1] = box_axis_range(bath_lo, bath_hi, t2);
            const float cav_span_f = std::max(0.02f, cav_f1 - cav_f0);
            const float cav_span_u = std::max(0.01f, cav_u1 - cav_u0);
            const float cav_span_v = std::max(0.01f, cav_v1 - cav_v0);
            const float wall_margin_f = std::min(0.0025f, cav_span_f * 0.025f);
            const float wall_margin_u = std::min(0.0035f, cav_span_u * 0.045f);
            const float wall_margin_v = std::min(0.0035f, cav_span_v * 0.045f);
            const float f0 = cav_f0 + wall_margin_f;
            const float f1 = cav_f1 - wall_margin_f;
            const float span_f = std::max(0.015f, f1 - f0);
            const float cell_clear = 0.0022f; // 2.2 mm guaranteed clearance outside every cell surface

            // Build explicit streamline channels:
            // 1) Guaranteed clear outer perimeter contour around the pack (left/right walls + top/bottom bypass)
            // 2) Open inter-cell channels only where a genuine clear gap exists between adjacent rows/columns.
            struct StreamLane {
                float u = 0.f;
                float v = 0.f;
                float hint_u = 0.f; // preferred pushout sign along t1 if touching a cell
                float hint_v = 0.f; // preferred pushout sign along t2 if touching a cell
                bool perimeter = true;
            };
            std::vector<StreamLane> lanes;

            auto safe_mid = [](float a, float b, float lo, float hi) {
                const float mn = std::min(lo, hi), mx = std::max(lo, hi);
                return std::clamp(0.5f * (a + b), mn, mx);
            };
            const float u_left = safe_mid(cav_u0, u_lo, cav_u0 + wall_margin_u, u_lo - cell_clear);
            const float u_right = safe_mid(u_hi, cav_u1, u_hi + cell_clear, cav_u1 - wall_margin_u);
            const float v_bot = safe_mid(cav_v0, v_lo, cav_v0 + wall_margin_v, v_lo - cell_clear);
            const float v_top = safe_mid(v_hi, cav_v1, v_hi + cell_clear, cav_v1 - wall_margin_v);
            const float v_safe0 = cav_v0 + wall_margin_v;
            const float v_safe1 = cav_v1 - wall_margin_v;
            const float u_safe0 = cav_u0 + wall_margin_u;
            const float u_safe1 = cav_u1 - wall_margin_u;

            // Side perimeter lanes (guaranteed outside the pack along -t1 and +t1)
            for (float frac : {0.22f, 0.50f, 0.78f}) {
                const float vv = v_safe0 + frac * (v_safe1 - v_safe0);
                lanes.push_back({u_left, vv, -1.f, 0.f, true});
                lanes.push_back({u_right, vv, +1.f, 0.f, true});
            }
            // Top & bottom outer contour lanes (when clear plenum exists above/below the pack)
            if (cav_v1 - v_hi > 0.004f) {
                for (float frac : {0.28f, 0.50f, 0.72f})
                    lanes.push_back({u_safe0 + frac * (u_safe1 - u_safe0), v_top, 0.f, +1.f, true});
            }
            if (v_lo - cav_v0 > 0.004f) {
                for (float frac : {0.32f, 0.68f})
                    lanes.push_back({u_safe0 + frac * (u_safe1 - u_safe0), v_bot, 0.f, -1.f, true});
            }

            // Inter-cell channels ONLY where there is an actual open gap between columns/rows
            std::sort(u_centers.begin(), u_centers.end());
            std::vector<float> unique_u;
            for (float val : u_centers)
                if (unique_u.empty() || std::abs(val - unique_u.back()) > 0.010f)
                    unique_u.push_back(val);
            const bool axial_z = std::abs(fdir.z) > 0.75f;
            std::vector<float> open_u_gaps;
            for (std::size_t i = 1; i < unique_u.size(); ++i) {
                const float clear_gap = (unique_u[i] - unique_u[i - 1]) - 2.f * max_cell_half_u;
                if (clear_gap >= 0.0022f)
                    open_u_gaps.push_back(0.5f * (unique_u[i - 1] + unique_u[i]));
            }
            if (!open_u_gaps.empty()) {
                const std::size_t step = std::max<std::size_t>(1, open_u_gaps.size() / 3);
                if (axial_z) {
                    std::sort(v_centers.begin(), v_centers.end());
                    std::vector<float> unique_v;
                    for (float val : v_centers)
                        if (unique_v.empty() || std::abs(val - unique_v.back()) > 0.010f)
                            unique_v.push_back(val);
                    for (std::size_t i = 0; i < open_u_gaps.size(); i += step) {
                        for (std::size_t j = 1; j < unique_v.size(); ++j) {
                            const float gap_v = (unique_v[j] - unique_v[j - 1]) - 2.f * max_cell_half_v;
                            if (gap_v >= 0.0022f)
                                lanes.push_back({open_u_gaps[i], 0.5f * (unique_v[j - 1] + unique_v[j]), 0.f, 0.f, false});
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < open_u_gaps.size(); i += step) {
                        lanes.push_back({open_u_gaps[i], v_safe0 + 0.35f * (v_safe1 - v_safe0), 0.f, 0.f, false});
                        lanes.push_back({open_u_gaps[i], v_safe0 + 0.65f * (v_safe1 - v_safe0), 0.f, 0.f, false});
                    }
                }
            }

            // Locate real IN and OUT port centroids so streamlines organically fan out in the inlet plenum
            // and converge in the outlet plenum (strictly outside the battery array bounds).
            glm::vec3 in_sum(0.f), out_sum(0.f);
            int in_cnt = 0, out_cnt = 0;
            for (const auto& h : geometry.case_openings) {
                if (h.role == "inlet") {
                    in_sum += to_glm(h.center);
                    ++in_cnt;
                } else if (h.role == "outlet") {
                    out_sum += to_glm(h.center);
                    ++out_cnt;
                }
            }
            const glm::vec3 cav_center = 0.5f * (bath_lo + bath_hi);
            const glm::vec3 in_center = in_cnt > 0 ? (in_sum / float(in_cnt)) : cav_center;
            const glm::vec3 out_center = out_cnt > 0 ? (out_sum / float(out_cnt)) : cav_center;
            const float in_u = std::clamp(glm::dot(in_center, t1), u_safe0, u_safe1);
            const float in_v = std::clamp(glm::dot(in_center, t2), v_safe0, v_safe1);
            const float out_u = std::clamp(glm::dot(out_center, t1), u_safe0, u_safe1);
            const float out_v = std::clamp(glm::dot(out_center, t2), v_safe0, v_safe1);

            // Spread/converge strictly inside the clear inlet/outlet plenums before hitting the battery faces
            const float s_pack_in = std::clamp((p_lo - cell_clear - f0) / span_f, 0.03f, 0.22f);
            const float s_pack_out = std::clamp((p_hi + cell_clear - f0) / span_f, 0.78f, 0.97f);

            // Exact surface-avoidance projector: guarantees zero streamline points ever enter any battery cell.
            const glm::vec3 clamp_lo = bath_lo + glm::vec3(0.0012f);
            const glm::vec3 clamp_hi = bath_hi - glm::vec3(0.0012f);
            auto avoid_cells = [&](glm::vec3 pt, float hint_u, float hint_v) -> glm::vec3 {
                const glm::vec3 pref = t1 * hint_u + t2 * hint_v;
                for (int iter = 0; iter < 2; ++iter) {
                    for (const auto& ob : obstacles) {
                        if (ob.is_cylinder) {
                            if (pt.z < ob.center.z - ob.half.z - cell_clear ||
                                pt.z > ob.center.z + ob.half.z + cell_clear)
                                continue;
                            const float min_r = ob.radius + cell_clear;
                            glm::vec2 d{pt.x - ob.center.x, pt.y - ob.center.y};
                            const float dist = glm::length(d);
                            if (dist < min_r) {
                                // Check whether pushing axially in Z (over/under cap) is shorter than radial push
                                const float dz_top = (ob.center.z + ob.half.z + cell_clear) - pt.z;
                                const float dz_bot = pt.z - (ob.center.z - ob.half.z - cell_clear);
                                const float dz_min = std::min(dz_top, dz_bot);
                                if (dz_min < (min_r - dist) && dz_min < 0.006f) {
                                    pt.z = (dz_top < dz_bot) ? (ob.center.z + ob.half.z + cell_clear)
                                                             : (ob.center.z - ob.half.z - cell_clear);
                                } else {
                                    glm::vec2 dir = dist > 1e-4f
                                                        ? (d / dist)
                                                        : (glm::length(glm::vec2(pref.x, pref.y)) > 1e-4f
                                                               ? glm::normalize(glm::vec2(pref.x, pref.y))
                                                               : glm::vec2(t1.x, t1.y));
                                    pt.x = ob.center.x + dir.x * min_r;
                                    pt.y = ob.center.y + dir.y * min_r;
                                }
                            }
                        } else {
                            const glm::vec3 ex = ob.half + glm::vec3(cell_clear);
                            const glm::vec3 d = pt - ob.center;
                            const glm::vec3 pen = ex - glm::abs(d);
                            if (pen.x > 0.f && pen.y > 0.f && pen.z > 0.f) {
                                if (pen.x <= pen.y && pen.x <= pen.z)
                                    pt.x = ob.center.x + (d.x >= 0.f ? ex.x : -ex.x);
                                else if (pen.y <= pen.x && pen.y <= pen.z)
                                    pt.y = ob.center.y + (d.y >= 0.f ? ex.y : -ex.y);
                                else
                                    pt.z = ob.center.z + (d.z >= 0.f ? ex.z : -ex.z);
                            }
                        }
                    }
                }
                return glm::clamp(pt, clamp_lo, clamp_hi);
            };

            const auto tint_arr = settings.show_immersion_flow ? settings.immersion_tint_rgb
                                                               : geometry.enclosure_flow.tint_rgb;
            const glm::vec3 tint{tint_arr[0], tint_arr[1], tint_arr[2]};
            const float anim_t = animation_time_s >= 0.0 ? float(animation_time_s) : 0.f;
            const float flow_norm = is_liquid ? std::min(flow, 30.f) : std::min(flow / 15.f, 30.f);
            const float speed = flow > 0.05f ? (0.14f + 0.042f * flow_norm) : 0.f;
            const float t_span = std::max(1.f, settings.temperature_max_k - settings.temperature_min_k);
            const float in_k = settings.show_immersion_flow ? settings.immersion_inlet_k
                                                            : geometry.enclosure_flow.inlet_temperature_k;
            const float out_k = settings.show_immersion_flow ? settings.immersion_outlet_k : (in_k + 2.5f);

            auto fluid_color_at = [&](float u) -> glm::vec3 {
                const float tk = in_k + u * (out_k - in_k);
                const float norm = std::clamp((tk - settings.temperature_min_k) / t_span, 0.f, 1.f);
                const auto thermal = to_glm_rgb(field_rgb(FieldLayer::Temperature, norm, false));
                const float heat_mix = std::clamp((tk - 303.15f) / 30.f, 0.15f, 0.80f);
                return glm::mix(tint, thermal, heat_mix);
            };

            glUseProgram(impl_->program);
            glUniform1i(impl_->su.field_surface, 0);
            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_FALSE);

            // Translucent dielectric liquid bath fill fitted strictly to the enclosure interior cavity
            if (is_liquid) {
                const glm::vec3 bath_center = 0.5f * (bath_lo + bath_hi);
                const glm::vec3 bath_size = glm::max(bath_hi - bath_lo, glm::vec3(0.002f));
                impl_->draw(impl_->cube,
                            glm::scale(glm::translate(glm::mat4(1), bath_center), bath_size),
                            view_projection, {fluid_color_at(0.35f), 0.085f}, eye, 0.65f, 0.30f);
            }

            // Organic curved streamlines routed around the pack outer contour and clear open channels,
            // with exact surface avoidance so no streamline ever passes through a battery cell.
            if (flow > 0.05f) {
                auto smoothstep = [](float e0, float e1, float x) {
                    const float t = std::clamp((x - e0) / std::max(1e-5f, e1 - e0), 0.f, 1.f);
                    return t * t * (3.f - 2.f * t);
                };
                const float r_base = std::clamp(extent * 0.00130f, 0.00060f, 0.00165f);
                const float r_guide = r_base * 0.44f;
                const float meander_amp = std::clamp(std::min(cav_span_u, cav_span_v) * 0.010f, 0.0004f, 0.0018f);
                const float base_alpha = is_liquid ? 0.56f : 0.40f;
                const float guide_alpha = is_liquid ? 0.11f : 0.075f;
                const int guide_segs = 14;
                const int pulses_per_line = 3;
                const float pulse_span = 0.130f;

                auto draw_seg = [&](const glm::vec3& a, const glm::vec3& b, float rad, const glm::vec3& col,
                                    float alpha) {
                    const glm::vec3 d = b - a;
                    const float len = glm::length(d);
                    if (len < 1e-5f || alpha < 0.02f) return;
                    const glm::mat4 m = glm::translate(glm::mat4(1), 0.5f * (a + b)) * align_z_to(d / len) *
                                        glm::scale(glm::mat4(1), {rad, rad, len});
                    impl_->draw(impl_->cylinder, m, view_projection, {col, alpha}, eye, 1.15f, 0.20f);
                };

                for (std::size_t li = 0; li < lanes.size(); ++li) {
                    const auto& lane = lanes[li];
                    const float wave_phase = 1.618f * float(li);
                    auto eval_pt = [&](float s) -> glm::vec3 {
                        s = std::clamp(s, 0.f, 1.f);
                        const float w_in = smoothstep(0.0f, s_pack_in, s);
                        const float w_out = smoothstep(s_pack_out, 1.0f, s);
                        const float mid_env = w_in * (1.f - w_out);
                        const float u_base = in_u + (lane.u - in_u) * w_in;
                        const float u_end = u_base + (out_u - u_base) * w_out;
                        const float v_base = in_v + (lane.v - in_v) * w_in;
                        const float v_end = v_base + (out_v - v_base) * w_out;
                        const float wave_u = std::sin(s * 12.56637f + wave_phase) * meander_amp * mid_env;
                        const float wave_v = std::cos(s * 9.42478f + wave_phase) * (meander_amp * 0.6f) * mid_env;
                        const glm::vec3 raw = fdir * (f0 + s * span_f) + t1 * (u_end + wave_u) + t2 * (v_end + wave_v);
                        return avoid_cells(raw, lane.hint_u, lane.hint_v);
                    };

                    // 1) Subtle continuous curved guide filament
                    for (int gs = 0; gs < guide_segs; ++gs) {
                        const float s0 = float(gs) / float(guide_segs);
                        const float s1 = float(gs + 1) / float(guide_segs);
                        const float sm = 0.5f * (s0 + s1);
                        const float edge = smoothstep(0.0f, 0.10f, sm) * (1.f - smoothstep(0.90f, 1.0f, sm));
                        draw_seg(eval_pt(s0), eval_pt(s1), r_guide, fluid_color_at(sm), guide_alpha * edge);
                    }

                    // 2) Slim tapered luminous tracer streaks gliding smoothly around the cells
                    const float phase_bias = std::fmod(0.6180339f * float(li), 1.0f);
                    for (int k = 0; k < pulses_per_line; ++k) {
                        float s_head =
                            std::fmod(float(k) / float(pulses_per_line) + phase_bias + anim_t * speed, 1.0f);
                        if (s_head < 0.f) s_head += 1.f;
                        const float fade = smoothstep(0.02f, 0.14f, s_head) * (1.f - smoothstep(0.86f, 0.99f, s_head));
                        const float alpha = base_alpha * fade;
                        if (alpha < 0.03f) continue;

                        const float s_t0 = std::max(0.f, s_head - pulse_span);
                        const float s_t1 = std::max(0.f, s_head - pulse_span * 0.45f);
                        const glm::vec3 p0 = eval_pt(s_t0);
                        const glm::vec3 p1 = eval_pt(s_t1);
                        const glm::vec3 p2 = eval_pt(s_head);
                        const glm::vec3 col = fluid_color_at(s_head);

                        draw_seg(p0, p1, r_base * 0.62f, col, alpha * 0.35f);
                        draw_seg(p1, p2, r_base * 1.00f, col * 1.06f, alpha * 0.78f);

                        const glm::vec3 tip_dir = p2 - p1;
                        const float tip_len_ref = glm::length(tip_dir);
                        if (tip_len_ref > 1e-5f) {
                            const glm::vec3 td = tip_dir / tip_len_ref;
                            const float nose_len = std::clamp(span_f * 0.030f, 0.0040f, 0.011f);
                            const glm::mat4 nose_m =
                                glm::translate(glm::mat4(1), p2 + td * (0.45f * nose_len)) * align_z_to(td) *
                                glm::scale(glm::mat4(1), {r_base * 1.65f, r_base * 1.65f, nose_len});
                            impl_->draw(impl_->cone, nose_m, view_projection, {col * 1.15f, alpha}, eye, 1.25f, 0.25f);
                        }
                    }
                }
            }
        }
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

void SceneRenderer::destroy() {
    if (!impl_)
        return;
    impl_->cached_aperture_mesh.destroy();
    impl_->cached_rupture_mesh.destroy();
    impl_->cached_overlay_frame = nullptr;
    impl_->cached_gas_frame = nullptr;
    impl_->gpu_colors.reset();
    impl_->cached_mesh = nullptr;
    impl_->cached_volume_count = 0;
    impl_->cached_cutaway = -1;
    impl_->cube.destroy();
    impl_->pouch_body.destroy();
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
