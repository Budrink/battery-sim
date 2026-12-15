// Layer 3 (Discretization & Topology): ThermalMesh build orchestrator.
// Delegates discretization stages to focused units:
//   - mesh_geometry.cpp             (transforms, face patches, barriers)
//   - mesh_solids.cpp               (control volumes & internal links)
//   - mesh_gas_validation.cpp       (gas model, channels, gas-solid patches, outlets)
//   - mesh_interfaces_boundaries.cpp (inter-object contacts & ambient boundaries)

#include "thermal_mesh_internal.hpp"
#include "battery_native/model/validation.hpp"

namespace battery {
namespace {

using namespace thermal_detail;

void classify_and_validate_links(ThermalMesh& m) {
    for (auto& e : m.links) {
        if (e.b < 0)
            e.region = ThermalLinkRegion::Boundary;
        else if (m.volumes[e.a].object != m.volumes[e.b].object)
            e.region = ThermalLinkRegion::MaterialContact;
        else {
            const bool a = m.volumes[e.a].region == ThermalRegion::Core,
                       b = m.volumes[e.b].region == ThermalRegion::Core;
            e.region = a && b   ? ThermalLinkRegion::CoreCore
                       : a != b ? ThermalLinkRegion::CoreShell
                                : ThermalLinkRegion::ShellShell;
        }
    }
    for (const auto& e : m.links) {
        const auto& l = e.law;
        if (e.geometry_axis < 0 || e.geometry_axis > 2)
            throw std::runtime_error("Invalid geometry direction");
        for (const auto& r : {l.endpoint_a, l.endpoint_b}) {
            positive(r.reference_temperature_k, "structural reference temperature");
            positive(r.temperature_scale_k, "structural temperature scale");
            for (const auto v : {r.linear, r.quadratic, r.damage, r.temperature_contrast, r.damage_contrast})
                for (double x : {v.x, v.y, v.z})
                    if (!std::isfinite(x))
                        throw std::runtime_error("Non-finite structural response");
        }
        if (!std::isfinite(l.geometry_reference_logit) ||
            !std::isfinite(l.destroyed_geometry_reference_logit) ||
            !std::isfinite(l.interface_damage_log_response))
            throw std::runtime_error("Non-finite structural reference");
        if ((l.kind == TransitionKind::StateGeometry || l.kind == TransitionKind::DirectedGeometry) &&
            (l.relaxation_time_s != 0 || l.damage_l_shift_m != 0 || l.damage_conductance_factor_at_one != 1 ||
             l.destroyed_l_m < l.destroyed_l0_m))
            throw std::runtime_error(
                "State geometry requires instantaneous response and its explicit damage/destroyed branch");
        positive(l.activation_width_m, "activation width");
        positive(l.transition_width_k, "transition width");
        positive(l.damage_temperature_scale_k, "damage scale");
        positive(l.damage_conductance_factor_at_one, "damage conductance factor");
        if (!std::isfinite(l.endpoint_damage_weight) || l.endpoint_damage_weight < 0 ||
            l.endpoint_damage_weight > 1)
            throw std::runtime_error("endpoint_damage_weight must be in [0,1]");
        for (double x :
             {l.background_conductance_w_per_k, l.active_conductance_w_per_k,
              l.destroyed_background_conductance_w_per_k, l.destroyed_active_conductance_w_per_k, l.l0_m,
              l.l_low_m, l.l_high_m, l.destroyed_l0_m, l.destroyed_l_m, l.hysteresis_k, l.relaxation_time_s,
              l.damage_rate_at_onset_per_s, e.series_resistance_k_per_w, e.initial.l_m})
            if (!std::isfinite(x) || x < 0)
                throw std::runtime_error("Invalid local conductivity law");
        if (!std::isfinite(l.damage_l_shift_m) || !std::isfinite(l.transition_temperature_k) ||
            !std::isfinite(l.damage_onset_k) || !std::isfinite(e.initial.damage) || e.initial.damage < 0 ||
            e.initial.damage > 1 || !std::isfinite(l.destruction_damage) || l.destruction_damage <= 0 ||
            l.destruction_damage > 1)
            throw std::runtime_error("Invalid local damage law");
    }
}

void build_adjacency_csr(ThermalMesh& m) {
    m.adjacency_offsets.assign(m.volumes.size() + 1, 0);
    for (const auto& e : m.links) {
        ++m.adjacency_offsets[e.a + 1];
        if (e.b >= 0)
            ++m.adjacency_offsets[e.b + 1];
    }
    for (std::size_t i = 1; i < m.adjacency_offsets.size(); ++i)
        m.adjacency_offsets[i] += m.adjacency_offsets[i - 1];
    m.adjacency_links.resize(m.adjacency_offsets.back());
    auto cursor = m.adjacency_offsets;
    for (int j = 0; j < static_cast<int>(m.links.size()); ++j) {
        const auto& e = m.links[j];
        m.adjacency_links[cursor[e.a]++] = j;
        if (e.b >= 0)
            m.adjacency_links[cursor[e.b]++] = j;
    }
}

void validate_primary_failures(const Scenario& s, const ThermalMesh& m) {
    for (const auto& event : s.primary_failures) {
        if (event.cell_index >= s.cells.size() || event.thermal_volume < -1 ||
            event.thermal_volume >=
                m.object_offsets[event.cell_index + 1] - m.object_offsets[event.cell_index] ||
            !std::isfinite(event.time_s) || event.time_s < 0)
            throw std::runtime_error("Invalid primary failure");
        if (!s.cells[event.cell_index].is_battery)
            throw std::runtime_error("Cannot ignite a passive material");
        if (s.cells[event.cell_index].conversion.enabled)
            throw std::runtime_error("Conversion is activated by its material length; use initial heating, "
                                     "not prescribed ignition");
    }
}

} // namespace

ThermalMesh build_thermal_mesh(const Scenario& s) {
    if (s.cells.empty())
        throw std::runtime_error("Empty thermal domain");
    positive(s.settings.max_dt_s, "max_dt_s");
    positive(s.settings.duration_s, "duration_s");
    positive(s.settings.output_interval_s, "output_interval_s");
    positive(s.settings.stability_factor, "stability_factor");
    if (!std::isfinite(s.settings.step_interval_s) || s.settings.step_interval_s < 0)
        throw std::runtime_error("Invalid outer step interval");
    if (s.settings.stability_factor > 0.5)
        throw std::runtime_error("stability_factor must be <= 0.5");

    validate_material_models(s);

    ThermalMesh m;
    build_solid_volumes_and_links(s, m);

    PortMap ports;
    for (const auto& p : s.ports)
        ports.emplace(p.id, &p);

    validate_and_bind_gas_domain(s, m, ports);
    build_interfaces_and_boundaries(s, m, ports);
    classify_and_validate_links(m);
    build_adjacency_csr(m);
    validate_primary_failures(s, m);
    return m;
}

} // namespace battery
