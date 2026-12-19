// Layer 3 (Discretization & Topology): Gas continuum validation, gas-solid
// thermal patch generation, aperture links, and energy-outlet port checks.

#include "thermal_mesh_internal.hpp"
#include "battery_native/gas/mixing/gas_thermal_contact.hpp"
#include <cstdint>

namespace battery::thermal_detail {
namespace {
bool same_vec3(const Vec3& a, const Vec3& b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}
bool same_table(const ScalarTable& a, const ScalarTable& b) {
    if (a.count != b.count)
        return false;
    for (int i = 0; i < a.count; ++i)
        if (a.temperature_k[i] != b.temperature_k[i] || a.value[i] != b.value[i])
            return false;
    return true;
}
bool same_surface_connectivity(const SurfaceConnectivity& a, const SurfaceConnectivity& b) {
    return a.reference_temperature_k == b.reference_temperature_k &&
           a.temperature_scale_k == b.temperature_scale_k && same_vec3(a.linear, b.linear) &&
           same_vec3(a.quadratic, b.quadratic) && same_vec3(a.damage, b.damage) &&
           same_vec3(a.temperature_contrast, b.temperature_contrast) &&
           same_vec3(a.damage_contrast, b.damage_contrast) &&
           same_table(a.temperature_log_response, b.temperature_log_response);
}
bool patches_coalescable(const GasThermalPatch& a, const GasThermalPatch& b) {
    if (a.channel >= 0 || b.channel >= 0 || a.volume != b.volume || a.compartment != b.compartment ||
        a.geometry_axis != b.geometry_axis || a.has_heat_exchange != b.has_heat_exchange ||
        a.gas_radiation_emissivity != b.gas_radiation_emissivity ||
        !same_vec3(a.solid_outward_normal, b.solid_outward_normal))
        return false;
    if (a.has_heat_exchange)
        return a.linear_heat_transfer_w_per_m2_k == b.linear_heat_transfer_w_per_m2_k &&
               a.quartic_heat_transfer_w_per_m2_k4 == b.quartic_heat_transfer_w_per_m2_k4;
    const auto& la = a.law;
    const auto& lb = b.law;
    return la.kind == lb.kind &&
           (la.radiation_coefficient_w_per_k4 > 0.) == (lb.radiation_coefficient_w_per_k4 > 0.) &&
           la.radiation_temperature_limit_k == lb.radiation_temperature_limit_k &&
           la.geometry_reference_logit == lb.geometry_reference_logit &&
           la.destroyed_geometry_reference_logit == lb.destroyed_geometry_reference_logit &&
           la.destruction_damage == lb.destruction_damage &&
           la.endpoint_damage_weight == lb.endpoint_damage_weight &&
           la.interface_damage_log_response == lb.interface_damage_log_response &&
           la.damage_onset_k == lb.damage_onset_k &&
           la.damage_rate_at_onset_per_s == lb.damage_rate_at_onset_per_s &&
           la.damage_temperature_scale_k == lb.damage_temperature_scale_k &&
           same_surface_connectivity(la.endpoint_a, lb.endpoint_a) &&
           same_surface_connectivity(la.endpoint_b, lb.endpoint_b);
}
// Coalesce duplicate CSG fragment contacts that share the exact same gas node,
// solid volume, outward normal, axis and intensive law. Extensive conductances
// and surface areas add linearly, so gas_contact_conductance is identical at
// every temperature and damage state while eliminating redundant GPU work.
void coalesce_gas_patches(std::vector<GasThermalPatch>& patches) {
    if (patches.size() < 2)
        return;
    std::vector<GasThermalPatch> merged;
    merged.reserve(patches.size());
    std::vector<bool> folded;
    folded.reserve(patches.size());
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> buckets;
    buckets.reserve(patches.size());
    for (const auto& patch : patches) {
        if (patch.channel >= 0) {
            merged.push_back(patch);
            folded.push_back(false);
            continue;
        }
        const auto key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(patch.compartment)) << 32) |
                         static_cast<std::uint32_t>(patch.volume);
        auto& candidates = buckets[key];
        std::size_t hit = merged.size();
        for (std::size_t idx : candidates)
            if (patches_coalescable(merged[idx], patch)) {
                hit = idx;
                break;
            }
        if (hit == merged.size()) {
            candidates.push_back(merged.size());
            merged.push_back(patch);
            folded.push_back(false);
            continue;
        }
        auto& dst = merged[hit];
        if (!dst.has_heat_exchange) {
            if (!folded[hit]) {
                dst.law.background_conductance_w_per_k *= dst.geometry_weight;
                dst.law.active_conductance_w_per_k *= dst.geometry_weight;
                dst.law.destroyed_background_conductance_w_per_k *= dst.geometry_weight;
                dst.law.destroyed_active_conductance_w_per_k *= dst.geometry_weight;
                dst.law.radiation_coefficient_w_per_k4 *= dst.geometry_weight;
                dst.geometry_weight = 1.;
                folded[hit] = true;
            }
            dst.law.background_conductance_w_per_k +=
                patch.law.background_conductance_w_per_k * patch.geometry_weight;
            dst.law.active_conductance_w_per_k +=
                patch.law.active_conductance_w_per_k * patch.geometry_weight;
            dst.law.destroyed_background_conductance_w_per_k +=
                patch.law.destroyed_background_conductance_w_per_k * patch.geometry_weight;
            dst.law.destroyed_active_conductance_w_per_k +=
                patch.law.destroyed_active_conductance_w_per_k * patch.geometry_weight;
            dst.law.radiation_coefficient_w_per_k4 +=
                patch.law.radiation_coefficient_w_per_k4 * patch.geometry_weight;
        }
        dst.surface_area_m2 += patch.surface_area_m2;
        dst.conductance_w_per_k += patch.conductance_w_per_k;
    }
    patches = std::move(merged);
}
} // namespace

void validate_and_bind_gas_domain(const Scenario& s, ThermalMesh& m, const PortMap& ports) {
    if (!s.gas_compartments.empty()) {
        const auto& g = s.gas_model;
        if (!std::isfinite(g.shell_pressure_average_s) || g.shell_pressure_average_s < 0.)
            throw std::runtime_error("Invalid shell pressure averaging time");
        positive(g.local_exchange_interval_s, "local gas exchange interval");
        if (g.cuda_batched_transport && !g.cuda_kawasaki_transport)
            throw std::runtime_error("Batched gas requires the CUDA mixture adapter");
        if (!std::isfinite(g.batch_pressure_fraction) || g.batch_pressure_fraction <= 0 ||
            g.batch_pressure_fraction > .25 || !std::isfinite(g.batch_mean_threshold) ||
            g.batch_mean_threshold < 0 || g.batch_mean_threshold > 32)
            throw std::runtime_error("Invalid gas batch controls");
        if ((g.averaged_network_transport && !g.cuda_network_transport) ||
            g.averaged_pressure_iterations < 4 ||
            g.averaged_pressure_iterations > GasModel::maximum_pressure_iterations ||
            g.averaged_payload_iterations < 4 || g.averaged_payload_iterations > 128 ||
            (g.implicit_network_mixing && !g.averaged_network_transport))
            throw std::runtime_error("Invalid averaged CUDA network controls");
        if (g.deterministic_sweeps_per_step < 1 || g.deterministic_sweeps_per_step > 8)
            throw std::runtime_error(
                "Deterministic gas transport allows one to eight sweeps per thermal step");
        if (!std::isfinite(g.deterministic_pressure_fraction) || g.deterministic_pressure_fraction <= 0 ||
            g.deterministic_pressure_fraction > 1)
            throw std::runtime_error("Invalid deterministic gas pressure budget");
        if (!std::isfinite(g.network_pressure_fraction) || g.network_pressure_fraction <= 0 ||
            g.network_pressure_fraction > 1)
            throw std::runtime_error("Network gas pressure fraction must be in (0, 1]");
        positive(g.implicit_temperature_tolerance_k, "implicit gas temperature tolerance");
        positive(g.implicit_tracer_relative_tolerance, "implicit gas tracer tolerance");
        if (g.implicit_local_transport && !g.cpu_local_transport)
            throw std::runtime_error("Implicit groups require CPU local transport");
        if (g.cpu_local_transport && !g.split_transport)
            throw std::runtime_error("CPU local mass transport requires split LTE");
        if (g.cuda_kawasaki_transport &&
            (!g.split_transport || g.cpu_local_transport || g.implicit_local_transport))
            throw std::runtime_error("CUDA Kawasaki requires split LTE and no CPU gas backend");
        for (double x : {g.mixing_diffusivity_m2_s, g.mixing_flow_fraction, g.vapor_fuel_heat_j_kg,
                         g.thermal_stirring_coefficient})
            if (!std::isfinite(x) || x < 0.)
                throw std::runtime_error("Invalid gas mixing coefficient");
        positive(g.mixing_length_cap_m, "gas mixing length cap");
        positive(g.thermal_stirring_length_m, "physical thermal stirring length");
        if (g.pressure_pattern_predictor && !g.averaged_network_transport)
            throw std::runtime_error("Pressure pattern predictor requires averaged network transport");
        if (g.thermal_stirring_coefficient > 0. && !g.cuda_network_transport)
            throw std::runtime_error("Thermal stirring requires conservative CUDA network transport");
        if (s.has_gas_mixing_connectivity) {
            const auto& law = s.gas_mixing_connectivity;
            if (law.kind != TransitionKind::DirectedGeometry || law.damage_rate_at_onset_per_s != 0. ||
                law.relaxation_time_s != 0. || law.endpoint_damage_weight != 0. ||
                !std::isfinite(law.geometry_reference_logit))
                throw std::runtime_error(
                    "Gas mixing requires instantaneous directed connectivity; aperture owns barrier damage");
            for (double x : {law.background_conductance_w_per_k, law.active_conductance_w_per_k})
                if (!std::isfinite(x) || x < 0.)
                    throw std::runtime_error("Invalid gas mixing connectivity scale");
            if (!g.cuda_network_transport)
                throw std::runtime_error("State-dependent gas mixing requires CUDA network transport");
        }
        if ((g.mixing_diffusivity_m2_s > 0. || g.mixing_flow_fraction > 0.) && !g.cuda_network_transport)
            throw std::runtime_error("Gas mixing is implemented in CUDA network transport only");
        for (double x : {g.reference_temperature_k, g.cv_j_per_kg_k, g.specific_r_j_per_kg_k,
                         g.max_fraction_per_step, g.max_temperature_step_k})
            positive(x, "gas model");
        if (g.max_fraction_per_step > .1)
            throw std::runtime_error("Gas step fraction exceeds .1");
        positive(g.pressure_relaxation_fraction, "gas pressure relaxation fraction");
        positive(g.pressure_absolute_tolerance_pa, "gas absolute pressure tolerance");
        if (g.pressure_relaxation_fraction > .5 || !std::isfinite(g.pressure_relative_tolerance) ||
            g.pressure_relative_tolerance < 0 || g.pressure_relative_tolerance > 1)
            throw std::runtime_error("Invalid gas pressure timestep controls");

        std::unordered_map<std::string, bool> compartment_ids;
        std::unordered_map<int, bool> compartment_owners;
        for (const auto& c : s.gas_compartments) {
            if (c.id.empty() || c.id == "outside_domain" || !compartment_ids.emplace(c.id, true).second)
                throw std::runtime_error("Invalid/duplicate gas compartment id");
            positive(c.volume_m3, "gas free volume");
            positive(c.initial_mass_kg, "gas initial mass");
            positive(c.initial_temperature_k, "gas initial temperature");
            if (c.ambient.enabled) {
                const auto& b = c.ambient;
                if (!g.cuda_network_transport || !g.split_transport || c.owner_cell >= 0 ||
                    c.thermal_cell >= 0)
                    throw std::runtime_error(
                        "Open ambient boundary requires free gas in split CUDA network transport");
                positive(b.pressure_pa, "ambient pressure");
                positive(b.temperature_k, "ambient temperature");
                for (double x : {b.area_m2, b.renewal_flow_m3_s, b.discharge_coefficient,
                                 b.oxidizer_mass_fraction, b.relief_pressure_pa,
                                 b.buoyancy_exchange_coefficient, b.buoyancy_length_m})
                    if (!std::isfinite(x) || x < 0.)
                        throw std::runtime_error("Invalid open gas boundary");
                if (b.relief_pressure_pa > 0. && b.relief_pressure_pa < b.pressure_pa)
                    throw std::runtime_error("Relief pressure cannot be below outside boundary pressure");
                if (b.discharge_coefficient > 1. || b.oxidizer_mass_fraction > 1.)
                    throw std::runtime_error("Invalid ambient fraction/coefficient");
            }
            positive(c.oxidizer_heat_j_per_kg, "gas heat per oxidizer mass");
            positive(c.reaction_reference_k, "R3 reference temperature");
            for (double x : {c.initial_chemical_j, c.initial_oxidizer_mass_fraction, c.reaction_rate_per_s,
                             c.ignition_temperature_k, c.reaction_activation_j_per_mol})
                if (!std::isfinite(x) || x < 0)
                    throw std::runtime_error("Invalid gas reaction/inventory parameter");
            if (c.initial_oxidizer_mass_fraction > 1)
                throw std::runtime_error("Oxidizer fraction exceeds total gas mass");
            if (c.owner_cell >= static_cast<int>(s.cells.size()) || c.owner_cell < -1 ||
                (c.owner_cell >= 0 && !s.cells[c.owner_cell].is_battery))
                throw std::runtime_error("Invalid gas owner");
            if (c.owner_cell >= 0) {
                if (!compartment_owners.emplace(c.owner_cell, true).second)
                    throw std::runtime_error("One internal plenum per battery is supported");
                double envelope = 1;
                const auto& owner = s.cells[c.owner_cell];
                if (owner.control_volumes) {
                    envelope = 0;
                    for (const auto& v : owner.control_volumes->volumes)
                        envelope += v.measure_m3;
                } else
                    for (double d : owner.dimensions_m)
                        envelope *= d;
                if (c.volume_m3 > envelope)
                    throw std::runtime_error("Internal free gas volume exceeds the contents envelope");
            }
        }

        std::unordered_map<std::string, bool> channel_ids;
        for (const auto& ch : s.gas_channels) {
            positive(ch.mixing_length_m, "gas mixing length");
            positive(ch.hydraulic_resistance_factor, "gas hydraulic resistance");
            positive(ch.stencil_weight, "gas stencil weight");
            if (ch.stencil_weight > 1. ||
                (ch.stencil_weight != 1. && (!ch.passage || !g.cuda_network_transport)))
                throw std::runtime_error("Directional stencil weights require a CUDA free-gas passage");
            if (ch.hydraulic_resistance_factor != 1. && (!ch.passage || !g.cuda_network_transport))
                throw std::runtime_error("Distributed hydraulic resistance requires a CUDA free-gas passage");
            if (!channel_ids.emplace(ch.id, true).second || ch.id.empty() || ch.from < 0 || ch.to < -1 ||
                ch.from == ch.to || ch.from >= static_cast<int>(s.gas_compartments.size()) ||
                ch.to >= static_cast<int>(s.gas_compartments.size()) ||
                (!ch.internal && !ch.passage && !ports.contains(ch.port_id)))
                throw std::runtime_error("Invalid gas channel endpoints/port/id");
            if (ch.shell_thermal_volume < -1 ||
                (ch.shell_thermal_volume >= 0 && (!ch.opening.enabled || ch.surface_link_h_w_per_m2_k > 0)))
                throw std::runtime_error(
                    "Local shell channels require damage opening and no legacy surface shortcut");
            if (ch.passage) {
                if (!g.split_transport || ch.to < 0 || ch.internal || ch.rupture || ch.opening.enabled ||
                    ch.opening_pressure_pa != 0 || !ch.port_id.empty())
                    throw std::runtime_error(
                        "Free-space passage requires two gas volumes and no barrier/port");
                for (int endpoint : {ch.from, ch.to}) {
                    const auto& n = s.gas_compartments[endpoint];
                    if (n.owner_cell >= 0 || (n.thermal_cell >= 0 && s.cells[n.thermal_cell].is_battery))
                        throw std::runtime_error("Free-space passage cannot bypass a battery casing");
                }
                if (!std::isfinite(ch.area_m2) || ch.area_m2 < 0.)
                    throw std::runtime_error("Invalid passage area");
                positive(ch.discharge_coefficient, "passage discharge coefficient");
                if (ch.discharge_coefficient > 1)
                    throw std::runtime_error("Passage discharge coefficient exceeds one");
                continue;
            }
            if (ch.internal) {
                const auto& a = s.gas_compartments[ch.from];
                if (!g.split_transport || ch.to < 0 || a.thermal_cell < 0 ||
                    a.thermal_cell != s.gas_compartments[ch.to].thermal_cell ||
                    ch.shell_object != a.thermal_cell || ch.rupture || ch.opening.enabled ||
                    ch.opening_pressure_pa != 0 || !ch.port_id.empty())
                    throw std::runtime_error(
                        "Internal pore path requires adjacent bound volumes of one material");
                positive(ch.area_m2, "internal pore area");
                positive(ch.discharge_coefficient, "internal discharge coefficient");
                if (ch.discharge_coefficient > 1)
                    throw std::runtime_error("Internal discharge coefficient exceeds one");
                continue;
            }
            const auto& p = *ports.at(ch.port_id);
            const auto& shell = s.cells[p.cell_index];
            const auto& source = s.gas_compartments[ch.from];
            const int owner =
                source.owner_cell >= 0
                    ? source.owner_cell
                    : (g.split_transport && source.thermal_cell >= 0 && s.cells.at(source.thermal_cell).is_battery
                           ? source.thermal_cell
                           : -1);
            const bool material_barrier = ch.rupture && owner < 0 && shell.shell_contents_id.empty();
            if (ch.shell_object != static_cast<int>(p.cell_index) || shell.isothermal ||
                (owner >= 0 && shell.shell_contents_id != s.cells[owner].id) ||
                (ch.rupture && shell.shell_contents_id.empty() && !material_barrier))
                throw std::runtime_error(
                    "Battery discharge must cross its own physical shell; rupture cannot refer to contents");
            if (material_barrier)
                validate_material_barrier(s, m, ch, p, ports);
            const double channel_area = gas_channel_area(s, ch);
            positive(channel_area, "channel area");
            positive(ch.discharge_coefficient, "discharge coefficient");
            positive(ch.strength_reference_k, "shell strength reference");
            positive(ch.strength_temperature_scale_k, "shell strength scale");
            if (channel_area > p.area_m2 * (1. + 1e-9) || ch.discharge_coefficient > 1 ||
                !std::isfinite(ch.opening_pressure_pa) || ch.opening_pressure_pa < 0 ||
                !std::isfinite(ch.outside_pressure_pa) || ch.outside_pressure_pa < 0)
                throw std::runtime_error("Invalid pressure/area of gas channel");
            face_patches(s, m, p);
            if (ch.rupture && (!ch.opening.enabled || !ch.opening.stochastic_front || !ch.opening.whole_plate))
                throw std::runtime_error("Rupture requires the stochastic whole-plate law");
            if (ch.opening.enabled) {
                const auto& o = ch.opening;
                if (o.stochastic_front &&
                    (!o.whole_plate || !std::isfinite(o.neighbor_weakening) || o.neighbor_weakening < 0. ||
                     o.neighbor_weakening >= 1. || !std::isfinite(o.front_fragment_fraction) ||
                     o.front_fragment_fraction < 1e-4 || o.front_fragment_fraction > 1.))
                    throw std::runtime_error("Invalid stochastic plate: weakening [0,1), fragment [0.0001,1]");
                if (o.stochastic_front) {
                    if (!g.split_transport || ch.shell_thermal_volume < 0)
                        throw std::runtime_error(
                            "Stochastic plate requires a local patch and split transport");
                    if (!std::isfinite(o.area_rate_per_s) || o.area_rate_per_s < 0 ||
                        !std::isfinite(o.pressure_exponent) || o.pressure_exponent < 1 ||
                        !std::isfinite(o.valve_radius_m) || o.valve_radius_m < 0 ||
                        !std::isfinite(o.valve_u_m) || !std::isfinite(o.valve_v_m) ||
                        !std::isfinite(o.valve_pressure_factor) || o.valve_pressure_factor <= 0 ||
                        o.valve_pressure_factor > 1)
                        throw std::runtime_error("Invalid stochastic plate law");
                    const int axis = p.surface[1] - 'x', u = (axis + 1) % 3, v = (axis + 2) % 3;
                    const auto size = xyz(
                        m.volumes.at(m.object_offsets.at(ch.shell_object) + ch.shell_thermal_volume).size_m);
                    const double w = size[u], h = size[v];
                    if (!shell.control_volumes &&
                        (std::abs(o.valve_u_m) >= w / 2 || std::abs(o.valve_v_m) >= h / 2 ||
                         (o.valve_radius_m > 0 && (std::abs(o.valve_u_m) + o.valve_radius_m > w / 2 ||
                                                   std::abs(o.valve_v_m) + o.valve_radius_m > h / 2))))
                        throw std::runtime_error("Valve must fit inside its local shell patch");
                    for (const auto& other : s.gas_channels)
                        if (other.rupture && !other.opening.stochastic_front)
                            throw std::runtime_error(
                                "Do not mix stochastic plate rupture with an unsupported opening operator");
                }
                if (!material_barrier) {
                    if (owner < 0)
                        throw std::runtime_error(
                            "Stochastic shell opening requires its internal gas compartment");
                    const auto core = s.cells[owner].position_m;
                    const auto location = shell.control_volumes ? p.centroid_m : shell.position_m;
                    if (p.normal.x * (location.x - core.x) + p.normal.y * (location.y - core.y) +
                            p.normal.z * (location.z - core.z) <=
                        0)
                        throw std::runtime_error(
                            "Stochastic shell opening requires the outward-facing panel port");
                }
                if (!ch.rupture || !o.stochastic_front || !o.whole_plate || ch.opening_pressure_pa <= 0 ||
                    !std::isfinite(o.initial_mechanical_damage) || o.initial_mechanical_damage < 0 ||
                    o.initial_mechanical_damage > 1 || !std::isfinite(o.max_damage_step) ||
                    o.max_damage_step <= 0 || o.max_damage_step >= 1 || !std::isfinite(o.seam_width_m) ||
                    o.seam_width_m < 0 || !std::isfinite(o.fracture_energy_j_per_m2) ||
                    o.fracture_energy_j_per_m2 < 0 || !std::isfinite(o.seam_strength_factor) ||
                    o.seam_strength_factor <= 0 || o.seam_strength_factor > 1)
                    throw std::runtime_error("Only the stochastic whole-plate opening law is supported");
                const int axis = p.surface[1] - 'x';
                double full = shell.dimensions_m[(axis + 1) % 3] * shell.dimensions_m[(axis + 2) % 3];
                if (shell.control_volumes) {
                    full = 0.;
                    for (const auto& f : shell.control_volumes->faces)
                        if (f.b < 0 && f.boundary == p.surface)
                            full += f.area_m2;
                    if (o.seam_width_m > 0.)
                        throw std::runtime_error("Curved seams require an explicit surface weak-region map");
                }
                if (!shell.control_volumes &&
                    (shell.thermal_divisions[axis] != 1 ||
                     o.seam_width_m >=
                         .5 * std::min(shell.dimensions_m[(axis + 1) % 3], shell.dimensions_m[(axis + 2) % 3])))
                    throw std::runtime_error(
                        "Opening needs a thin panel and a seam narrower than half the face");
                if (std::abs(p.area_m2 - full) > full * 1e-9)
                    throw std::runtime_error("Stochastic opening requires a full panel face port");
                for (const auto& other : s.gas_channels)
                    if (&other != &ch && other.shell_object == ch.shell_object && other.rupture &&
                        (ch.shell_thermal_volume < 0 || other.shell_thermal_volume < 0 ||
                         ch.shell_thermal_volume == other.shell_thermal_volume))
                        throw std::runtime_error("Rupture channels overlap on a shell volume");
            }
        }

        for (const auto& contact : s.gas_contacts) {
            if (contact.compartment < 0 ||
                contact.compartment >= static_cast<int>(s.gas_compartments.size()) ||
                !ports.contains(contact.port_id))
                throw std::runtime_error("Invalid gas thermal contact");
            const auto& p = *ports.at(contact.port_id);
            if (contact.has_heat_exchange) {
                const double h = contact.h_w_per_m2_k;
                const double c4 = contact.quartic_heat_transfer_w_per_m2_k4;
                if (contact.has_connectivity || !std::isfinite(h) || !std::isfinite(c4) || h < 0. || c4 < 0. ||
                    !(h > 0. || c4 > 0.))
                    throw std::runtime_error("Invalid linear/quartic gas surface heat exchange");
            } else if (!contact.has_connectivity)
                positive(contact.h_w_per_m2_k, "gas contact reference h");
            auto law = contact.has_connectivity
                           ? contact.connectivity
                           : reference_gas_connectivity(contact.h_w_per_m2_k * p.area_m2);
            if (law.kind != TransitionKind::DirectedGeometry || law.damage_rate_at_onset_per_s != 0. ||
                law.relaxation_time_s != 0.)
                throw std::runtime_error("Gas heat contacts require instantaneous directed geometry; damage "
                                         "belongs to material nodes");
            law.endpoint_a = contact.gas_surface_connectivity;
            law.endpoint_b = contact.has_solid_surface_connectivity
                                 ? contact.solid_surface_connectivity
                                 : s.cells[p.cell_index].surface_connectivity;
            for (const auto& r : {law.endpoint_a, law.endpoint_b}) {
                positive(r.reference_temperature_k, "gas contact reference temperature");
                positive(r.temperature_scale_k, "gas contact temperature scale");
                for (const auto v :
                     {r.linear, r.quadratic, r.damage, r.temperature_contrast, r.damage_contrast})
                    for (double x : {v.x, v.y, v.z})
                        if (!std::isfinite(x))
                            throw std::runtime_error("Nonfinite gas surface metric");
            }
            for (double x :
                 {law.background_conductance_w_per_k, law.active_conductance_w_per_k,
                  law.destroyed_background_conductance_w_per_k, law.destroyed_active_conductance_w_per_k})
                if (!std::isfinite(x) || x < 0.)
                    throw std::runtime_error("Invalid gas connectivity scale");
            if (!std::isfinite(law.geometry_reference_logit) ||
                !std::isfinite(law.destroyed_geometry_reference_logit) ||
                !std::isfinite(law.destruction_damage) || law.destruction_damage <= 0. ||
                law.destruction_damage > 1. || !std::isfinite(law.endpoint_damage_weight) ||
                law.endpoint_damage_weight < 0. || law.endpoint_damage_weight > 1. ||
                law.damage_l_shift_m != 0. || law.damage_conductance_factor_at_one != 1.)
                throw std::runtime_error("Invalid directed gas contact state law");
            if (is_enclosed(s, p.cell_index) &&
                s.gas_compartments[contact.compartment].owner_cell != static_cast<int>(p.cell_index))
                throw std::runtime_error("External gas exposure cannot bypass the physical casing");
            if (s.cells[p.cell_index].isothermal)
                throw std::runtime_error("Gas exposure requires a spatial receiving solid");
            bool found = false;
            if (!std::isfinite(contact.surface_fraction) || contact.surface_fraction <= 0. ||
                contact.surface_fraction > 1. + 1e-12)
                throw std::runtime_error("Gas contact surface_fraction must be in (0,1]");
            if (!std::isfinite(contact.gas_radiation_emissivity) || contact.gas_radiation_emissivity < 0. ||
                contact.gas_radiation_emissivity > 1.)
                throw std::runtime_error("Gas contact radiation emissivity must be in [0,1]");
            if (contact.thermal_volume < -1)
                throw std::runtime_error("Invalid gas contact thermal volume");
            for (const auto& patch : face_patches(s, m, p))
                if (contact.thermal_volume < 0 ||
                    patch.volume == m.object_offsets[p.cell_index] + contact.thermal_volume) {
                    GasThermalPatch q{};
                    q.volume = patch.volume;
                    q.compartment = contact.compartment;
                    q.law = law;
                    q.geometry_axis = patch.axis;
                    q.geometry_weight = patch.area * contact.surface_fraction / p.area_m2;
                    q.solid_outward_normal = patch.physical_face ? patch.physical_face->normal : p.normal;
                    q.surface_area_m2 = patch.area * contact.surface_fraction;
                    q.has_heat_exchange = contact.has_heat_exchange;
                    q.linear_heat_transfer_w_per_m2_k = contact.h_w_per_m2_k;
                    q.quartic_heat_transfer_w_per_m2_k4 = contact.quartic_heat_transfer_w_per_m2_k4;
                    q.gas_radiation_emissivity = contact.gas_radiation_emissivity;
                    q.conductance_w_per_k =
                        gas_contact_conductance(q, law.endpoint_a.reference_temperature_k,
                                                law.endpoint_b.reference_temperature_k, 0.);
                    m.gas_patches.push_back(q);
                    found = true;
                }
            if (!found)
                throw std::runtime_error("Gas contact thermal volume is not on its port");
        }
        coalesce_gas_patches(m.gas_patches);
    } else if (!s.gas_channels.empty() || !s.gas_contacts.empty())
        throw std::runtime_error("Gas links without compartments");

    append_aperture_surface_links(s, m);

    for (std::size_t i = 0; i < s.cells.size(); ++i)
        if (s.cells[i].energy_outlet.enabled) {
            const auto found = ports.find(s.cells[i].energy_outlet_port);
            if (found == ports.end() || found->second->cell_index != i || found->second->kind != "vent")
                throw std::runtime_error("Energy outlet requires its own explicitly declared vent port");
            face_patches(s, m, *found->second); // validate actual outlet geometry, even without gas cells
            for (const auto& e : s.interfaces)
                if (e.port_a == found->first || e.port_b == found->first)
                    throw std::runtime_error(
                        "Outside-domain outlet port cannot simultaneously feed an internal contact");
            for (const auto& b : s.boundaries)
                if (b.port_id == found->first)
                    throw std::runtime_error(
                        "Energy outlet and thermal boundary need distinct ports to avoid double counting");
        }
}

} // namespace battery::thermal_detail
