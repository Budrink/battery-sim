#pragma once

// Layer 1 (Contract & Domain Specs): Casing/shell geometry, progressive mechanical
// opening, and stochastic fracture specifications.

#include <array>
#include <cstdint>
#include <string>

namespace battery {

struct ShellOpeningLaw {
    bool enabled = false;
    bool whole_plate = false;       // connected rupture front across a face's thermal tiles
    bool stochastic_front = false;  // leading random-time-change plate operator
    double neighbor_weakening = .5; // maximum relative loss of neighbour pressure threshold
    double front_fragment_fraction = .005; // fraction of original tile area per event
    double area_rate_per_s = 1., pressure_exponent = 1.;
    // Optional circular weak valve, coordinates relative to its local shell patch.
    double valve_radius_m = 0., valve_u_m = 0., valve_v_m = 0., valve_pressure_factor = 1.;
    std::uint64_t rupture_seed = 1;
    // Pre-existing mechanical opening history, NOT thermal degradation.
    double initial_mechanical_damage = 0.;
    double max_damage_step = .02; // maximum absolute opening increment
    // Optional weak perimeter band, resolved by physical area, not voxel count.
    double seam_width_m = 0., seam_strength_factor = 1.;
    // Effective work per newly opened area (fracture/plastic deformation).
    // Zero is legacy compatibility, not a claim that real rupture is free.
    double fracture_energy_j_per_m2 = 0.;
};

struct ShellPlateProperties {
    // Zero inherits the common shell value. Order: -x,+x,-y,+y,-z,+z.
    double thickness_m = 0., density_kg_m3 = 0., specific_heat_j_kg_k = 0.;
};

struct ShellConfig {
    std::string contents_id, material_id;
    double thickness_m = 0., density_kg_m3 = 0., specific_heat_j_kg_k = 0.;
    std::array<double, 3> conductivity_w_per_m_k{1., 1., 1.};
    double contents_contact_h = 0., seam_contact_h = 0.;
    double damage_onset_k = 500., damage_rate_per_s = 0., damage_scale_k = 25.;
    double destroyed_conductance_factor = .01;
    double initial_temperature_k = -1.; // inherit contents only if unspecified
    // Zero inherits contents; otherwise integer refinements along each axis.
    // Each face has one thickness layer and aligned tangential cuts.
    std::array<int, 3> surface_divisions{0, 0, 0};
    std::array<ShellPlateProperties, 6> plates{};
};

} // namespace battery
