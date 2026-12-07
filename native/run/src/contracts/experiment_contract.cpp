#include "battery_native/contracts/experiment_contract.hpp"
#include "battery_native/scenario_document.hpp"
#include "contract_internal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace battery {
using namespace contract_detail;

namespace {
struct BatteryEnvelope {
    std::string id;
    bool cylinder = false;
    std::array<double, 3> center{};
    double radius = 0.;
    std::array<double, 3> half{}; // half-extents (for cylinder: radius, radius, height/2)
};

void validate_no_battery_overlaps(const J& batteries, const ModelCatalog& models) {
    std::vector<BatteryEnvelope> envs;
    envs.reserve(batteries.size());
    for (const auto& b : batteries) {
        const auto key = std::make_pair(b.at("model_id").get<std::string>(), b.at("model_revision").get<std::string>());
        const auto it = models.find(key);
        if (it == models.end()) continue;
        const auto& m = it->second;
        const auto& g = m.at("geometry");
        const auto& d = g.at("dimensions_m");
        const double shell_t = (m.contains("shell") && m.at("shell").is_object())
                                   ? m.at("shell").value("thickness_m", 0.)
                                   : 0.;
        BatteryEnvelope env;
        env.id = b.at("id").get<std::string>();
        const auto& p = b.at("pose").at("position_m");
        env.center = {p.at(0).get<double>(), p.at(1).get<double>(), p.at(2).get<double>()};
        env.cylinder = g.at("kind").get<std::string>() == "cylinder";
        if (env.cylinder) {
            env.radius = d.at(0).get<double>() + shell_t;
            env.half = {env.radius, env.radius, 0.5 * d.at(1).get<double>() + shell_t};
        } else {
            env.half = {0.5 * d.at(0).get<double>() + shell_t,
                        0.5 * d.at(1).get<double>() + shell_t,
                        0.5 * d.at(2).get<double>() + shell_t};
        }
        envs.push_back(std::move(env));
    }
    constexpr double kTolM = 1e-4; // 0.1 mm tolerance: touching allowed, interpenetration rejected
    for (std::size_t i = 0; i < envs.size(); ++i) {
        for (std::size_t j = i + 1; j < envs.size(); ++j) {
            const auto& a = envs[i];
            const auto& b = envs[j];
            const double dz_gap = std::abs(a.center[2] - b.center[2]) - (a.half[2] + b.half[2]);
            if (dz_gap >= -kTolM) continue;
            double xy_gap = 0.;
            if (a.cylinder && b.cylinder) {
                xy_gap = std::hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) - (a.radius + b.radius);
            } else if (!a.cylinder && !b.cylinder) {
                const double dx_gap = std::abs(a.center[0] - b.center[0]) - (a.half[0] + b.half[0]);
                const double dy_gap = std::abs(a.center[1] - b.center[1]) - (a.half[1] + b.half[1]);
                xy_gap = std::max(dx_gap, dy_gap);
            } else {
                const auto& cyl = a.cylinder ? a : b;
                const auto& box = a.cylinder ? b : a;
                const double cx = std::clamp(cyl.center[0], box.center[0] - box.half[0], box.center[0] + box.half[0]);
                const double cy = std::clamp(cyl.center[1], box.center[1] - box.half[1], box.center[1] + box.half[1]);
                xy_gap = std::hypot(cyl.center[0] - cx, cyl.center[1] - cy) - cyl.radius;
            }
            const double penetration = -std::max(xy_gap, dz_gap);
            if (penetration > kTolM) {
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "Batteries %s and %s intersect by %.2f mm; battery surfaces cannot overlap",
                              a.id.c_str(), b.id.c_str(), penetration * 1000.0);
                fail("assembly/batteries", buf);
            }
        }
    }
}

J compile_normalized(const J& e, const J& network = nullptr) {
    object(e, "document",
           {"format", "version", "id", "name", "provenance", "battery_models", "assembly", "conditions",
            "numerics", "measurements", "metadata"},
           {"format", "version", "id", "name", "provenance", "battery_models", "assembly", "conditions",
            "numerics", "measurements"});
    if (e.at("format") != "battery-sim.experiment" || e.at("version") != 1 ||
        !e.at("version").is_number_integer())
        fail("document", "unsupported format/version");
    id(e.at("id"), "experiment/id");
    text(e.at("name"), "experiment/name");
    provenance(e.at("provenance"));
    array(e.at("battery_models"), "battery_models");
    ModelCatalog models;
    for (const auto& m : e.at("battery_models")) {
        model(m);
        if (!models
                 .emplace(std::make_pair(m.at("id").get<std::string>(), m.at("revision").get<std::string>()),
                          m)
                 .second)
            fail("battery_models", "duplicate id/revision");
    }
    const auto& a = e.at("assembly");
    object(a, "assembly",
           {"batteries", "passive_cells", "ports", "interfaces", "gas_network", "gas_meshes", "vent_connections"},
           {"batteries", "ports", "interfaces", "gas_network", "vent_connections"});
    const auto& n = e.at("numerics");
    object(n, "numerics", {"simulation", "batteries"}, {"simulation", "batteries"});
    object(n.at("simulation"), "numerics/simulation",
           {"duration_s", "max_dt_s", "minimum_dt_s", "step_interval_s", "output_interval_s",
            "stability_factor", "physics_modules"},
           {"duration_s", "max_dt_s", "output_interval_s"});
    if (n.at("simulation").contains("physics_modules")) {
        const auto& pm = n.at("simulation").at("physics_modules");
        object(pm, "numerics/simulation/physics_modules",
               {"joule_heating", "rc_relaxation", "peltier_entropy", "temperature_impedance",
                "soc_impedance", "charge_aging", "internal_short", "solid_runaway", "gas_combustion"});
        for (auto it = pm.begin(); it != pm.end(); ++it)
            if (!it.value().is_boolean())
                fail("numerics/simulation/physics_modules/" + it.key(), "expected boolean");
    }
    for (const auto* key : {"duration_s", "max_dt_s", "output_interval_s"})
        number(n.at("simulation").at(key), key, 1e-12, 1e15);
    if (!n.at("batteries").is_object())
        fail("numerics/batteries", "expected per-instance settings");
    const auto& c = e.at("conditions");
    object(c, "conditions", {"boundaries", "heating_protocols", "electrical_drives"},
           {"boundaries", "heating_protocols", "electrical_drives"});
    for (const auto* key : {"batteries", "ports", "interfaces", "vent_connections"})
        array(a.at(key), key);
    for (const auto* key : {"boundaries", "heating_protocols", "electrical_drives"})
        array(c.at(key), key);
    if (a.at("batteries").empty())
        fail("assembly", "at least one battery required");
    J out{{"name", e.at("name")},
          {"source", "experiment-contract-v1:" + e.at("id").get<std::string>()},
          {"simulation", n.at("simulation")},
          {"cells", J::array()},
          {"shells", J::array()},
          {"ports", a.at("ports")},
          {"interfaces", a.at("interfaces")},
          {"gas_network", a.at("gas_network")},
          {"boundaries", c.at("boundaries")},
          {"heating_protocols", c.at("heating_protocols")},
          {"primary_failures", J::array()}};
    std::set<std::string> cells;
    Instances instances;
    append_instances(a, n, models, out, cells, instances);
    validate_no_battery_overlaps(a.at("batteries"), models);
    apply_electrical_drives(c, cells, out);
    connect_vents(a, instances, out);
    resolve_vent_patches(out);
    measurements(e.at("measurements"), cells);
    if (e.contains("metadata") && !e.at("metadata").is_object())
        fail("metadata", "expected object");
    out["metadata"] = e.value("metadata", J::object());
    if (out["metadata"].contains("experiment_contract"))
        fail("metadata", "experiment_contract is reserved");
    // Entire immutable source snapshot: reusable model revisions, assumptions and measurement mapping.
    // Observation records are metadata, NEVER imposed boundary conditions or ignition triggers.
    out["metadata"]["experiment_contract"] = e;
    if (!network.is_null())
        out["electrical_circuit"] = network;
    compile_gas_meshes(out, a.value("gas_meshes", J::object()));
    (void)scenario_from_json(out); // existing native topology/material parser, without CUDA or simulation
    return out;
}
} // namespace
J compile_experiment(const J& e) {
    finite_tree(e);
    if (e.is_object() && e.value("format", "") == "battery-sim.experiment" && e.contains("version") &&
        e.at("version").is_number_integer() && e.at("version") == 2) {
        auto lowered = lower_experiment_v2(e);
        J network;
        if (e.at("assembly").at("electrical_circuit").value("mode", "") == "solved_dc")
            network = compile_dc_circuit(e.at("assembly"), e.at("conditions"));
        auto out = compile_normalized(lowered, network);
        out["source"] = "experiment-contract-v2:" + e.at("id").get<std::string>();
        out["metadata"]["experiment_contract"] = e;
        return out;
    }
    return compile_normalized(e);
}
} // namespace battery
