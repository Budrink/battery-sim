#pragma once
// Production adapter: real thermal patch, pressure flow, an independently
// opened barrier, finite wall energy, rollback and restart (both backends).
struct WallFixture : Fixture {
    Buffer<ThermalState> solid{1};
    explicit WallFixture(bool mc, double opening, double loss = .5) : Fixture(branch(true)) {
        scene.gas_model.kinetic_angular_connectivity = true;
        scene.gas_model.diagnostic_wall_loss_mean = loss;
        scene.gas_model.colored_kawasaki_transport = mc;
        scene.gas_model.kawasaki_packet_fraction = 1e-5;
        CellConfig c;
        c.id = "wall";
        c.heat_capacity_j_per_k = 1.;
        scene.cells.push_back(c);
        PortConfig p;
        p.id = "wall-face";
        p.cell_id = "wall";
        p.cell_index = 0;
        p.normal = {-1, 0, 0};
        p.area_m2 = 1e-3;
        scene.ports.push_back(p);
        // Reuse one topology slot as a closed-throughput diagnostic aperture;
        // it changes the solid mask but cannot inject heat or gas (Cd=0).
        auto& aperture = scene.gas_channels[2];
        aperture.shell_object = 0;
        aperture.shell_thermal_volume = 0;
        aperture.port_id = p.id;
        aperture.rupture = true;
        aperture.area_m2 = p.area_m2;
        aperture.discharge_coefficient = 0.;
        thermal.object_offsets = {0, 1};
        ThermalVolume volume;
        volume.capacity_j_per_k = 1.;
        volume.object = 0;
        thermal.volumes.push_back(volume);
        GasThermalPatch patch{};
        patch.volume = 0;
        patch.compartment = 1;
        patch.solid_outward_normal = p.normal;
        patch.surface_area_m2 = p.area_m2;
        thermal.gas_patches.push_back(patch);
        initial_channels[2].opening_fraction = opening;
        initial_channels[2].effective_area_m2 = opening * p.area_m2;
        reset_inputs();
        ThermalState state{};
        state.temperature_k = 300.;
        state.stored_energy_j = 300.;
        solid.put({state});
        solver = std::make_unique<CudaGasTransport>(scene, thermal, mass);
    }
    void prepare_wall(double dt) {
        solver->prepare(input.p, output.p, solid.p, channels.p, dt);
    }
    void step_wall(double dt) {
        prepare_wall(dt);
        solver->commit();
        std::swap(input.p, output.p);
    }
    double energy() const {
        double e = solid.get()[0].stored_energy_j;
        for (const auto& g : input.get())
            e += g.energy_j;
        for (const auto& m : solver->directional_memory())
            e += m.kinetic_j;
        return e;
    }
};
void kinetic_wall_checks() {
    for (bool mc : {false, true})
        for (double opening : {0., .5, 1.}) {
            WallFixture f(mc, opening);
            const double initial_energy = f.energy();
            for (int i = 0; i < 40; ++i)
                f.step_wall(1e-5);
            auto d = f.solver->wall_diagnostics();
            require(std::abs(f.energy() - initial_energy) < 2e-10, "Production wall lost total energy");
            require(std::abs(f.solid.get()[0].stored_energy_j - 300. - d.heat_j) < 2e-11,
                    "Wall heat did not reach finite surface");
            if (opening == 1.)
                require(d.events == 0 && d.heat_j == 0., "Fully open barrier still reflects gas");
            else
                require(d.events > 0 && d.heat_j > 0 && d.impulse_kg_m_s.x > 0.,
                        "Real surface received no impact");
            const auto checkpoint = f.solver->save_state();
            const auto input = f.input.get();
            const auto channels = f.channels.get();
            const auto solid = f.solid.get();
            f.prepare_wall(1e-5);
            require(f.solver->save_state() == checkpoint, "Uncommitted collision changed wall clock/ledger");
            const auto candidate = f.output.get();
            f.solid.put(solid);
            f.channels.put(channels);
            f.prepare_wall(1e-5);
            require(f.output.get()[1].energy_j == candidate[1].energy_j, "Retry did not replay wall RNG");
            WallFixture resumed(mc, opening);
            resumed.solver->restore_state(checkpoint);
            resumed.input.put(input);
            resumed.channels.put(channels);
            resumed.solid.put(solid);
            resumed.step_wall(1e-5);
            f.solver->commit();
            std::swap(f.input.p, f.output.p);
            require(resumed.solver->save_state() == f.solver->save_state(), "Wall restart not reproducible");
            require(resumed.solid.get()[0].stored_energy_j == f.solid.get()[0].stored_energy_j,
                    "Wall restart lost heat");
            // Runtime numerical-mode switch must preserve the mechanical state.
            f.solver->set_colored_kawasaki(!mc);
            require(f.solver->wall_diagnostics().events == resumed.solver->wall_diagnostics().events,
                    "Switch erased impact history");
            f.step_wall(1e-5);
            require(std::abs(f.energy() - initial_energy) < 2e-10, "Runtime switch lost collision energy");
            auto opened = f.channels.get();
            opened[2].opening_fraction = 1.;
            opened[2].effective_area_m2 = 1e-3;
            f.channels.put(opened);
            const auto before_open = f.solver->wall_diagnostics();
            for (int j = 0; j < 10; ++j)
                f.step_wall(1e-5);
            require(f.solver->wall_diagnostics().events == before_open.events,
                    "Runtime rupture left a stale reflecting wall");
            f.solver->reset();
            require(f.solver->wall_diagnostics().events == 0, "Reset retained wall history");
            std::cout << "Production wall mc=" << mc << " open=" << opening << " events=" << d.events
                      << " heat=" << d.heat_j << " J\n";
        }
    for (bool mc : {false, true}) {
        WallFixture f(mc, 0., 0.);
        for (int i = 0; i < 40; ++i)
            f.step_wall(1e-5);
        require(f.solver->wall_diagnostics().events > 0 && f.solver->wall_diagnostics().heat_j == 0.,
                "Elastic diagnostic wall added heat");
    }
}
