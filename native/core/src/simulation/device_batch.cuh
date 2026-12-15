// Reusable GPU control graph. The host defines operators once; device handles
// choose retries, mechanical substeps and transaction commits on every replay.
#include "device_batch_kernels.cuh"

void CudaSolver::Impl::build_device_batch(double time, double safety, const RuntimeParameters& runtime,
                                          const std::vector<HeatingProtocolState>& heating) {
    step.batch.reset();
    // One-time setup/readback, not part of the graph's physical-step loop.
    propose_gas_transport(time);
    select_solid_step(time, runtime.max_dt_s, safety, runtime);
    const ObservationLayout layout{solid.macro_cells.n, solid.macro_edges.n, gas.compartments_a.n,
                                   gas.channel_state.n};
    step.batch = std::make_unique<DeviceBatchExecution>(
        scenario.heating_protocols.size(),
        sizeof(BatchSampleHeader) + layout.bytes() +
            scenario.heating_protocols.size() * sizeof(HeatingProtocolState),
        runtime, safety);
    auto& b = *step.batch;
    std::vector<HeatingControlLaw> laws;
    for (const auto& h : scenario.heating_protocols)
        laws.push_back(heating_control_law(h));
    b.heaters.upload(laws);
    b.heating.upload(heating);
    auto* s = b.clock.p;
    const DeviceScalar interval(runtime.max_dt_s, &s->interval);
    const DeviceScalar duration(runtime.max_dt_s, &s->duration);
    step.capturing_batch = true;
    try {
        GraphSequence root(b.graph);
        root.capture([&] { batch_continue<<<1, 1>>>(s, b.run); });
        auto loop = root.conditional(b.run, cudaGraphCondTypeWhile);
        loop.capture([&] {
            if (b.heaters.n)
                batch_heaters<<<work_blocks(b.heaters.n), step.work_threads>>>(
                    b.heaters.n, b.heaters.p, b.heating.p, b.heating_candidate.p, solid.macro_cells.p,
                    solid.materials.p, electrical.heater_voltage_points->p, s);
            batch_begin_step<<<1, 1>>>(s, b.retry);
        });
        auto proposal = loop.conditional(b.retry, cudaGraphCondTypeWhile);
        proposal.capture([&] {
            begin_prefix_inputs();
            propose_gas_transport(time);
            select_solid_step(time, runtime.max_dt_s, safety, runtime);
            select_gas_step(time, safety, runtime);
            if (mechanics.fracture_active) {
                const FractureLookahead lookahead{step.dt.p, step.hard_dt.p,
                                                  DeviceScalar(runtime.max_dt_s, &s->cap),
                                                  scenario.settings.minimum_dt_s, runtime.damage_rate_scale};
                check(cudaMemsetAsync(mechanics.fracture_active->p, 0, sizeof(int)),
                      "batch fracture activity");
                stochastic_fracture_activity_kernel<<<work_blocks(solid.volumes.n), step.work_threads>>>(
                    solid.volumes.n, mechanics.shell_patches->p, gas.channels.p, mechanics.shell_damage->p,
                    gas.compartments_a.p, mechanical_pressure(), lookahead, mechanics.fracture_active->p);
                if (mechanics.fracture_pixels)
                    pixel_activity_kernel<<<work_blocks(mechanics.fracture_pixels->n), step.work_threads>>>(
                        pixel_view(), gas.compartments_a.p, mechanical_pressure(), lookahead,
                        mechanics.fracture_active->p);
            }
            const double batch_heat_limit =
                (solid.thermal_mc && solid.heat_sweep_blocks &&
                 scenario.gas_model.coupled_transport_interval_s > solid.thermal_step_limit)
                    ? scenario.gas_model.coupled_transport_interval_s
                    : solid.thermal_step_limit;
            batch_select_before<<<1, 1>>>(
                s, step.dt.p, step.hard_dt.p, scenario.settings.minimum_dt_s,
                mechanics.fracture_active ? mechanics.fracture_active->p : nullptr,
                bool(mechanics.prefix_solid), batch_heat_limit, b.first_valid, b.retry);
        });
        auto leading = proposal.conditional(b.first_valid, cudaGraphCondTypeIf);
        leading.capture([&] {
            if (mechanics.prefix_solid) {
                apply_leading_shell(time, runtime);
                propose_gas_transport(time);
                select_solid_step(time, runtime.max_dt_s, safety, runtime);
                select_gas_step(time, safety, runtime);
            }
            const double batch_heat_limit =
                (solid.thermal_mc && solid.heat_sweep_blocks &&
                 scenario.gas_model.coupled_transport_interval_s > solid.thermal_step_limit)
                    ? scenario.gas_model.coupled_transport_interval_s
                    : solid.thermal_step_limit;
            batch_select_after<<<1, 1>>>(s, step.dt.p, step.hard_dt.p, scenario.settings.minimum_dt_s,
                                         batch_heat_limit, b.retry);
        });
        loop.capture([&] { batch_proposal_ready<<<1, 1>>>(s, b.proposal_valid); });
        auto candidate = loop.conditional(b.proposal_valid, cudaGraphCondTypeIf);
        candidate.capture([&] {
            prepare_thermal_candidate(time, runtime);
            gas_channel_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
                gas.channels.n, gas.channels.p, gas.channel_state.p, gas.channel_next.p, gas.stage->p,
                solid.macro_cells.p, scenario.gas_model, device_time(time), gas.config.p,
                gas.channels_rows->view(), gas.channel_mass_cap.p, solid.state_b.p, solid.volumes.p,
                solid.materials.p, mechanical_pressure());
            batch_mass_begin<<<1, 1>>>(s);
            const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
            gas.cuda_gas->prepare(gas.stage->p, gas.compartments_b.p, solid.state_b.p, gas.channel_next.p,
                                  interval, false, true, runtime.modules.gas_combustion);
            equilibrate(solid.state_b.p, gas.compartments_b.p, solid_speed);
            batch_mass_next<<<1, 1>>>(s, step.dt.p, b.mass);
        });
        auto mass = candidate.conditional(b.mass, cudaGraphCondTypeWhile);
        mass.capture([&] {
            const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
            if (mechanics.prefix_solid)
                apply_leading_shell(time, runtime, solid.state_b.p, gas.compartments_b.p, gas.channel_next.p);
            gas_channel_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
                gas.channels.n, gas.channels.p, gas.channel_next.p, gas.channel_next.p, gas.compartments_b.p,
                solid.macro_cells.p, scenario.gas_model, device_time(time), gas.config.p,
                gas.channels_rows->view(), gas.channel_mass_cap.p, solid.state_b.p, solid.volumes.p,
                solid.materials.p, mechanical_pressure());
            gas.cuda_gas->prepare(gas.compartments_b.p, gas.stage->p, solid.state_b.p, gas.channel_next.p,
                                  interval, true, true, runtime.modules.gas_combustion);
            equilibrate(solid.state_b.p, gas.stage->p, solid_speed);
            check(cudaMemcpyAsync(gas.compartments_b.p, gas.stage->p,
                                  gas.compartments_b.n * sizeof(GasState), cudaMemcpyDeviceToDevice),
                  "batch mass state");
            batch_mass_next<<<1, 1>>>(s, step.dt.p, b.mass);
        });
        candidate.capture([&] {
            if (gas.channels.n)
                interval_mass_flow_kernel<<<work_blocks(gas.channels.n), step.work_threads>>>(
                    gas.channels.n, gas.channel_state.p, gas.channel_next.p, duration);
            equilibrate(solid.state_b.p, gas.compartments_b.p,
                        runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.);
            if (solid.film_aging_ids && solid.film_aging_ids->n)
                finalize_film_aging_kernel<<<work_blocks(solid.film_aging_ids->n), step.work_threads>>>(
                    solid.film_aging_ids->n, solid.film_aging_ids->p, solid.volumes.p, solid.materials.p,
                    solid.state_a.p, solid.state_b.p, runtime, device_time(time), step.dt.p);
            if (gas.compartments_a.n && gas.mass_bindings)
                mixture_aging_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
                    gas.compartments_a.n, gas.mass_bindings->p, solid.volumes.p, solid.materials.p,
                    solid.state_a.p, solid.state_b.p, runtime, device_time(time), step.dt.p);
            close_and_validate_candidate(time, runtime);
            batch_check<<<1, 1>>>(s, step.result.p, scenario.settings.minimum_dt_s, b.commit);
        });
        // Host pointer restoration only sets the addresses captured below.
        // Failed proposals never reach this commit body on the GPU.
        restore_prefix_inputs();
        auto commit = candidate.conditional(b.commit, cudaGraphCondTypeIf);
        commit.capture([&] {
            shell_pressure_history_kernel<<<work_blocks(gas.compartments_a.n), step.work_threads>>>(
                gas.compartments_a.n, gas.compartments_b.p, mechanics.shell_pressure_a->p,
                mechanics.shell_pressure_b->p, duration, scenario.gas_model.shell_pressure_average_s);
            const auto copy = [&](auto& to, const auto& from) {
                using T = std::remove_pointer_t<decltype(to.p)>;
                if (to.n)
                    check(cudaMemcpyAsync(to.p, from.p, to.n * sizeof(T), cudaMemcpyDeviceToDevice),
                          "batch commit");
            };
            copy(solid.state_a, solid.state_b);
            copy(gas.compartments_a, gas.compartments_b);
            copy(solid.edge_state, solid.edge_next);
            copy(gas.channel_state, gas.channel_next);
            if (mechanics.shell_damage)
                copy(*mechanics.shell_damage, *mechanics.shell_next);
            copy(electrical.potential_a, electrical.potential_b);
            copy(electrical.state_a, electrical.state_b);
            copy(*mechanics.shell_pressure_a, *mechanics.shell_pressure_b);
            copy(b.heating, b.heating_candidate);
            gas.cuda_gas->commit_device();
            aggregate();
            const int count = int(std::max(
                {solid.macro_cells.n, solid.macro_edges.n, gas.compartments_a.n, gas.channel_state.n}));
            batch_pack_sample<<<work_blocks(count), step.work_threads>>>(
                s, b.samples.p, b.header_bytes(), b.sample_bytes, solid.macro_cells.n, solid.macro_cells.p,
                solid.macro_edges.n, solid.macro_edges.p, gas.compartments_a.n, gas.compartments_a.p,
                gas.channel_state.n, gas.channel_state.p, b.heating.n, b.heating.p);
            batch_commit_clock<<<1, 1>>>(s, scenario.settings.minimum_dt_s, solid.thermal_mc);
        });
        loop.capture([&] { batch_continue<<<1, 1>>>(s, b.run); });
        root.capture([&] {
            check(cudaMemcpyAsync(b.samples.p, s, sizeof(DeviceBatchState), cudaMemcpyDeviceToDevice),
                  "batch result");
            if (b.heating.n)
                check(cudaMemcpyAsync(b.samples.p + sizeof(DeviceBatchState), b.heating.p,
                                      b.heating.n * sizeof(HeatingProtocolState), cudaMemcpyDeviceToDevice),
                      "batch controllers");
        });
        check(cudaGraphInstantiate(&b.executable, b.graph, 0), "batch graph instantiate");
        step.capturing_batch = false;
    } catch (...) {
        restore_prefix_inputs();
        step.capturing_batch = false;
        step.batch.reset();
        throw;
    }
}

bool CudaSolver::supports_device_batch() const {
    const auto& p = *impl_;
    // Adaptive global transport uses host decisions between CUDA stages.
    return !p.scenario.gas_model.global_endpoint_max_stages && p.scenario.gas_model.split_transport &&
           p.gas.cuda_gas && p.gas.cuda_gas->colored_kawasaki() && p.gas.compartments_a.n &&
           p.gas.channels.n && p.scenario.gas_model.cuda_batched_transport;
}

BatchObservation CudaSolver::advance_device_batch(double time, double end, unsigned maximum_steps,
                                                  double safety, const RuntimeParameters& runtime,
                                                  const std::vector<HeatingProtocolState>& heating) {
    auto& p = *impl_;
    if (!supports_device_batch() || p.step.prepared || p.mechanics.prefix_inputs_active)
        throw std::logic_error("Device batch requires committed coupled Kawasaki state");
    if (!std::isfinite(time) || !std::isfinite(end) || end <= time || !maximum_steps ||
        heating.size() != p.scenario.heating_protocols.size() || !std::isfinite(safety) || safety <= 0. ||
        safety > 1.)
        throw std::invalid_argument("Invalid device batch controls");
    for (double x : {runtime.max_dt_s, runtime.interface_conductance_scale,
                     runtime.ambient_conductance_scale, runtime.damage_rate_scale,
                     runtime.runaway_power_scale})
        if (!std::isfinite(x) || x < 0.)
            throw std::invalid_argument("Invalid device batch runtime");
    if (runtime.max_dt_s <= 0. || runtime.max_dt_s < p.scenario.settings.minimum_dt_s)
        throw std::invalid_argument("Device batch max_dt_s violates minimum_dt_s");
    const auto matches = [&](const DeviceBatchExecution& b) {
        const auto& r = b.runtime;
        return b.safety == safety && r.max_dt_s == runtime.max_dt_s &&
               r.interface_conductance_scale == runtime.interface_conductance_scale &&
               r.ambient_conductance_scale == runtime.ambient_conductance_scale &&
               r.damage_rate_scale == runtime.damage_rate_scale &&
               r.runaway_power_scale == runtime.runaway_power_scale && r.modules == runtime.modules;
    };
    const auto started = std::chrono::steady_clock::now();
    if (!p.step.batch || !matches(*p.step.batch))
        p.build_device_batch(time, safety, runtime, heating);
    auto& b = *p.step.batch;
    maximum_steps = std::min(maximum_steps, DeviceBatchExecution::maximum_samples);
    batch_start<<<1, 1>>>(b.clock.p, time, end, runtime.max_dt_s, maximum_steps, p.solid.heat_sequence);
    check(cudaGraphLaunch(b.executable, cudaStreamPerThread), "device batch launch");
    b.host.resize(b.header_bytes() + maximum_steps * b.sample_bytes);
    // The ONLY readback in the physical-step loop: all accepted observations
    // plus final status. No host callbacks or per-step synchronization nodes.
    check(cudaMemcpy(b.host.data(), b.samples.p, b.host.size(), cudaMemcpyDeviceToHost),
          "device batch observations");
    DeviceBatchState state{};
    std::memcpy(&state, b.host.data(), sizeof(state));
    if (state.steps > maximum_steps)
        throw std::runtime_error("Device batch observation overflow");
    p.solid.heat_sequence = state.heat_sequence;
    ++p.step.profiling.device_batch_launches;
    p.step.profiling.device_batch_steps += state.steps;
    p.step.profiling.fracture_gas_passes += state.gas_passes;
    p.step.profiling.prepare_s +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    p.step.profiling.coarse_floor_activations += state.floor_activations;
    p.step.profiling.split_step_retries += state.total_retries;
    p.step.profiling.floor_bounded_retries += state.floor_bounded_retries;
    p.step.profiling.aligned_short_steps += state.aligned_short_steps;
    if (state.minimum_regular_step > 0. && (p.step.profiling.minimum_regular_step_s == 0. ||
                                            state.minimum_regular_step < p.step.profiling.minimum_regular_step_s))
        p.step.profiling.minimum_regular_step_s = state.minimum_regular_step;
    BatchObservation out;
    out.heating.resize(b.heating.n);
    if (b.heating.n)
        std::memcpy(out.heating.data(), b.host.data() + sizeof(state),
                    b.heating.n * sizeof(HeatingProtocolState));
    out.steps.resize(state.steps);
    for (unsigned k = 0; k < state.steps; ++k) {
        const auto* record = b.host.data() + b.header_bytes() + k * b.sample_bytes;
        BatchSampleHeader header{};
        std::memcpy(&header, record, sizeof(header));
        record += sizeof(header);
        auto& v = out.steps[k];
        v.time_s = header.time;
        v.dt_s = header.dt;
        const auto unpack = [&](auto& values, std::size_t count) {
            using T = typename std::decay_t<decltype(values)>::value_type;
            values.resize(count);
            if (count)
                std::memcpy(values.data(), record, count * sizeof(T));
            record += count * sizeof(T);
        };
        unpack(v.cells, p.solid.macro_cells.n);
        unpack(v.interfaces, p.solid.macro_edges.n);
        unpack(v.gas_temperature_k, p.gas.compartments_a.n);
        unpack(v.channels, p.gas.channel_state.n);
        unpack(v.heating, b.heating.n);
    }
    if (state.error) {
        out.error = "Device batch stopped before committing failed step at t=" + std::to_string(state.time) +
                    "; control=" + std::to_string(state.error) +
                    "; flags=" + std::to_string(state.failed.invalid);
        if (state.failed.invalid & 2u)
            out.error += p.failed_gas_report(state.time, state.failed.dt);
        if (state.failed.gas_error) {
            try {
                p.gas.cuda_gas->check_error(state.failed.gas_error, p.gas.channel_next.p, state.duration);
            } catch (const std::exception& e) {
                out.error += "; " + std::string(e.what());
            }
        }
    }
    return out;
}
