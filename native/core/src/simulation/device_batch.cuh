// Reusable GPU control graph. The host defines operators once; device handles
// choose retries, mechanical substeps and transaction commits on every replay.
#include "device_batch_kernels.cuh"

void CudaSolver::Impl::build_device_batch(double time, double safety, const RuntimeParameters& runtime,
                                          const std::vector<HeatingProtocolState>& heating) {
    batch.reset();
    // One-time setup/readback, not part of the graph's physical-step loop.
    propose_gas_transport(time);
    select_solid_step(time, runtime.max_dt_s, safety, runtime);
    const ObservationLayout layout{macro_cells.n, macro_edges.n, gas_a.n, channel_state.n};
    batch = std::make_unique<DeviceBatchExecution>(scenario.heating_protocols.size(),
        sizeof(BatchSampleHeader)+layout.bytes()+scenario.heating_protocols.size()*sizeof(HeatingProtocolState), runtime, safety);
    auto& b = *batch;
    std::vector<HeatingControlLaw> laws;
    for (const auto& h : scenario.heating_protocols) laws.push_back(heating_control_law(h));
    b.heaters.upload(laws); b.heating.upload(heating);
    auto* s = b.clock.p;
    const DeviceScalar interval(runtime.max_dt_s, &s->interval);
    const DeviceScalar duration(runtime.max_dt_s, &s->duration);
    capturing_batch = true;
    try {
        GraphSequence root(b.graph);
        root.capture([&] { batch_continue<<<1, 1>>>(s, b.run); });
        auto loop = root.conditional(b.run, cudaGraphCondTypeWhile);
        loop.capture([&] {
            if (b.heaters.n)
                batch_heaters<<<work_blocks(b.heaters.n), work_threads>>>(b.heaters.n, b.heaters.p,
                    b.heating.p, b.heating_candidate.p, macro_cells.p, materials.p, heater_voltage_points->p, s);
            batch_begin_step<<<1, 1>>>(s, b.retry);
        });
        auto proposal = loop.conditional(b.retry, cudaGraphCondTypeWhile);
        proposal.capture([&] {
            begin_prefix_inputs();
            propose_gas_transport(time);
            select_solid_step(time, runtime.max_dt_s, safety, runtime);
            select_gas_step(time, safety, runtime);
            if (fracture_active) {
                const FractureLookahead lookahead{dt.p, hard_dt.p, DeviceScalar(runtime.max_dt_s, &s->cap),
                                                 scenario.settings.minimum_dt_s, runtime.damage_rate_scale};
                check(cudaMemsetAsync(fracture_active->p, 0, sizeof(int)), "batch fracture activity");
                stochastic_fracture_activity_kernel<<<work_blocks(volumes.n), work_threads>>>(
                    volumes.n, shell_patches->p, channels.p, shell_damage->p, gas_a.p,
                    mechanical_pressure(), lookahead, fracture_active->p);
                if (fracture_pixels)
                    pixel_activity_kernel<<<work_blocks(fracture_pixels->n),work_threads>>>(
                        pixel_view(),gas_a.p,mechanical_pressure(),lookahead,fracture_active->p);
            }
            const double batch_heat_limit = (thermal_mc && heat_sweep_blocks &&
                scenario.gas_model.coupled_transport_interval_s > thermal_step_limit)
                ? scenario.gas_model.coupled_transport_interval_s
                : thermal_step_limit;
            batch_select_before<<<1, 1>>>(s, dt.p, hard_dt.p, scenario.settings.minimum_dt_s,
                fracture_active ? fracture_active->p : nullptr, bool(prefix_solid), batch_heat_limit,
                b.first_valid, b.retry);
        });
        auto leading = proposal.conditional(b.first_valid, cudaGraphCondTypeIf);
        leading.capture([&] {
            if (prefix_solid) {
                apply_leading_shell(time, runtime);
                propose_gas_transport(time);
                select_solid_step(time, runtime.max_dt_s, safety, runtime);
                select_gas_step(time, safety, runtime);
            }
            const double batch_heat_limit = (thermal_mc && heat_sweep_blocks &&
                scenario.gas_model.coupled_transport_interval_s > thermal_step_limit)
                ? scenario.gas_model.coupled_transport_interval_s
                : thermal_step_limit;
            batch_select_after<<<1, 1>>>(s, dt.p, hard_dt.p, scenario.settings.minimum_dt_s,
                                         batch_heat_limit, b.retry);
        });
        loop.capture([&] { batch_proposal_ready<<<1, 1>>>(s, b.proposal_valid); });
        auto candidate = loop.conditional(b.proposal_valid, cudaGraphCondTypeIf);
        candidate.capture([&] {
            prepare_thermal_candidate(time, runtime);
            gas_channel_kernel<<<work_blocks(channels.n), work_threads>>>(
                channels.n, channels.p, channel_state.p, channel_next.p, gas_stage->p, macro_cells.p,
                scenario.gas_model, device_time(time), gas_config.p, gas_channels_rows->view(),
                channel_mass_cap.p, state_b.p, volumes.p, materials.p, mechanical_pressure());
            batch_mass_begin<<<1, 1>>>(s);
            const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
            cuda_gas->prepare(gas_stage->p, gas_b.p, state_b.p, channel_next.p, interval, false, true,
                              runtime.modules.gas_combustion);
            equilibrate(state_b.p, gas_b.p, solid_speed);
            batch_mass_next<<<1, 1>>>(s, dt.p, b.mass);
        });
        auto mass = candidate.conditional(b.mass, cudaGraphCondTypeWhile);
        mass.capture([&] {
            const double solid_speed = runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.;
            if (prefix_solid) apply_leading_shell(time, runtime, state_b.p, gas_b.p, channel_next.p);
            gas_channel_kernel<<<work_blocks(channels.n), work_threads>>>(
                channels.n, channels.p, channel_next.p, channel_next.p, gas_b.p, macro_cells.p,
                scenario.gas_model, device_time(time), gas_config.p, gas_channels_rows->view(),
                channel_mass_cap.p, state_b.p, volumes.p, materials.p, mechanical_pressure());
            cuda_gas->prepare(gas_b.p, gas_stage->p, state_b.p, channel_next.p, interval, true, true,
                              runtime.modules.gas_combustion);
            equilibrate(state_b.p, gas_stage->p, solid_speed);
            check(cudaMemcpyAsync(gas_b.p, gas_stage->p, gas_b.n*sizeof(GasState), cudaMemcpyDeviceToDevice), "batch mass state");
            batch_mass_next<<<1, 1>>>(s, dt.p, b.mass);
        });
        candidate.capture([&] {
            if (channels.n)
                interval_mass_flow_kernel<<<work_blocks(channels.n), work_threads>>>(
                    channels.n, channel_state.p, channel_next.p, duration);
            equilibrate(state_b.p, gas_b.p, runtime.modules.solid_runaway ? runtime.runaway_power_scale : 0.);
            if (film_aging_ids && film_aging_ids->n)
                finalize_film_aging_kernel<<<work_blocks(film_aging_ids->n), work_threads>>>(
                    film_aging_ids->n, film_aging_ids->p, volumes.p, materials.p, state_a.p, state_b.p,
                    runtime, device_time(time), dt.p);
            if (gas_a.n && mass_bindings)
                mixture_aging_kernel<<<work_blocks(gas_a.n), work_threads>>>(gas_a.n, mass_bindings->p,
                    volumes.p, materials.p, state_a.p, state_b.p, runtime, device_time(time), dt.p);
            close_and_validate_candidate(time, runtime);
            batch_check<<<1, 1>>>(s, result.p, scenario.settings.minimum_dt_s, b.commit);
        });
        // Host pointer restoration only sets the addresses captured below.
        // Failed proposals never reach this commit body on the GPU.
        restore_prefix_inputs();
        auto commit = candidate.conditional(b.commit, cudaGraphCondTypeIf);
        commit.capture([&] {
            shell_pressure_history_kernel<<<work_blocks(gas_a.n), work_threads>>>(
                gas_a.n, gas_b.p, shell_pressure_a->p, shell_pressure_b->p,
                duration, scenario.gas_model.shell_pressure_average_s);
            const auto copy = [&](auto& to, const auto& from) {
                using T = std::remove_pointer_t<decltype(to.p)>;
                if (to.n) check(cudaMemcpyAsync(to.p, from.p, to.n*sizeof(T), cudaMemcpyDeviceToDevice), "batch commit");
            };
            copy(state_a, state_b); copy(gas_a, gas_b); copy(edge_state, edge_next);
            copy(channel_state, channel_next);
            if (shell_damage) copy(*shell_damage, *shell_next);
            copy(electrical_potential_a, electrical_potential_b); copy(electrical_a, electrical_b);
            copy(*shell_pressure_a, *shell_pressure_b);
            copy(b.heating, b.heating_candidate);
            cuda_gas->commit_device();
            aggregate();
            const int count = int(std::max({macro_cells.n, macro_edges.n, gas_a.n, channel_state.n}));
            batch_pack_sample<<<work_blocks(count), work_threads>>>(s, b.samples.p, b.header_bytes(), b.sample_bytes,
                macro_cells.n, macro_cells.p, macro_edges.n, macro_edges.p, gas_a.n, gas_a.p,
                channel_state.n, channel_state.p, b.heating.n, b.heating.p);
            batch_commit_clock<<<1, 1>>>(s, scenario.settings.minimum_dt_s, thermal_mc);
        });
        loop.capture([&] { batch_continue<<<1, 1>>>(s, b.run); });
        root.capture([&] {
            check(cudaMemcpyAsync(b.samples.p, s, sizeof(DeviceBatchState), cudaMemcpyDeviceToDevice), "batch result");
            if (b.heating.n) check(cudaMemcpyAsync(b.samples.p+sizeof(DeviceBatchState), b.heating.p,
                b.heating.n*sizeof(HeatingProtocolState), cudaMemcpyDeviceToDevice), "batch controllers");
        });
        check(cudaGraphInstantiate(&b.executable, b.graph, 0), "batch graph instantiate");
        capturing_batch = false;
    } catch (...) {
        restore_prefix_inputs(); capturing_batch = false; batch.reset(); throw;
    }
}

bool CudaSolver::supports_device_batch() const {
    const auto& p = *impl_;
    // Adaptive global transport uses host decisions between CUDA stages.
    return !p.scenario.gas_model.global_endpoint_max_stages &&
        p.scenario.gas_model.split_transport && p.cuda_gas && p.cuda_gas->colored_kawasaki() &&
        p.gas_a.n && p.channels.n && p.scenario.gas_model.cuda_batched_transport;
}

BatchObservation CudaSolver::advance_device_batch(double time, double end, unsigned maximum_steps,
        double safety, const RuntimeParameters& runtime, const std::vector<HeatingProtocolState>& heating) {
    auto& p = *impl_;
    if (!supports_device_batch() || p.prepared || p.prefix_inputs_active)
        throw std::logic_error("Device batch requires committed coupled Kawasaki state");
    if (!std::isfinite(time) || !std::isfinite(end) || end <= time || !maximum_steps ||
        heating.size() != p.scenario.heating_protocols.size() || !std::isfinite(safety) || safety <= 0. || safety > 1.)
        throw std::invalid_argument("Invalid device batch controls");
    for (double x : {runtime.max_dt_s, runtime.interface_conductance_scale, runtime.ambient_conductance_scale,
                     runtime.damage_rate_scale, runtime.runaway_power_scale})
        if (!std::isfinite(x) || x < 0.) throw std::invalid_argument("Invalid device batch runtime");
    if (runtime.max_dt_s <= 0. || runtime.max_dt_s < p.scenario.settings.minimum_dt_s)
        throw std::invalid_argument("Device batch max_dt_s violates minimum_dt_s");
    const auto matches = [&](const DeviceBatchExecution& b) {
        const auto& r = b.runtime;
        return b.safety == safety && r.max_dt_s == runtime.max_dt_s &&
            r.interface_conductance_scale == runtime.interface_conductance_scale &&
            r.ambient_conductance_scale == runtime.ambient_conductance_scale &&
            r.damage_rate_scale == runtime.damage_rate_scale &&
            r.runaway_power_scale == runtime.runaway_power_scale &&
            r.modules == runtime.modules;
    };
    const auto started = std::chrono::steady_clock::now();
    if (!p.batch || !matches(*p.batch)) p.build_device_batch(time, safety, runtime, heating);
    auto& b = *p.batch;
    maximum_steps = std::min(maximum_steps, DeviceBatchExecution::maximum_samples);
    batch_start<<<1, 1>>>(b.clock.p, time, end, runtime.max_dt_s, maximum_steps, p.heat_sequence);
    check(cudaGraphLaunch(b.executable, cudaStreamPerThread), "device batch launch");
    b.host.resize(b.header_bytes()+maximum_steps*b.sample_bytes);
    // The ONLY readback in the physical-step loop: all accepted observations
    // plus final status. No host callbacks or per-step synchronization nodes.
    check(cudaMemcpy(b.host.data(), b.samples.p, b.host.size(), cudaMemcpyDeviceToHost), "device batch observations");
    DeviceBatchState state{};
    std::memcpy(&state, b.host.data(), sizeof(state));
    if (state.steps > maximum_steps) throw std::runtime_error("Device batch observation overflow");
    p.heat_sequence = state.heat_sequence;
    ++p.profiling.device_batch_launches;
    p.profiling.device_batch_steps += state.steps;
    p.profiling.fracture_gas_passes += state.gas_passes;
    p.profiling.prepare_s += std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    p.profiling.coarse_floor_activations += state.floor_activations;
    p.profiling.split_step_retries += state.total_retries;
    p.profiling.floor_bounded_retries += state.floor_bounded_retries;
    p.profiling.aligned_short_steps += state.aligned_short_steps;
    if (state.minimum_regular_step > 0. && (p.profiling.minimum_regular_step_s == 0. ||
                                           state.minimum_regular_step < p.profiling.minimum_regular_step_s))
        p.profiling.minimum_regular_step_s = state.minimum_regular_step;
    BatchObservation out;
    out.heating.resize(b.heating.n);
    if (b.heating.n) std::memcpy(out.heating.data(), b.host.data()+sizeof(state), b.heating.n*sizeof(HeatingProtocolState));
    out.steps.resize(state.steps);
    for (unsigned k = 0; k < state.steps; ++k) {
        const auto* record = b.host.data()+b.header_bytes()+k*b.sample_bytes;
        BatchSampleHeader header{};
        std::memcpy(&header, record, sizeof(header)); record += sizeof(header);
        auto& v = out.steps[k]; v.time_s = header.time; v.dt_s = header.dt;
        const auto unpack = [&](auto& values, std::size_t count) {
            using T = typename std::decay_t<decltype(values)>::value_type;
            values.resize(count);
            if (count) std::memcpy(values.data(), record, count*sizeof(T));
            record += count*sizeof(T);
        };
        unpack(v.cells, p.macro_cells.n); unpack(v.interfaces, p.macro_edges.n);
        unpack(v.gas_temperature_k, p.gas_a.n); unpack(v.channels, p.channel_state.n);
        unpack(v.heating, b.heating.n);
    }
    if (state.error) {
        out.error = "Device batch stopped before committing failed step at t="+std::to_string(state.time)+
            "; control="+std::to_string(state.error)+"; flags="+std::to_string(state.failed.invalid);
        if (state.failed.invalid & 2u)
            out.error += p.failed_gas_report(state.time, state.failed.dt);
        if (state.failed.gas_error) {
            try { p.cuda_gas->check_error(state.failed.gas_error, p.channel_next.p, state.duration); }
            catch (const std::exception& e) { out.error += "; "+std::string(e.what()); }
        }
    }
    return out;
}
