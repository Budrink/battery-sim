// Explicit diagnostic counters and profiling readback.
// Included by the owning .cu translation unit; not a standalone header.

void CudaGasTransport::statistics(SolverProfile& profile) const {
    profile.kawasaki_events = profile.kawasaki_tail_updates = profile.gas_batches =
        profile.gas_limited_batches = 0;
    profile.gas_last_mc_saturated_visits = 0;
    profile.gas_last_mc_transport_sweeps = profile.gas_last_mc_requested_sweeps = 0;
    const auto& p = *impl_;
    if(p.regions)p.regions->trace();
    std::vector<kg::Clock> clocks(p.committed.n);
    if (!clocks.empty())
        checked(cudaMemcpy(clocks.data(), p.committed.p, clocks.size() * sizeof(kg::Clock),
                           cudaMemcpyDeviceToHost));
    for (const auto& c : clocks) {
        profile.kawasaki_events += c.events;
        profile.kawasaki_tail_updates += c.tails;
        profile.gas_batches += c.batches;
        profile.gas_limited_batches += c.limited_batches;
    }
    if (p.model.cuda_deterministic_transport || p.model.cuda_network_transport) {
        batched_gas::Control control{};
        checked(cudaMemcpy(&control, p.batch_control.p, sizeof(control), cudaMemcpyDeviceToHost));
        profile.deterministic_pressure_gap_pa = control.last_max_pressure_gap_pa;
        profile.gas_last_reaction_intervals = control.reaction_intervals;
        profile.gas_last_mc_saturated_visits = control.mc_saturated_visits;
        profile.gas_endpoint_iterations = control.finite_endpoint_iterations;
        profile.gas_last_mc_transport_sweeps = control.mc_transport_sweeps;
        profile.gas_last_mc_requested_sweeps = control.mc_requested_sweeps;
        profile.gas_max_local_reactor_iterations = control.max_local_reactor_iterations;
        profile.gas_last_reaction_step_s = control.accepted_reaction_step;
        profile.gas_last_pressure_iterations = control.averaged_pressure_used;
        profile.gas_pressure_pattern_attempts += control.pressure_pattern_attempts;
        profile.gas_pressure_pattern_accepted += control.pressure_pattern_accepted;
        profile.gas_last_mixing_iterations = control.mixing_iterations;
        profile.gas_last_mixing_residual = control.mixing_residual;
        profile.gas_last_mixing_raw_residual = control.mixing_raw_residual;
        if (p.model.averaged_network_transport) {
            profile.gas_averaged_min_scale =
                std::min(profile.gas_averaged_min_scale, control.averaged_min_scale);
            profile.gas_averaged_windows += control.averaged_windows;
            profile.gas_averaged_limited_windows += control.averaged_limited_windows;
            profile.gas_averaged_entropy_backtracks += control.averaged_entropy_backtracks;
        }
    }
}
