// Readback and packing of committed state for observers, not evolution.
// Included by the owning .cu translation unit; not a standalone header.

void CudaSolver::download_macros(std::vector<CellState>& cells, std::vector<InterfaceState>& edges) {
    impl_->macro_cells.download(cells);
    impl_->macro_edges.download(edges);
}
void CudaSolver::download_step_observations(std::vector<CellState>& cells, std::vector<InterfaceState>& edges,
                                            std::vector<double>& gas, std::vector<ChannelObservation>& channels) {
    auto& p = *impl_;
    const ObservationLayout layout{p.macro_cells.n, p.macro_edges.n, p.gas_a.n, p.channel_state.n};
    if (!p.step_observations) {
        p.step_observations = std::make_unique<Buffer<unsigned char>>(layout.bytes());
        p.host_observations.resize(layout.bytes());
    }
    auto* data = p.step_observations->p;
    const int count = int(std::max({layout.cells, layout.edges, layout.gas, layout.channels}));
    if (count)
        pack_step_observations<<<(count+127)/128, 128>>>(int(layout.cells), p.macro_cells.p,
            reinterpret_cast<CellState*>(data), int(layout.edges), p.macro_edges.p,
            reinterpret_cast<InterfaceState*>(data+layout.edge_offset()), int(layout.gas), p.gas_a.p,
            reinterpret_cast<double*>(data+layout.gas_offset()), int(layout.channels), p.channel_state.p,
            reinterpret_cast<ChannelObservation*>(data+layout.channel_offset()));
    p.step_observations->download(p.host_observations);
    cells.resize(layout.cells); edges.resize(layout.edges); gas.resize(layout.gas); channels.resize(layout.channels);
    const auto copy = [&](void* target, std::size_t offset, std::size_t size) {
        if (size) std::memcpy(target, p.host_observations.data()+offset, size);
    };
    copy(cells.data(), 0, cells.size()*sizeof(CellState));
    copy(edges.data(), layout.edge_offset(), edges.size()*sizeof(InterfaceState));
    copy(gas.data(), layout.gas_offset(), gas.size()*sizeof(double));
    copy(channels.data(), layout.channel_offset(), channels.size()*sizeof(ChannelObservation));
}
void CudaSolver::download_field(std::vector<ThermalState>& state) const {
    impl_->state_a.download(state);
}
void CudaSolver::download_electrical_states(std::vector<ElectricalState>& state) const {
    impl_->electrical_a.download(state);
}
void CudaSolver::download_shell_states(std::vector<ShellDamageState>& state) const {
    if (impl_->shell_damage) {
        state.resize(impl_->volumes.n);
        check(cudaMemcpy(state.data(),impl_->shell_damage->p,state.size()*sizeof(ShellDamageState),
                         cudaMemcpyDeviceToHost),"coarse shell observations");
    }
    else
        state.clear();
}
void CudaSolver::download_shell_pressure_history(std::vector<double>& pressure) const {
    impl_->shell_pressure_a->download(pressure);
}
void CudaSolver::download_link_states(std::vector<InterfaceState>& state) const {
    impl_->edge_state.download(state);
}
