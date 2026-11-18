// Mechanical load history only. Never replaces pressure in EOS or mass flux.
__global__ void shell_pressure_history_kernel(int count, const GasState* gas,
                                               const double* old, double* next,
                                               DeviceScalar dt_input, double tau) {
    const double dt = dt_input;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        next[i] = old ? advance_shell_pressure(old[i], gas[i].pressure_pa, dt, tau)
                      : gas[i].pressure_pa;
}
