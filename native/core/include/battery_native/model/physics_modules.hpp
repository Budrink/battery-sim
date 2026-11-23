#pragma once

namespace battery {

// Explicit, zero-overhead physics-module switches.
// Passed by value inside RuntimeParameters (CUDA kernel constant bank c[0x0]),
// so all 32 lanes in every warp evaluate identical uniform branches (BRA.U) with
// zero warp divergence, zero virtual dispatch, and zero extra global memory reads.
struct PhysicsModules {
    bool joule_heating = true;         // Irreversible ohmic dissipation (I^2 * R)
    bool rc_relaxation = true;         // 1-RC Thevenin polarization relaxation (false -> pure DC R_tot)
    bool peltier_entropy = true;       // Reversible entropic Peltier heat (I * T * dU_oc/dT) & thermal EMF
    bool temperature_impedance = true; // Arrhenius / tabular R(T) response (false -> frozen R(T_ref))
    bool soc_impedance = true;         // Tabular R(SOC) log-impedance response (false -> frozen R(SOC_ref))
    bool charge_aging = true;          // Charge-throughput R1 aging, Bc polarization & product R penalty
    bool internal_short = true;        // Internal short-circuit (ISC) electrical reserve discharge
    bool solid_runaway = true;         // Solid-phase R1/R2 thermal runaway & volatile boiling
    bool gas_combustion = true;        // Vented gas oxidation / flame reaction (R3)

    constexpr bool all_enabled() const noexcept {
        return joule_heating && rc_relaxation && peltier_entropy && temperature_impedance &&
               soc_impedance && charge_aging && internal_short && solid_runaway && gas_combustion;
    }

    constexpr bool operator==(const PhysicsModules&) const noexcept = default;
};

} // namespace battery
