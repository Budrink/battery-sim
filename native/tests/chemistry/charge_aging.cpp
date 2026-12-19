#include "battery_native/chemistry/conversion.hpp"
#include "battery_native/electrical/external_aging.hpp"
#include "battery_native/electrical/joule.hpp"
#ifdef CHARGE_AGING_CUDA
#include "battery_native/simulation/simulation.hpp"
#endif
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace battery;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void close(double a, double b, double tolerance, const char* message) {
    require(std::abs(a-b) <= tolerance, message);
}
ConversionLaw chemistry() {
    ConversionLaw c; c.enabled=true; c.mass_kg=.004;
    c.degradation_rate_per_s=c.reaction_rate_per_s=0.;
    c.full_charge_energy_j=100.; c.net_heat_j_per_kg=200000.;
    c.charge_degradation_per_nominal_charge=.2; // synthetic stress coefficient, NOT a battery fit
    return c;
}
ThermalState fresh(const ConversionLaw& c) {
    ThermalState s; s.temperature_k=300.; s.reactant_kg=.6*c.mass_kg;
    s.healthy_charged_kg=s.activated_kg=.4*c.mass_kg;
    s.precursor_charge_energy_j=.4*c.full_charge_energy_j; return s;
}
void analytical() {
    auto c=chemistry(); ElectricalLaw e; e.enabled=true; e.nominal_capacity_coulomb=10.;
    GasModel g; g.reference_temperature_k=300.;
    const double r=charge_degradation_rate(c,e,2.);
    for (int subdivisions: {1,7,100}) {
        auto s=fresh(c);const double initial_energy=conversion_chemical(c,s);
        double heat=0.;const double dt=5./subdivisions;
        for(int i=0;i<subdivisions;++i) heat+=advance_conversion(c,g,s,1.,dt,0.,i*dt,0.,r);
        close(s.degraded_mass_kg/c.mass_kg,-std::expm1(-.2),1e-14,"Exact throughput aging / partition invariance");
        close(s.reactant_kg+s.activated_kg+s.residue_kg,c.mass_kg,1e-15,"Aging mass conservation");
        close(conversion_chemical(c,s),initial_energy,1e-10,"Aging created or lost chemical energy");
        close(heat,0.,0.,"Charge aging directly generated heat");
        require(available_precursor_mass(s)>0.,"Charge aging did not feed R2 precursor");
    }
    close(charge_degradation_rate(c,e,-2.),0.,0.,"Discharge ages or heals the charge branch");
    close(charge_degradation_rate(c,e,0.),0.,0.,"Rest activates charge aging");
    auto s=fresh(c);c.charge_degradation_per_nominal_charge=1e-4;
    advance_conversion(c,g,s,1.,5.,1.,0.,0.,charge_degradation_rate(c,e,2.));
    require(s.degraded_mass_kg/c.mass_kg<1e-4,"Small coefficient must not noticeably age a fresh cell in one charge");
    c=chemistry(); c.charge_degradation_per_nominal_charge=0.;s=fresh(c);
    advance_conversion(c,g,s,1.,5000.,1.,0.,0.,charge_degradation_rate(c,e,100.));
    close(s.degraded_mass_kg,0.,0.,"Disabled default changes old profiles");
    // Crosses zero: the integral of positive current is 1 C, NOT net zero or 2 C absolute.
    CurrentPoint points[]{{0.,-2.},{2.,2.}};
    close(positive_current_integral(e,{points,2},0.,2.),1.,1e-15,"Positive throughput across reversal");
    // Shared R1/R2 stock, finite yield and charge budget must still close together.
    c=chemistry();c.precursor_yield=.7;c.reaction_rate_per_s=.3;c.reaction_activation_j_per_mol=0.;
    c.degradation_rate_per_s=.01;c.degradation_activation_j_per_mol=0.;s=fresh(c);
    const double before=conversion_chemical(c,s);
    const double heat=advance_conversion(c,g,s,1.,2.,1.,0.,.02,r);
    close(before+s.electrical_chemical_input_j,conversion_chemical(c,s)+s.sterilized_chemical_j+heat,1e-9,"Coupled chemical ledger");
    close(s.reactant_kg+s.activated_kg+s.residue_kg,c.mass_kg,1e-15,"Coupled material ledger");

    // Layer 2 decomposed cyclic aging & external aging laws
    {
        CyclicAgingLaw law;
        law.enabled = true;
        law.sei_prefactor = 0.00148;
        law.sei_exponent = 0.55;
        law.knee_cycles = 5000.;
        law.knee_exponent = 3.4;
        law.cold_plating_temp_k = 289.;
        law.cold_plating_rate_per_c = 0.55;
        law.cold_plating_activation_j_per_mol = 52000.;
        law.lam_base_fraction = 0.135;
        law.electrolyte_base_fraction = 0.08;
        law.knee_electrolyte_fraction = 0.62;
        law.electrolyte_r_growth_multiplier = 3.8;

        double x_sei = 0., x_knee = 0., plat_step = 0.;
        DegradationBreakdown bd{};
        // Warm cycling: zero plating, exact conservation
        for (int k = 0; k < 2000; ++k) {
            const double soh = advance_cyclic_aging_decomposed(law, x_sei, x_knee, bd, 1.0, 318.15, 0.5, true, &plat_step);
            close(bd.total(), 1.0 - soh, 1e-12, "Decomposed warm aging must conserve 1 - SOH");
            close(plat_step, 0., 0., "Warm cycling must not trigger cold lithium plating");
        }
        require(bd.sei > 0. && bd.electrolyte > 0. && bd.lam > 0., "Warm aging must populate SEI/Electrolyte/LAM");

        // Cold charging: positive lithium plating; cold discharge: zero plating
        double x_sei_c = 0., x_knee_c = 0.;
        DegradationBreakdown bd_c{};
        const double soh_cold = advance_cyclic_aging_decomposed(law, x_sei_c, x_knee_c, bd_c, 1.0, 275.15, 0.5, true, &plat_step);
        close(bd_c.total(), 1.0 - soh_cold, 1e-12, "Decomposed cold aging must conserve 1 - SOH");
        require(plat_step > 0. && bd_c.plating > 0., "Cold charging must accumulate lithium plating");
        advance_cyclic_aging_decomposed(law, x_sei_c, x_knee_c, bd_c, 1.0, 275.15, 0.5, false, &plat_step);
        close(plat_step, 0., 0., "Cold discharging must not plate metallic lithium");

        // Temperature-coupled high-C room-temperature lithium plating C > C_crit(T)
        {
            CyclicAgingLaw hi_c = law;
            hi_c.activation_energy_j_per_mol = 22000.;
            hi_c.knee_cycles = 13500.;
            hi_c.knee_exponent = 3.0;
            hi_c.high_c_plating_onset_c_ref = 1.15;
            hi_c.high_c_plating_activation_j_per_mol = 36000.;
            hi_c.high_c_plating_rate = 4.2;
            hi_c.high_c_plating_exponent = 1.5;
            hi_c.plating_knee_gain = 3.0;

            double xs1 = 0., xk1 = 0., xs3_25 = 0., xk3_25 = 0., xs3_45 = 0., xk3_45 = 0.;
            DegradationBreakdown bd1{}, bd3_25{}, bd3_45{};
            double soh1 = 1., soh3_25 = 1., soh3_45 = 1.;
            for (int k = 0; k < 500; ++k) {
                double p1 = 0., p3_25 = 0., p3_45 = 0.;
                soh1 = advance_cyclic_aging_decomposed(hi_c, xs1, xk1, bd1, 0.5, 298.15, 1.0, true, &p1);
                soh1 = advance_cyclic_aging_decomposed(hi_c, xs1, xk1, bd1, 0.5, 298.15, 1.0, false, nullptr);
                close(p1, 0., 0., "1C <= C_crit(25 C) must not trigger high-C plating");

                soh3_25 = advance_cyclic_aging_decomposed(hi_c, xs3_25, xk3_25, bd3_25, 0.5, 298.15, 3.0, true, &p3_25);
                double p_dis = 0.;
                soh3_25 = advance_cyclic_aging_decomposed(hi_c, xs3_25, xk3_25, bd3_25, 0.5, 298.15, 3.0, false, &p_dis);
                require(p3_25 > 0., "3C > C_crit(25 C) charging must trigger room-T high-C plating");
                close(p_dis, 0., 0., "3C discharging must not trigger lithium plating");

                soh3_45 = advance_cyclic_aging_decomposed(hi_c, xs3_45, xk3_45, bd3_45, 0.5, 318.15, 3.0, true, &p3_45);
                soh3_45 = advance_cyclic_aging_decomposed(hi_c, xs3_45, xk3_45, bd3_45, 0.5, 318.15, 1.0, false, nullptr);
            }
            close(bd1.total(), 1.0 - soh1, 1e-12, "High-C 1C conservation");
            close(bd3_25.total(), 1.0 - soh3_25, 1e-12, "High-C 3C @ 25C conservation");
            close(bd3_45.total(), 1.0 - soh3_45, 1e-12, "High-C 3C @ 45C conservation");
            require(bd3_25.plating > 0.05 && bd3_45.plating < bd3_25.plating * 0.1,
                    "Elevated temperature (45 C) must suppress high-C lithium plating vs 25 C");
            require(soh3_25 < soh1 && soh3_25 < soh3_45,
                    "3C @ 25 C plating must produce non-monotonic U-shaped fast-charge SOH vs 45 C");
        }

        // Continuous calendar aging (pure storage I = 0, T-monotonic, exact conservation & partition invariance)
        {
            CyclicAgingLaw cal = law;
            cal.calendar_prefactor = 0.00050;
            cal.calendar_exponent = 0.75;
            cal.calendar_activation_j_per_mol = 30500.;

            auto run_storage = [&](double temp_k, int steps) {
                double xc = 0.;
                DegradationBreakdown bd_cal{};
                const double total_s = 309.0 * 86400.0;
                const double dt_s = total_s / double(steps);
                double soh = 1.0;
                for (int k = 0; k < steps; ++k) {
                    soh = advance_calendar_aging_decomposed(cal, 0., 0., xc, bd_cal, dt_s, temp_k);
                }
                close(bd_cal.total(), 1.0 - soh, 1e-12, "Calendar storage must conserve 1 - SOH");
                close(bd_cal.plating, 0., 0., "Calendar storage must not produce lithium plating");
                close(bd_cal.lam, 0., 0., "Calendar storage must not produce mechanical LAM");
                require(bd_cal.sei > 0. && bd_cal.electrolyte > 0.,
                        "Calendar storage must split across SEI and electrolyte channels");
                return soh;
            };
            const double soh25_1 = run_storage(298.15, 1);
            const double soh25_309 = run_storage(298.15, 309);
            const double soh45 = run_storage(318.15, 309);
            const double soh60 = run_storage(333.15, 309);
            close(soh25_1, soh25_309, 1e-12, "Calendar aging must be exact under time-step partitioning");
            require(soh60 < soh45 && soh45 < soh25_309 && soh25_309 < 0.99,
                    "Calendar storage fade must increase monotonically with temperature");

            // Combined cyclic + calendar aging must conserve breakdown identically and fade faster than cyclic-only
            double xs_a = 0., xk_a = 0., xc_a = 0.;
            double xs_b = 0., xk_b = 0.;
            DegradationBreakdown bd_a{}, bd_b{};
            double soh_a = 1., soh_b = 1.;
            for (int k = 0; k < 500; ++k) {
                soh_a = advance_cyclic_aging_decomposed(cal, xs_a, xk_a, bd_a, 1.0, 318.15, 1.0, true, nullptr, &xc_a, 7200.0);
                soh_b = advance_cyclic_aging_decomposed(law, xs_b, xk_b, bd_b, 1.0, 318.15, 1.0, true);
            }
            close(bd_a.total(), 1.0 - soh_a, 1e-12, "Combined cyclic + calendar conservation");
            require(soh_a < soh_b, "Adding positive calendar_prefactor must increase capacity loss");

            // Calendar-only pre-aging dose inversion (sei_prefactor == 0, knee_cycles == 0)
            CyclicAgingLaw cal_only{};
            cal_only.enabled = true;
            cal_only.calendar_prefactor = 0.00050;
            cal_only.calendar_exponent = 0.75;
            double xs0 = 1., xk0 = 1., xc0 = 0.;
            initialize_cyclic_aging_dose(cal_only, 0.12, xs0, xk0, &xc0);
            close(xs0, 0., 0., "Calendar-only init must leave x_sei == 0");
            close(xk0, 0., 0., "Calendar-only init must leave x_knee == 0");
            close(evaluate_cyclic_aging_soh(cal_only, xs0, xk0, xc0), 0.88, 1e-12,
                  "Calendar-only init must exactly recover target SOH");
        }

        // Electrolyte dry-out accelerates effective conductivity degradation consistently
        ConversionLaw conv;
        conv.cyclic_aging = law;
        ElectricalLaw elec;
        elec.product_conductivity_ratio = 0.25;
        DegradationBreakdown bd_sei_only{};
        bd_sei_only.sei = 0.20;
        DegradationBreakdown bd_elec_heavy{};
        bd_elec_heavy.electrolyte = 0.20;
        require(effective_aged_conductivity_ratio(elec, conv, 0.20, bd_elec_heavy) <
                    effective_aged_conductivity_ratio(elec, conv, 0.20, bd_sei_only),
                "Electrolyte dry-out must reduce effective conductivity faster than pure SEI");

        // Busbar oxidation & dielectric fluid aging monotonic bounds
        BusbarOxidationLaw blaw;
        const double r_cool = advance_busbar_oxidation(blaw, 0., 298.15, 50., 360000., 7200., 0.);
        const double r_hot = advance_busbar_oxidation(blaw, 0., 323.15, 100., 360000., 7200., 15.);
        require(r_cool > 0. && r_hot > r_cool && r_hot <= blaw.max_resistance_ohm, "Busbar oxidation must grow monotonically with T/I");

        DielectricAgingLaw dlaw;
        const double a_cool = advance_dielectric_aging(dlaw, 0., 300.15, 7200.);
        const double a_hot = advance_dielectric_aging(dlaw, 0., 325.15, 7200.);
        require(a_cool > 0. && a_hot > a_cool && a_hot < 1.0, "Dielectric aging must grow monotonically with fluid T");
        require(dielectric_viscosity_multiplier(dlaw, a_hot, true) > 1.0, "Liquid viscosity must rise with aging");
        close(dielectric_viscosity_multiplier(dlaw, a_hot, false), 1.0, 0., "Gas viscosity multiplier must stay 1.0");
        require(dielectric_breakdown_kv(dlaw, 65.0, a_hot) < 65.0, "Dielectric BDV must drop with aging");

        // Aging + metallic Li-plating thermal-stability onset depression (Friesen 2016 / Kwak 2026)
        ConversionLaw tr;
        tr.enabled = true;
        tr.degradation_rate_per_s = 2.13e-4;
        tr.degradation_reference_k = 430.0;
        tr.degradation_activation_j_per_mol = 83557.67;
        tr.reaction_rate_per_s = 1.42e-2;
        tr.reaction_reference_k = 480.0;
        tr.reaction_activation_j_per_mol = 112469.52;
        close(compute_thermal_onset_shift_k(tr, 0.0, 0.0), 0.0, 1e-12, "Fresh cell must have zero T_onset shift");
        const double shift_sei = compute_thermal_onset_shift_k(tr, 0.24, 0.0);
        close(shift_sei, 9.6, 1e-9, "24% non-plating aging must give 9.6 K onset shift");
        const double shift_plt = compute_thermal_onset_shift_k(tr, 0.20, 0.12);
        close(shift_plt, 45.2, 1e-9, "12% plating + 8% SEI must give 45.2 K onset shift");
        const double shift_cap = compute_thermal_onset_shift_k(tr, 0.40, 0.30);
        close(shift_cap, tr.max_onset_shift_k, 1e-9, "Extreme plating must cap smoothly at max_onset_shift_k");

        ConversionLaw tr_aged = tr;
        tr_aged.thermal_onset_shift_k = shift_sei;
        ConversionLaw tr_plated = tr;
        tr_plated.thermal_onset_shift_k = shift_plt;
        const double t_probe = 390.0;
        require(degradation_rate(tr_aged, t_probe) > degradation_rate(tr, t_probe),
                "Aged cell must accelerate R1 decomposition at fixed T");
        require(degradation_rate(tr_plated, t_probe) > degradation_rate(tr_aged, t_probe),
                "Plated cell must accelerate R1 faster than non-plated aged cell");
        require(completion_rate(tr_plated, t_probe) > completion_rate(tr_aged, t_probe) &&
                    completion_rate(tr_aged, t_probe) > completion_rate(tr, t_probe),
                "R2 completion rate must increase strictly Fresh < Aged < Plated");
        // Reference-temperature floor guard (>= 300 K)
        close(shifted_reference_k(320.0, 65.0), 300.0, 1e-12, "Shifted reference temperature must respect 300 K floor");
    }
}
#ifdef CHARGE_AGING_CUDA
Scenario fixture(int divisions=1) {
    Scenario s;s.settings={.duration_s=2.,.max_dt_s=.1,.output_interval_s=.5,.stability_factor=.4};
    s.settings.minimum_dt_s=.005;s.gas_model.reference_temperature_k=300.;
    s.gas_model.coupled_gas_films=true;
    s.gas_model.split_transport=true;s.gas_model.cuda_network_transport=true;
    CellConfig b;b.id="charge-aging-test";b.dimensions_m={.02,.02,.02};
    b.thermal_divisions={divisions,divisions,divisions};b.heat_capacity_j_per_k=10.;b.initial_temperature_k=300.;
    b.conversion=chemistry();b.conversion.initial_charged_fraction=.4;b.conversion.gas_compartment=0;
    b.electrical.enabled=true;b.electrical.nominal_capacity_coulomb=10.;b.electrical.resistance_ohm=.02;
    b.electrical.product_conductivity_ratio=1.;
    b.current_profile_a={{{0.,-2.}},{{2.,2.}}};
    s.cells={b};GasCompartment g;g.id="sealed-inert";g.owner_cell=0;g.volume_m3=1e-6;
    g.initial_temperature_k=300.;g.initial_mass_kg=101325*g.volume_m3/(287*300.);
    s.gas_compartments={g};return s;
}
void replay() {
    for(int n:{1,3})for(double dt:{.02,.1}) {
        auto scene=fixture(n);scene.settings.max_dt_s=dt;
        Simulation sim(scene);sim.run_to_end();double degraded=0.;
        for(const auto& state:sim.thermal_states())degraded+=state.degraded_mass_kg;
        close(degraded/scene.cells[0].conversion.mass_kg,-std::expm1(-.02),1e-10,"CUDA rate or spatial normalization");
        const auto d=sim.process_diagnostics();
        close(d.mass_residual_kg,0.,1e-11,"CUDA mass ledger");
        close(d.chemical_residual_j,0.,1e-8,"CUDA chemical ledger");
        close(d.thermal_residual_j,0.,1e-8,"CUDA thermal ledger");
        close(d.oxidizer_residual_kg,0.,1e-12,"CUDA oxygen ledger");
        close(sim.released_energy_j(),0.,1e-12,"CUDA direct heat from aging");
        close(sim.joule_energy_j(),.02*8./3.,1e-10,"Aging changed I2R heat");
    }
    // Voltage compliance accepts 1 A from a 10 A command, integrated BEFORE R1.
    auto scene=fixture();auto& b=scene.cells[0];b.current_profile_a.clear();
    b.electrical.current_a=10.;b.electrical.resistance_ohm=1.;b.electrical.max_resistance_ohm=2.;
    b.electrical.voltage_limited_current=true;b.voltage_profile_v={{{0.,1.}},{{2.,1.}}};
    Simulation sim(scene);sim.run_to_end();
    close(sim.thermal_states()[0].degraded_mass_kg/b.conversion.mass_kg,-std::expm1(-.04),1e-9,"Aging used commanded instead of accepted current");
    // Electrical R1 must open the SAME finite short-circuit stock, including
    // the cell-wide stochastic path; it must not allocate a second reservoir.
    for(bool shared: {false,true}) {
        auto coupled=fixture();auto& cell=coupled.cells[0];
        cell.current_profile_a.clear();cell.electrical.current_a=5.;
        auto& c=cell.conversion;c.initial_charged_fraction=1.;
        c.internal_short_enabled=true;c.internal_short_shared_cell=shared;
        c.internal_short_degradation_limited=shared;
        c.internal_short_onset=.01;c.internal_short_full=.02;c.internal_short_time_s=.02;
        Simulation driven(coupled);driven.run_to_end();
        const auto state=driven.thermal_states()[0];
        require(driven.released_energy_j()>0., "Charge-derived R1 never opened the short circuit");
        close(state.degraded_mass_kg/c.mass_kg,-std::expm1(-.2),1e-10,"Short circuit changed total R1 stock");
        close(state.precursor_charge_energy_j+driven.released_energy_j(),c.full_charge_energy_j,1e-8,
              "Short circuit created an extra electrical energy stock");
        const auto ledger=driven.process_diagnostics();
        close(ledger.mass_residual_kg,0.,1e-11,"Aged ISC mass ledger");
        close(ledger.chemical_residual_j,0.,1e-8,"Aged ISC chemical ledger");
        close(ledger.thermal_residual_j,0.,1e-8,"Aged ISC thermal ledger");
    }
    // GPU CUDA regression: aging/plating thermal_onset_shift_k must accelerate R1/R2 onset
    // strictly (fresh < aged < plated) while preserving all conservation ledgers.
    {
        auto make_hot = [&](double aging_f, double plating_f) {
            auto sc = fixture(1);
            sc.settings.duration_s = 10.;
            sc.settings.max_dt_s = .1;
            auto& cell = sc.cells[0];
            cell.current_profile_a.clear();
            cell.electrical.enabled = false;
            cell.initial_temperature_k = 395.;
            cell.aging_fraction = aging_f;
            auto& c = cell.conversion;
            c.charge_degradation_per_nominal_charge = 0.;
            c.degradation_rate_per_s = 2.13e-4;
            c.degradation_reference_k = 430.;
            c.degradation_activation_j_per_mol = 83557.67;
            c.reaction_rate_per_s = 1.42e-2;
            c.reaction_reference_k = 480.;
            c.reaction_activation_j_per_mol = 112469.52;
            c.net_heat_j_per_kg = 1.0e6;
            c.initial_precursor_fraction = 0.05;
            c.initial_charged_fraction = 0.70;
            c.initial_plating_fraction = plating_f;
            sc.gas_compartments[0].initial_temperature_k = 395.;
            return sc;
        };
        auto sc_fresh = make_hot(0.0, 0.0);
        auto sc_aged = make_hot(0.24, 0.0);
        auto sc_plated = make_hot(0.24, 0.12);
        Simulation sim_f(sc_fresh), sim_a(sc_aged), sim_p(sc_plated);
        sim_f.run_to_end();
        sim_a.run_to_end();
        sim_p.run_to_end();
        const double tf = sim_f.thermal_states()[0].temperature_k;
        const double ta = sim_a.thermal_states()[0].temperature_k;
        const double tp = sim_p.thermal_states()[0].temperature_k;
        require(ta > tf && tp > ta, "CUDA T_onset shift must heat Fresh < Aged < Plated at fixed hot T");
        for (const auto& s : {&sim_f, &sim_a, &sim_p}) {
            const auto d = s->process_diagnostics();
            close(d.mass_residual_kg, 0., 1e-11, "Onset-shift CUDA mass ledger");
            close(d.chemical_residual_j, 0., 1e-7, "Onset-shift CUDA chemical ledger");
            close(d.thermal_residual_j, 0., 1e-7, "Onset-shift CUDA thermal ledger");
        }
    }
    for(double invalid:{-1., double(INFINITY)}) {
        auto bad=fixture();bad.cells[0].conversion.charge_degradation_per_nominal_charge=invalid;
        bool rejected=false;try{build_thermal_mesh(bad);}catch(const std::exception&){rejected=true;}
        require(rejected,"Invalid charge aging coefficient accepted");
    }
    auto bad=fixture();bad.cells[0].electrical.nominal_capacity_coulomb=0.;
    bool rejected=false;try{build_thermal_mesh(bad);}catch(const std::exception&){rejected=true;}
    require(rejected,"Missing nominal capacity accepted");
    for (double bad_exp : {-1., 0., 0.1, 4.0, double(INFINITY)}) {
        auto bcal = fixture();
        bcal.cells[0].conversion.cyclic_aging.enabled = true;
        bcal.cells[0].conversion.cyclic_aging.calendar_prefactor = 5e-4;
        bcal.cells[0].conversion.cyclic_aging.calendar_exponent = bad_exp;
        bool rej = false;
        try { build_thermal_mesh(bcal); } catch (const std::exception&) { rej = true; }
        require(rej, "Invalid cyclic_aging calendar_exponent accepted");
    }
    {
        auto bcal = fixture();
        bcal.cells[0].conversion.cyclic_aging.enabled = true;
        bcal.cells[0].conversion.cyclic_aging.calendar_prefactor = -1e-4;
        bool rej = false;
        try { build_thermal_mesh(bcal); } catch (const std::exception&) { rej = true; }
        require(rej, "Negative cyclic_aging calendar_prefactor accepted");
    }
}
#endif
int main() {
    try { analytical();
#ifdef CHARGE_AGING_CUDA
        replay();
#endif
        std::cout<<"charge aging: PASS\n";return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
