// Included after the R1/R2 fixture helpers. Real CUDA, no mocked state advancement.
void degradation_short_cuda() {
    double coarse_error=-1.;
    for(double dt:{.02,.01,.005}) {
        double mesh_reference=-1.;
        for(int n:{1,2}) {
            auto scene=fixture(300.);scene.settings.duration_s=4.;scene.settings.max_dt_s=dt;
            auto& cell=scene.cells[0];auto& p=cell.conversion;
            cell.thermal_divisions={n,n,n};
            p.initial_precursor_fraction=0.;p.initial_charged_fraction=1.;p.full_charge_energy_j=1.;
            p.net_heat_j_per_kg=0.;p.reaction_rate_per_s=0.;p.gas_yield=0.;p.gas_chemical_fraction=0.;
            p.degradation_rate_per_s=.4;p.degradation_activation_j_per_mol=0.;
            p.internal_short_enabled=p.internal_short_shared_cell=p.internal_short_degradation_limited=true;
            p.internal_short_onset=.1;p.internal_short_full=.3;p.internal_short_time_s=.2;
            Simulation sim(scene);sim.set_thermal_monte_carlo(true);
            while(sim.time_s()<.5)sim.step(.5-sim.time_s());
            const auto checkpoint=sim.save_checkpoint("degradation-short");
            Simulation resumed(scene);resumed.restore_checkpoint(checkpoint,"degradation-short");
            sim.run_to_end();resumed.run_to_end();balance(sim.process_diagnostics());balance(resumed.process_diagnostics());
            double reserve=0.,heat=0.,protected_mass=0.;
            const auto& field=sim.thermal_states();
            for(std::size_t i=0;i<field.size();++i) {
                const auto& v=field[i];const auto& b=resumed.thermal_states()[i];
                reserve+=v.precursor_charge_energy_j;heat+=v.released_energy_j;protected_mass+=v.healthy_charged_kg;
                require(v.internal_short_hazard==v.internal_short_threshold,"CUDA breakdown never occurred");
                require(v.internal_short_hazard==field[0].internal_short_hazard,"Cell clock differs between volumes");
                require(v.precursor_charge_energy_j==b.precursor_charge_energy_j && v.temperature_k==b.temperature_k &&
                    v.internal_short_hazard==b.internal_short_hazard,"Stochastic checkpoint continuation differs");
            }
            require(std::abs(reserve+heat-1.)<1e-10,"CUDA accessible reserve ledger");
            require(std::abs(protected_mass-p.mass_kg*std::exp(-1.6))<1e-14,"Short depleted protected charged material");
            if(mesh_reference>=0.)require(std::abs(reserve-mesh_reference)<1e-10,"CUDA stochastic short changes with mesh");
            mesh_reference=reserve;
            // Independent hazard quadrature and exact post-event constant-gate ODE.
            const double threshold=field[0].internal_short_threshold;
            auto cumulative=[&](double t){double h=0.;const int nq=20000;
                for(int j=0;j<nq;++j){double d=-std::expm1(-.4*t*(j+.5)/nq);
                    h+=d*internal_short_gate(p,d)*t/(nq*p.internal_short_time_s);}return h;};
            double lo=0.,hi=4.;for(int it=0;it<45;++it){double mid=(lo+hi)*.5;if(cumulative(mid)<threshold)lo=mid;else hi=mid;}
            const double event=(lo+hi)*.5;
            require(-std::expm1(-.4*event)>.3,"Analytic test needs saturated gate at breakdown");
            const double k=1./p.internal_short_time_s,decay=std::exp(-k*(4.-event));
            const double exact=decay+k/(k-.4)*(std::exp(-1.6)-std::exp(-.4*event)*decay);
            const double error=std::abs(reserve-exact);
            require(error<.05*dt*dt,"CUDA charge trajectory exceeds second-order envelope");
            if(n==1){if(coarse_error>0.)require(error<coarse_error*.4,"CUDA discharge fails temporal convergence");coarse_error=error;}
            std::cout<<"Stochastic CUDA dt="<<dt<<" nodes="<<field.size()<<" reserve="<<reserve<<" exact_error="<<error<<'\n';
            // Pending steps must not consume the random event or advance its clock.
            auto mesh=build_thermal_mesh(scene);CudaSolver retried(scene,mesh),control(scene,mesh);RuntimeParameters runtime;
            retried.prepare_step(0.,dt,.4,runtime);retried.discard_step();
            retried.step(0.,dt,.4,runtime);control.step(0.,dt,.4,runtime);
            if(n==1 && dt==.005) {
                double time=dt;
                while(time<2.) {
                    retried.prepare_step(time,.005,.4,runtime);retried.discard_step();
                    const double actual=retried.step(time,.005,.4,runtime);
                    require(control.step(time,.005,.4,runtime)==actual,"Retry changed selected step");time+=actual;
                }
                CudaSolver after(scene,mesh);after.restore_state(retried.save_state());
                std::vector<ThermalState> restored;after.download_field(restored);
                require(restored[0].internal_short_hazard==restored[0].internal_short_threshold,"Post-event restart lost latch");
            }
            std::vector<ThermalState> a,b;retried.download_field(a);control.download_field(b);
            for(std::size_t i=0;i<a.size();++i)require(a[i].internal_short_hazard==b[i].internal_short_hazard &&
                a[i].precursor_charge_energy_j==b[i].precursor_charge_energy_j &&
                a[i].stored_energy_j==b[i].stored_energy_j,"Discarded stochastic step changed committed state");
            auto raw=retried.save_state();auto other=scene;other.cells[0].conversion.internal_short_seed++;
            CudaSolver changed(other,build_thermal_mesh(other));bool rejected=false;
            try{changed.restore_state(raw);}catch(const std::runtime_error&){rejected=true;}
            require(rejected,"Changed stochastic seed accepted checkpoint");
            other=scene;other.cells[0].conversion.internal_short_degradation_limited=false;
            CudaSolver legacy(other,build_thermal_mesh(other));rejected=false;
            try{legacy.restore_state(raw);}catch(const std::runtime_error&){rejected=true;}
            require(rejected,"Legacy short accepted stochastic checkpoint");
            rejected=false;try{retried.restore_state(legacy.save_state());}catch(const std::runtime_error&){rejected=true;}
            require(rejected,"Stochastic law accepted old full-reserve checkpoint");
        }
    }
    // An already degraded path with still-protected charge must not force the
    // old full-reservoir CFL. This tests selected dt, not just helper arithmetic.
    {
        auto scene=fixture(300.);auto& p=scene.cells[0].conversion;
        p.initial_precursor_fraction=.4;p.initial_charged_fraction=.6;p.full_charge_energy_j=1000.;
        p.net_heat_j_per_kg=p.reaction_rate_per_s=p.gas_yield=p.gas_chemical_fraction=0.;
        p.degradation_rate_per_s=.001;p.degradation_activation_j_per_mol=0.;
        p.internal_short_enabled=p.internal_short_shared_cell=p.internal_short_degradation_limited=true;
        p.internal_short_onset=.1;p.internal_short_full=.3;p.internal_short_time_s=.2;
        const auto mesh=build_thermal_mesh(scene);
        CudaSolver device(scene,mesh);RuntimeParameters runtime;runtime.max_dt_s=.05;
        const double actual=device.step(0.,.05,.4,runtime);
        require(actual>=.049,"Protected energy still forces the full-reserve short step bound");
        balance(device.process_diagnostics());
        std::cout<<"Accessible-reserve CUDA step selection: "<<actual<<" s, full protected stock preserved\n";
    }
    // A hot quarter can never discharge the intact, cold three quarters.
    auto scene=fixture(300.);scene.settings.duration_s=.8;scene.settings.max_dt_s=.005;
    auto& cell=scene.cells[0];auto& p=cell.conversion;
    cell.thermal_divisions={4,1,1};cell.conductivity_w_per_m_k={1e-20,1e-20,1e-20};
    cell.initial_temperature_field_k={600.,300.,300.,300.};
    p.initial_precursor_fraction=0.;p.initial_charged_fraction=1.;p.full_charge_energy_j=1.;
    p.net_heat_j_per_kg=0.;p.reaction_rate_per_s=0.;p.gas_yield=0.;p.gas_chemical_fraction=0.;
    p.degradation_reference_k=600.;p.degradation_rate_per_s=100.;p.degradation_activation_j_per_mol=200000.;
    p.internal_short_enabled=p.internal_short_shared_cell=p.internal_short_degradation_limited=true;
    p.internal_short_onset=.1;p.internal_short_full=.3;p.internal_short_time_s=.02;
    Simulation localized(scene);localized.run_to_end();balance(localized.process_diagnostics());
    double cold=0.,heat=0.;for(int i=0;i<4;++i){const auto& v=localized.thermal_states()[i];heat+=v.released_energy_j;if(i)cold+=v.precursor_charge_energy_j;}
    require(std::abs(cold-.75)<1e-10,"Localized breakdown discharged cold intact matter");
    require(heat>.24 && heat<=.25+1e-10,"Localized short exceeds accessible stock or fails to heat");
    // Paid charging remains protected even when the existing degraded fraction opens the gate.
    scene=fixture(300.);scene.settings.duration_s=.2;auto& cp=scene.cells[0].conversion;
    cp.initial_precursor_fraction=.4;cp.initial_charged_fraction=.2;cp.full_charge_energy_j=100.;
    cp.degradation_rate_per_s=cp.reaction_rate_per_s=cp.net_heat_j_per_kg=cp.gas_yield=cp.gas_chemical_fraction=0.;
    cp.internal_short_enabled=cp.internal_short_shared_cell=cp.internal_short_degradation_limited=true;
    cp.internal_short_onset=.1;cp.internal_short_full=.3;cp.charge_conversion_per_nominal_charge=1.;
    auto& e=scene.cells[0].electrical;e.enabled=true;e.current_a=1.;e.resistance_ohm=.01;
    e.charge_acceptance_fraction=1.;e.nominal_capacity_coulomb=1.;scene.cells[0].voltage_profile_v={{{0.,200.}},{{1.,200.}}};
    Simulation charging(scene);charging.run_to_end();balance(charging.process_diagnostics());
    require(charging.process_diagnostics().electrical_chemical_input_j>1.,"No work supplied in stochastic charging test");
    for(const auto& v:charging.thermal_states())require(v.released_energy_j<1e-12 && v.internal_short_hazard<1e-12,"Charged intact matter bypassed R1");
    // Pre-latched ISC handover from Aging (initial_short_hazard_ratio >= 1.0):
    // discharges stored electrical energy proportional to SOC with exact mass/energy conservation,
    // both on models with internal_short_enabled=false and on degradation-limited shared-cell models.
    for (bool shared_deg : {false, true}) {
        auto sc = fixture(310.); sc.settings.duration_s = 2.0; sc.settings.max_dt_s = .05;
        auto& ip = sc.cells[0].conversion;
        ip.initial_precursor_fraction = .1; ip.initial_charged_fraction = .8; ip.full_charge_energy_j = 1000.;
        ip.net_heat_j_per_kg = ip.reaction_rate_per_s = ip.degradation_rate_per_s = ip.gas_yield = ip.gas_chemical_fraction = 0.;
        ip.internal_short_enabled = shared_deg;
        ip.internal_short_shared_cell = shared_deg;
        ip.internal_short_degradation_limited = shared_deg;
        ip.internal_short_onset = .45; ip.internal_short_full = .4505; ip.internal_short_time_s = .2;
        ip.initial_short_hazard_ratio = 1.0;
        Simulation latched(sc); latched.run_to_end(); balance(latched.process_diagnostics());
        const double expected_q = 800. * (-std::expm1(-2.0 / .2));
        double total_q = 0.;
        for (const auto& v : latched.thermal_states()) total_q += v.released_energy_j;
        require(std::abs(total_q - expected_q) < 1e-2, "Pre-latched ISC released energy deviates from exact SOC decay");
        require(latched.thermal_states()[0].temperature_k > 310. + 1., "Pre-latched ISC failed to heat charged cell");
    }
    // Pre-latched ISC on a 0% SOC cell must release zero electrical energy and zero heat.
    {
        auto sc = fixture(310.); sc.settings.duration_s = 1.0; sc.settings.max_dt_s = .05;
        auto& ip = sc.cells[0].conversion;
        ip.initial_precursor_fraction = .1; ip.initial_charged_fraction = 0.; ip.full_charge_energy_j = 1000.;
        ip.net_heat_j_per_kg = ip.reaction_rate_per_s = ip.degradation_rate_per_s = ip.gas_yield = ip.gas_chemical_fraction = 0.;
        ip.internal_short_time_s = .2; ip.initial_short_hazard_ratio = 1.0;
        Simulation dead_short(sc); dead_short.run_to_end(); balance(dead_short.process_diagnostics());
        for (const auto& v : dead_short.thermal_states()) {
            require(v.released_energy_j < 1e-12, "0% SOC pre-latched short created energy");
            require(std::abs(v.temperature_k - 310.) < 1e-9, "0% SOC pre-latched short heated cell");
        }
    }
    // Unlatched aged hazard (0 < ratio < 1) must seed the stochastic clock without bypassing R1.
    {
        auto sc = fixture(300.); sc.settings.duration_s = .2; sc.settings.max_dt_s = .05;
        auto& ip = sc.cells[0].conversion;
        ip.initial_precursor_fraction = .05; ip.initial_charged_fraction = .8; ip.full_charge_energy_j = 1000.;
        ip.net_heat_j_per_kg = ip.reaction_rate_per_s = ip.degradation_rate_per_s = ip.gas_yield = ip.gas_chemical_fraction = 0.;
        ip.internal_short_enabled = ip.internal_short_shared_cell = ip.internal_short_degradation_limited = true;
        ip.internal_short_onset = .3; ip.internal_short_full = .5; ip.internal_short_time_s = .2;
        ip.initial_short_hazard_ratio = .5;
        Simulation seeded(sc); seeded.run_to_end(); balance(seeded.process_diagnostics());
        for (const auto& v : seeded.thermal_states()) {
            require(v.released_energy_j < 1e-12, "Unlatched aged hazard bypassed R1");
            require(std::abs(v.internal_short_hazard - .5 * v.internal_short_threshold) < 1e-12, "Aged hazard clock was not seeded");
        }
    }
    std::cout<<"Stochastic CUDA: protected cold stock, paid charging, pre-latched ISC handover, timestep/mesh convergence, restart/retry and ledgers pass\n";
}
