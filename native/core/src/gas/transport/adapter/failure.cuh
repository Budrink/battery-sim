// Failure-only readback and diagnostic snapshots; outside the fast path.
// Included by the owning .cu translation unit; not a standalone header.

void CudaGasTransport::check_error(int error, const GasChannelState* channels, double duration) const {
    const auto& p = *impl_;
    if (error) {
        std::ostringstream message;
        message << "CUDA gas pressure step failed: " << error;
        if(error==41)message<<"; invalid regional parcel routing tree";
        if(error==43)message<<"; regional parcel would violate a fine inventory (no clamping applied)";
        if(error==42 && p.regions){
            auto v=p.regions->view();std::vector<double> residual(v.count*6);
            checked(cudaMemcpy(residual.data(),v.subtree,residual.size()*sizeof(double),cudaMemcpyDeviceToHost));
            double maximum[6]{};for(int g=0;g<v.count;++g)for(int f=0;f<6;++f)maximum[f]=std::max(maximum[f],std::abs(residual[6*g+f]));
            message<<"; regional root residuals [mass, absolute heat, chemical, O2, vapor, latent]:";
            for(double value:maximum)message<<' '<<value;
        }
        if (error == 37)
            message << "; kinetic wall collision clock failed; candidate was not committed";
        if (error >= 29 && error <= 31) {
            batched_gas::Control c{};
            checked(cudaMemcpy(&c, p.batch_control.p, sizeof(c), cudaMemcpyDeviceToHost));
            message << "; reactive_iterations=" << c.reactive_iterations
                    << " reactive_residual=" << c.reactive_residual;
        }
        if (error == 16) {
            // Failure-only readout of BOTH alternating buffers. These are not
            // labelled before/after: the rejected cooperative stage may have
            // swapped them. No clipping or change to the transport trajectory.
            nlohmann::json snapshot = {
                {"error_code", error}, {"duration_s", duration}, {"buffers", nlohmann::json::object()}};
            message.precision(17);
            for (int stage = 0; stage < (p.scratch ? 2 : 1); ++stage) {
                std::vector<kg::Node> values(p.nodes.n);
                checked(cudaMemcpy(values.data(), stage ? p.scratch->p : p.nodes.p,
                                   values.size() * sizeof(kg::Node), cudaMemcpyDeviceToHost));
                const char* label = stage ? "adapter_scratch" : "adapter_nodes";
                auto& rows = snapshot["buffers"][label];
                rows = nlohmann::json::array();
                int invalid = 0;
                for (std::size_t i = 0; i < values.size(); ++i) {
                    const auto& n = values[i];
                    const bool bad =
                        !(std::isfinite(n.mass) && n.mass > 0 && std::isfinite(n.energy) && n.energy > 0 &&
                          std::isfinite(n.chemical) && n.chemical >= 0 && std::isfinite(n.oxidizer) &&
                          n.oxidizer >= 0 && std::isfinite(n.vapor) && n.vapor >= 0 &&
                          n.vapor <= n.mass + 1e-14 && std::isfinite(n.latent) && n.latent >= 0);
                    rows.push_back({{"id", p.node_names[i]},
                                    {"invalid", bad},
                                    {"mass_kg", n.mass},
                                    {"energy_j", n.energy},
                                    {"chemical_j", n.chemical},
                                    {"oxidizer_kg", n.oxidizer},
                                    {"vapor_kg", n.vapor},
                                    {"latent_j", n.latent},
                                    {"volume_m3", n.volume},
                                    {"solid_capacity_j_k", n.solid_capacity}});
                    if (bad && invalid++ < 4)
                        message << "; " << label << ":" << p.node_names[i] << " mass=" << n.mass
                                << " E=" << n.energy << " chem=" << n.chemical << " O2=" << n.oxidizer
                                << " vapor=" << n.vapor << " latent=" << n.latent;
                }
                message << "; " << label << " invalid_count=" << invalid;
            }
            if (const char* path = std::getenv("BATTERY_GAS_FAILURE_SNAPSHOT")) {
                std::ofstream file(path);
                file << snapshot.dump(2);
                message << (file ? "; snapshot=" : "; snapshot write failed=") << path;
            }
        }
        if (error == 25 || error == 26) {
            batched_gas::Control c{};
            checked(cudaMemcpy(&c, p.batch_control.p, sizeof(c), cudaMemcpyDeviceToHost));
            message << "; mixing_iterations=" << c.mixing_iterations
                    << " mixing_residual=" << c.mixing_residual;
            if (const char* path = std::getenv("BATTERY_MIXING_FAILURE_SNAPSHOT")) {
                std::vector<batched_gas::MixSolveState> work(p.mix_work->n);
                std::vector<batched_gas::Proposal> flux(p.proposals->n);
                std::vector<kg::Edge> edges(p.edges.n);
                checked(cudaMemcpy(work.data(), p.mix_work->p, work.size() * sizeof(work[0]),
                                   cudaMemcpyDeviceToHost));
                checked(cudaMemcpy(flux.data(), p.proposals->p, flux.size() * sizeof(flux[0]),
                                   cudaMemcpyDeviceToHost));
                checked(cudaMemcpy(edges.data(), p.edges.p, edges.size() * sizeof(edges[0]),
                                   cudaMemcpyDeviceToHost));
                nlohmann::json dump = {
                    {"error_code", error},
                    {"iterations", c.mixing_iterations},
                    {"normalized_residual", c.mixing_residual},
                    {"gas_count", p.nodes.n},
                    {"step_s", c.accepted_reaction_step},
                    {"cv_j_kg_k", p.settings.cv},
                    {"temperature_tolerance_k", p.model.implicit_temperature_tolerance_k},
                    {"tracer_relative_tolerance", p.model.implicit_tracer_relative_tolerance},
                    {"rows", nlohmann::json::array()},
                    {"gas_edges", nlohmann::json::array()},
                    {"film_edges", nlohmann::json::array()}};
                for (std::size_t i = 0; i < work.size(); ++i) {
                    const auto& w = work[i];
                    nlohmann::json row = {{"mobile", w.mobile},
                                          {"thermal", w.thermal},
                                          {"sum", w.sum},
                                          {"film_sum", w.film_sum},
                                          {"name", i < p.node_names.size()
                                                       ? p.node_names[i]
                                                       : "solid-volume-" + std::to_string(i - p.nodes.n)}};
                    for (int f = 0; f < 5; ++f) {
                        row["x"].push_back(w.x[f]);
                        row["origin"].push_back(w.origin[f]);
                        row["r"].push_back(w.r[f]);
                    }
                    dump["rows"].push_back(row);
                }
                for (std::size_t e = 0; e < edges.size(); ++e)
                    if (flux[e].mixing.mass_each_way > 0.)
                        dump["gas_edges"].push_back({edges[e].a, edges[e].b, flux[e].mixing.mass_each_way});
                if (p.model.joint_gas_surface_mixing && p.films) {
                    std::vector<GasThermalPatch> patches(p.films->patches.n);
                    std::vector<double> conductance(p.films->conductance.n);
                    checked(cudaMemcpy(patches.data(), p.films->patches.p,
                                       patches.size() * sizeof(patches[0]), cudaMemcpyDeviceToHost));
                    checked(cudaMemcpy(conductance.data(), p.films->conductance.p,
                                       conductance.size() * sizeof(double), cudaMemcpyDeviceToHost));
                    for (std::size_t j = 0; j < patches.size(); ++j)
                        if (conductance[j] > 0.)
                            dump["film_edges"].push_back(
                                {patches[j].compartment, int(p.nodes.n) + patches[j].volume,
                                 c.accepted_reaction_step * conductance[j] / p.settings.cv});
                }
                std::ofstream file(path);
                file << dump.dump();
                message << (file ? "; mixing_snapshot=" : "; snapshot write failed=") << path;
            }
        }
        if (error == 23 || error == 24 || error == 33 || error == 34 || error == 35) {
            batched_gas::Control c{};
            checked(cudaMemcpy(&c, p.batch_control.p, sizeof(c), cudaMemcpyDeviceToHost));
            nlohmann::json diagnostic = {{"window_s", c.averaged_window_s},
                                         {"elapsed_s", c.averaged_elapsed_s},
                                         {"pressure_iterations_used", c.averaged_pressure_used},
                                         {"pressure_relative_residual", c.averaged_pressure_residual},
                                         {"attempts", nlohmann::json::array()},
                                         {"nodes", nlohmann::json::array()},
                                         {"rejected_nodes", nlohmann::json::array()},
                                         {"channels", nlohmann::json::array()}};
            diagnostic["error_code"] = error;
            diagnostic["nonlinear_iterations"] = c.averaged_nonlinear_used;
            diagnostic["flow_law_defect"] = c.averaged_flow_defect;
            message << "; nonlinear_iterations=" << c.averaged_nonlinear_used
                    << " flow_law_defect=" << c.averaged_flow_defect;
            diagnostic["enthalpy_iterations"] = c.enthalpy_iterations;
            diagnostic["enthalpy_residual"] = c.enthalpy_residual;
            message << "; enthalpy_iterations=" << c.enthalpy_iterations
                    << " enthalpy_residual=" << c.enthalpy_residual;
            message << "; pressure_iterations=" << c.averaged_pressure_used
                    << " relative_residual=" << c.averaged_pressure_residual;
            for (int a = 0; error == 23 && a < 8; ++a) {
                diagnostic["attempts"].push_back({{"scale", c.averaged_attempt_scale[a]},
                                                  {"invalid_mask", c.averaged_invalid_mask[a]},
                                                  {"first_invalid_node", c.averaged_first_invalid[a]},
                                                  {"entropy_change_j_per_k", c.averaged_entropy[a]}});
                message << "; attempt=" << a << " scale=" << c.averaged_attempt_scale[a]
                        << " invalid=" << c.averaged_invalid_mask[a]
                        << " node=" << c.averaged_first_invalid[a] << " dS=" << c.averaged_entropy[a];
            }
            if (const char* path = std::getenv("BATTERY_AVERAGED_FAILURE_SNAPSHOT")) {
                std::vector<kg::Node> old(p.nodes.n), rejected(p.nodes.n);
                const auto* before = c.averaged_old_is_initial ? p.nodes.p : p.scratch->p;
                const auto* after = c.averaged_old_is_initial ? p.scratch->p : p.nodes.p;
                checked(
                    cudaMemcpy(old.data(), before, old.size() * sizeof(kg::Node), cudaMemcpyDeviceToHost));
                checked(cudaMemcpy(rejected.data(), after, rejected.size() * sizeof(kg::Node),
                                   cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < old.size(); ++i)
                    for (int stage = 0; stage < (error == 23 ? 2 : 1); ++stage) {
                        const auto& n = stage ? rejected[i] : old[i];
                        diagnostic[stage ? "rejected_nodes" : "nodes"].push_back(
                            {{"id", p.node_names[i]},
                             {"mass_kg", n.mass},
                             {"free_volume_m3", n.volume},
                             {"heat_capacity_j_per_k", n.solid_capacity + p.settings.cv * n.mass},
                             {"temperature_k", kg::temperature(n, p.settings)},
                             {"energy_j", n.energy},
                             {"chemical_j", n.chemical},
                             {"oxidizer_kg", n.oxidizer},
                             {"vapor_kg", n.vapor},
                             {"latent_j", n.latent}});
                    }
                std::vector<GasChannelState> channel(p.edges.n);
                checked(cudaMemcpy(channel.data(), channels, channel.size() * sizeof(GasChannelState),
                                   cudaMemcpyDeviceToHost));
                for (std::size_t e = 0; e < channel.size(); ++e)
                    diagnostic["channels"].push_back(
                        {{"id", p.channel_names[e]},
                         {"effective_area_m2", channel[e].open ? channel[e].effective_area_m2 : 0.}});
                std::ofstream file(path);
                file << diagnostic.dump(2);
                if (!file)
                    message << "; failure snapshot write failed";
                else
                    message << "; snapshot=" << path;
            }
        }
        throw std::runtime_error(message.str());
    }
}
