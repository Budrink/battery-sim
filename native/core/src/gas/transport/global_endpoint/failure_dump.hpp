// Preserve the exact failed window, before solver rollback. This diagnostic
// uses the isolated replay format and never supplies state to a new run.
#include <cstdlib>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace battery::global_endpoint_failure {
template<class T> std::vector<T> download(const T* pointer, std::size_t count) {
    std::vector<T> result(count);
    CUDA(cudaMemcpy(result.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}
template<class T> void write(std::ofstream& stream, const std::vector<T>& values) {
    stream.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    if (!stream) throw std::runtime_error("Global failure diagnostic write failed");
}
inline void save(LiveRuntime& r, const std::string& symbolic, double interval, int maximum_stages,
                 std::uint64_t seed, std::uint64_t epoch, const std::exception& failure) {
    const char* destination = std::getenv("BATTERY_GAS_FAILURE_SNAPSHOT");
    if (!destination || !*destination) return;
    try {
        const std::filesystem::path directory = std::string(destination) + ".global-inputs";
        // Only the first failure owns this directory. Preserve any previous
        // complete or partial capture; never overwrite it on a retry.
        if (!std::filesystem::create_directory(directory)) return;
        const int n = r.gas.n, ne = r.gas.ne;
        if (!r.window_initial) throw std::runtime_error("No initialized global window to capture");
        const auto initial = download(r.window_initial, std::size_t(n) * 6);
        std::vector<double> stock(n * 2), physical_payload(n * 6);
        for (int i = 0; i < n; ++i) {
            stock[2 * i] = initial[6 * i];
            stock[2 * i + 1] = initial[6 * i + 5];
            for (int field = 0; field < 6; ++field)
                physical_payload[6 * r.permutation[i] + field] = initial[6 * i + field];
            physical_payload[6 * r.permutation[i]] *= r.gas.mass_reference;
            physical_payload[6 * r.permutation[i] + 5] *=
                r.gas.mass_reference * r.physical_law.settings.cv * 300.;
        }
        std::ofstream input(directory / "gas-input.bin", std::ios::binary);
        write(input, std::vector<int>{n, ne});
        write(input, std::vector<double>{r.gas.cv_r});
        write(input, r.host_edges);
        write(input, download(r.gas.offset, n + 1));
        write(input, download(r.gas.adj, ne * 2));
        write(input, r.permutation);
        write(input, download(r.gas.volume, n));
        write(input, download(r.gas.capacity, n));
        write(input, download(r.gas.conductance, ne));
        write(input, stock);
        input.close();
        std::ofstream payload(directory / "payload.bin", std::ios::binary);
        write(payload, physical_payload);
        payload.close();
        std::ofstream metadata(directory / "metadata.bin", std::ios::binary);
        write(metadata, std::vector<int>{1, n, ne, int(sizeof(kawasaki::Settings)), int(sizeof(kawasaki::Edge))});
        write(metadata, std::vector<double>{r.physical_law.molecular, r.physical_law.entrainment});
        write(metadata, std::vector<kawasaki::Settings>{r.physical_law.settings});
        write(metadata, download(r.gas.physical_edges, ne));
        metadata.close();
        nlohmann::json attempts = nlohmann::json::array();
        for (const auto& attempt : r.budget_trace)
            attempts.push_back({{"stages", attempt.stages}, {"scaled_error", attempt.scaled_error},
                                {"failure", attempt.failure}});
        nlohmann::json manifest{{"format", "global-endpoint-failed-window-v1"},
            {"complete", true}, {"accepted", false}, {"error", failure.what()},
            {"symbolic_path", symbolic}, {"interval_s", interval}, {"maximum_stages", maximum_stages},
            {"strata", r.strata}, {"accuracy_factor", r.accuracy_factor},
            {"seed", seed}, {"epoch", epoch}, {"attempts", attempts},
            {"scope", "Exact current-window input after first reaction half-stage; isolated gas replay only, not a full simulation checkpoint"}};
        std::ofstream record(directory / "manifest.json");
        record << manifest.dump(2) << '\n';
        if (!record) throw std::runtime_error("Global failure manifest write failed");
        std::cerr << "Saved failed global gas window: " << directory << '\n';
    } catch (const std::exception& diagnostic) {
        // Reporting must not replace the original numerical/CUDA failure.
        std::cerr << "Global window capture failed: " << diagnostic.what() << '\n';
    }
}
}
