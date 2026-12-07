#include "battery_job/job.hpp"
#include <csignal>
#include <iostream>
#include <string>

namespace {
volatile std::sig_atomic_t cancelled = 0;
void request_cancel(int) {
    cancelled = 1;
}
} // namespace
int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    if (argc == 2 && std::string(argv[1]) == "--dump-catalog") {
        return battery::job::dump_catalog(std::cout);
    }
    if (argc == 3 && std::string(argv[1]) == "--build-pack") {
        return battery::job::build_pack(argv[2], std::cout);
    }
    if (argc == 3 && std::string(argv[2]) == "--validate-only") {
        return battery::job::validate_only(argv[1], std::cout);
    }
    if (argc != 4 || std::string(argv[2]) != "--output") {
        std::cerr << "usage: battery_sim_worker JOB.json --output NEW_ATTEMPT_DIRECTORY\n"
                  << "       battery_sim_worker JOB.json --validate-only\n"
                  << "       battery_sim_worker --build-pack PACK.json\n"
                  << "       battery_sim_worker --dump-catalog\n";
        return 2;
    }
    std::signal(SIGINT, request_cancel);
    std::signal(SIGTERM, request_cancel);
    return battery::job::execute(argv[1], argv[3], std::cout, [] { return cancelled != 0; });
}
