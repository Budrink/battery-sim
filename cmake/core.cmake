# Physics and numerical algorithms. No scenario loader or UI dependency.
add_library(battery_native_core STATIC
    native/core/src/geometry/control_volume_geometry.cpp
    native/core/src/geometry/cylindrical_shell.cpp
    native/core/src/geometry/pixel_disk.cpp
    native/core/src/electrical/circuit_validation.cpp
    native/core/src/mechanics/shell.cpp
    native/core/src/mechanics/fracture_mesh.cpp
    native/core/src/simulation/simulation.cpp
    native/core/src/simulation/observations.cpp
    native/core/src/model/model.cpp
    native/core/src/model/validation.cpp
    native/core/src/io/checkpoint.cpp
    native/core/src/thermal/mesh_geometry.cpp
    native/core/src/thermal/mesh_solids.cpp
    native/core/src/thermal/mesh_gas_validation.cpp
    native/core/src/thermal/mesh_interfaces_boundaries.cpp
    native/core/src/thermal/thermal_mesh.cpp
    native/core/src/mechanics/aperture_geometry.cpp
    native/core/src/gas/transport/mass_mesh.cpp
    native/core/src/gas/transport/local_gas_transport.cpp
    native/core/src/gas/transport/implicit_gas_transport.cpp
    native/core/src/gas/transport/kawasaki_gas.cpp
    native/core/src/gas/transport/statistical_map_bank.cpp
    native/core/src/gas/transport/cuda_gas_transport.cu
    native/core/src/gas/transport/global_endpoint/runtime.cu
    native/core/src/simulation/cuda_solver.cu
)
target_include_directories(battery_native_core PUBLIC native/core/include)
add_library(battery::core ALIAS battery_native_core)
target_link_libraries(battery_native_core PUBLIC CUDA::cudart PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(battery_native_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
target_compile_options(battery_native_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
# CUDA 13's whole-module optimization of this transport unit exceeds the
# workstation's 4 GiB build budget. Keep fast-compile local to that unit so
# the solver and small CUDA reference regressions retain ordinary optimization.
option(BATTERY_SIM_LOW_MEMORY_CUDA "Bound CUDA transport compilation memory" ON)
if(BATTERY_SIM_LOW_MEMORY_CUDA AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
    set_source_files_properties(native/core/src/gas/transport/cuda_gas_transport.cu
        PROPERTIES COMPILE_OPTIONS "--Ofast-compile=min")
endif()
battery_sim_limit_cuda_sources(battery_native_core)

