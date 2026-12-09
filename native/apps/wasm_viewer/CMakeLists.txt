cmake_minimum_required(VERSION 3.20)
project(tungar_wasm_viewer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

# Pure-CPU subset of battery_native_core (ZERO CUDA, ZERO solver)
set(CORE_CPU_SOURCES
    ${REPO_ROOT}/native/core/src/geometry/control_volume_geometry.cpp
    ${REPO_ROOT}/native/core/src/geometry/cylindrical_shell.cpp
    ${REPO_ROOT}/native/core/src/geometry/pixel_disk.cpp
    ${REPO_ROOT}/native/core/src/electrical/circuit_validation.cpp
    ${REPO_ROOT}/native/core/src/mechanics/shell.cpp
    ${REPO_ROOT}/native/core/src/mechanics/fracture_mesh.cpp
    ${REPO_ROOT}/native/core/src/mechanics/aperture_geometry.cpp
    ${REPO_ROOT}/native/core/src/model/model.cpp
    ${REPO_ROOT}/native/core/src/model/validation.cpp
    ${REPO_ROOT}/native/core/src/thermal/thermal_mesh.cpp
    ${REPO_ROOT}/native/core/src/gas/transport/mass_mesh.cpp
)

# Scenario contract compiler (CPU-only)
set(RUN_SOURCES
    ${REPO_ROOT}/native/run/src/scenario.cpp
    ${REPO_ROOT}/native/run/src/scenario/cells.cpp
    ${REPO_ROOT}/native/run/src/scenario/shells.cpp
    ${REPO_ROOT}/native/run/src/scenario/thermal_links.cpp
    ${REPO_ROOT}/native/run/src/scenario/gas_network.cpp
    ${REPO_ROOT}/native/run/src/scenario/electrical_circuit.cpp
    ${REPO_ROOT}/native/run/src/scenario/material_laws.cpp
    ${REPO_ROOT}/native/run/src/contracts/experiment_contract.cpp
    ${REPO_ROOT}/native/run/src/contracts/native_import.cpp
    ${REPO_ROOT}/native/run/src/contracts/contract_validation.cpp
    ${REPO_ROOT}/native/run/src/contracts/gas_combustion_model.cpp
    ${REPO_ROOT}/native/run/src/contracts/contract_assembly.cpp
    ${REPO_ROOT}/native/run/src/contracts/contract_v2.cpp
    ${REPO_ROOT}/native/run/src/contracts/local_ports.cpp
    ${REPO_ROOT}/native/run/src/contracts/electrical_circuit.cpp
    ${REPO_ROOT}/native/run/src/contracts/solved_circuit.cpp
    ${REPO_ROOT}/native/run/src/contracts/heater_mount.cpp
    ${REPO_ROOT}/native/run/src/contracts/vent_patches.cpp
    ${REPO_ROOT}/native/run/src/contracts/enclosure_gas_mesh.cpp
    ${REPO_ROOT}/native/run/src/contracts/enclosure_openings.cpp
    ${REPO_ROOT}/native/run/src/contracts/enclosure_editing.cpp
    ${REPO_ROOT}/native/run/src/contracts/element_editing.cpp
    ${REPO_ROOT}/native/run/src/contracts/explicit_enclosure.cpp
    ${REPO_ROOT}/native/run/src/contracts/imported_enclosures.cpp
)

# Visualization & native OpenGL/WebGL2 renderer
set(VIS_SOURCES
    ${REPO_ROOT}/native/visualization/src/fields/gas_display.cpp
    ${REPO_ROOT}/native/visualization/src/fields/gas_flame_field.cpp
    ${REPO_ROOT}/native/visualization/src/data/visual_geometry.cpp
    ${REPO_ROOT}/native/visualization/src/data/gas_case_clipping.cpp
    ${REPO_ROOT}/native/visualization/src/render/renderer.cpp
)

add_executable(tungar_renderer
    main.cpp
    ${CORE_CPU_SOURCES}
    ${RUN_SOURCES}
    ${VIS_SOURCES}
)

target_include_directories(tungar_renderer PRIVATE
    ${REPO_ROOT}/native/core/include
    ${REPO_ROOT}/native/run/include
    ${REPO_ROOT}/native/visualization/include
    ${REPO_ROOT}/build/dev/_deps/nlohmann_json-src/include
    ${REPO_ROOT}/build/dev/_deps/glm-src
)

target_compile_definitions(tungar_renderer PRIVATE GLM_ENABLE_EXPERIMENTAL)

target_compile_options(tungar_renderer PRIVATE -O3 -sUSE_ZLIB=1 -sDISABLE_EXCEPTION_CATCHING=0)

target_link_options(tungar_renderer PRIVATE
    -O3
    -lembind
    -sUSE_ZLIB=1
    -sUSE_WEBGL2=1
    -sFULL_ES3=1
    -sALLOW_MEMORY_GROWTH=1
    -sMAXIMUM_MEMORY=1073741824
    -sMODULARIZE=1
    -sEXPORT_NAME=createTungarRenderer
    -sEXPORT_ES6=1
    -sENVIRONMENT=web
    -sDISABLE_EXCEPTION_CATCHING=0
)
