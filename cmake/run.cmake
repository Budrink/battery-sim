add_library(battery_run STATIC
    native/run/src/scenario.cpp
    native/run/src/scenario/material_laws.cpp
    native/run/src/scenario/cells.cpp
    native/run/src/scenario/electrical_circuit.cpp
    native/run/src/scenario/shells.cpp
    native/run/src/scenario/thermal_links.cpp
    native/run/src/scenario/gas_network.cpp
    native/run/src/run_configuration.cpp
    # Contract schema, assembly & validation
    native/run/src/contracts/schema/experiment_contract.cpp
    native/run/src/contracts/schema/native_import.cpp
    native/run/src/contracts/schema/contract_validation.cpp
    native/run/src/contracts/schema/gas_combustion_model.cpp
    native/run/src/contracts/schema/contract_assembly.cpp
    native/run/src/contracts/schema/contract_v2.cpp
    native/run/src/contracts/schema/local_ports.cpp
    native/run/src/contracts/schema/electrical_circuit.cpp
    native/run/src/contracts/schema/solved_circuit.cpp
    native/run/src/contracts/schema/vent_patches.cpp
    native/run/src/contracts/schema/editor_document.cpp
    # Interactive experiment editing commands
    native/run/src/contracts/editing/experiment_editing.cpp
    native/run/src/contracts/editing/heater_mount.cpp
    native/run/src/contracts/editing/element_editing.cpp
    native/run/src/contracts/editing/geometry_editing.cpp
    native/run/src/contracts/editing/material_editing.cpp
    native/run/src/contracts/editing/shell_editing.cpp
    native/run/src/contracts/editing/enclosure_editing.cpp
    # Enclosure geometry, openings & gas mesh generation
    native/run/src/contracts/enclosure/enclosure_gas_mesh.cpp
    native/run/src/contracts/enclosure/enclosure_medium.cpp
    native/run/src/contracts/enclosure/enclosure_openings.cpp
    native/run/src/contracts/enclosure/explicit_enclosure.cpp
    native/run/src/contracts/enclosure/imported_enclosures.cpp
    # Datasheet-to-physics compiler
    native/run/src/contracts/datasheet/datasheet_builder.cpp
    # Unified Cloud & Desktop lifecycle cycling solver
    native/run/src/lifecycle/lifecycle_solver.cpp
)
target_include_directories(battery_run
    PUBLIC native/run/include
    PRIVATE native/run/src/contracts
)
add_library(battery::run ALIAS battery_run)
target_link_libraries(battery_run PUBLIC battery_native_core nlohmann_json::nlohmann_json)
