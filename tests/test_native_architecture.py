"""Dependency boundaries: UI/run adapters must never leak into the solver."""
from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"


class NativeArchitectureTests(unittest.TestCase):
    def test_subsystems_do_not_return_to_flat_source_directories(self):
        roots = ["core/src", "core/include/battery_native", "tests", "tools",
                 "visualization/src", "visualization/include/battery_native", "ui/src"]
        for directory in roots:
            files = [p.name for p in (NATIVE / directory).iterdir()
                     if p.suffix in {".hpp", ".cpp", ".cu", ".cuh"}]
            self.assertEqual(files, [], f"Choose a subsystem folder, not {directory}: {files}")

    def test_build_source_paths_exist(self):
        for path in (ROOT / "cmake").glob("*.cmake"):
            for source in re.findall(r'native/[\w/.-]+\.(?:cpp|cu|hpp|cuh)(?:\.in)?\b', path.read_text()):
                self.assertTrue((ROOT / source).is_file(), f"Stale build path in {path}: {source}")

    def test_core_includes_only_core_or_external_headers(self):
        public = NATIVE / "core/include/battery_native"
        for path in (NATIVE / "core").rglob("*"):
            if path.suffix not in {".hpp", ".cpp", ".cu", ".cuh"}:
                continue
            source = path.read_text()
            for header in re.findall(r'#include\s+"battery_native/([^"]+)"', source):
                self.assertTrue((public / header).is_file(), f"Core imports an adapter: {path}: {header}")
            self.assertNotRegex(source, r'#include\s+[<"](?:GL/|GLFW/|imgui|implot|glm/)')
            self.assertNotIn("load_scenario(", source)
            self.assertNotIn("battery_ui/", source)

    def test_solver_public_api_has_no_json_or_graphics(self):
        for path in (NATIVE / "core/include").rglob("*.hpp"):
            self.assertNotIn("nlohmann", path.read_text(), str(path))
        cmake = (ROOT / "cmake/core.cmake").read_text()
        self.assertNotIn("battery_run", cmake)
        self.assertNotIn("battery_visual", cmake)
        self.assertNotIn("native/run/", cmake)
        self.assertNotIn("native/apps/", cmake)

    def test_run_adapter_has_no_viewer_dependency(self):
        for path in (NATIVE / "run").rglob("*"):
            if path.suffix in {".hpp", ".cpp"}:
                self.assertNotRegex(path.read_text(), r'#include\s+[<"](?:GL/|GLFW/|imgui|implot|glm/)')
                self.assertNotIn("visual_frame.hpp", path.read_text())
                self.assertNotIn("battery_ui/", path.read_text())

    def test_physical_state_and_chemistry_do_not_import_solver_api(self):
        public = NATIVE / "core/include/battery_native"
        roots = [public / "simulation/state.hpp", *sorted((public / "chemistry").glob("*.hpp")),
                 public / "gas/transport/orifice.hpp", public / "gas/mixing/gas_surface_exchange.hpp"]
        visited = set()

        def visit(path):
            if path in visited:
                return
            visited.add(path)
            self.assertNotIn(path.name, {"cuda_solver.hpp", "simulation.hpp"}, str(path))
            for header in re.findall(r'#include\s+"battery_native/([^"]+)"', path.read_text()):
                visit(public / header)

        for path in roots:
            visit(path)

    def test_orifice_law_is_owned_by_transport_not_chemistry(self):
        public = NATIVE / "core/include/battery_native"
        chemistry = (public / "chemistry/conversion.hpp").read_text()
        transport = (public / "gas/transport/orifice.hpp").read_text()
        for name in ("gas_orifice_flow", "gas_enthalpy"):
            self.assertNotIn(name, chemistry)
            self.assertIn(name, transport)

    def test_no_old_layout_references_in_active_build(self):
        paths = [ROOT / "CMakeLists.txt", *(ROOT / "cmake").glob("*.cmake")]
        for path in paths:
            self.assertNotIn("native/src/", path.read_text(), str(path))
            self.assertNotIn("native/include", path.read_text(), str(path))

    def test_job_contract_stays_outside_core_and_ui(self):
        for path in (NATIVE / "core").rglob("*"):
            if path.suffix in {".hpp", ".cpp", ".cu", ".cuh"}:
                self.assertNotIn("battery_job/", path.read_text(), str(path))
        for path in (NATIVE / "job").rglob("*"):
            if path.suffix in {".hpp", ".cpp"}:
                self.assertNotRegex(path.read_text(), r'#include\s+[<"](?:GL/|GLFW/|imgui|implot|glm/)')
                self.assertNotIn("battery_ui/", path.read_text())
        build = (ROOT / "cmake/job.cmake").read_text()
        self.assertNotIn("battery_renderer", build)
        self.assertNotIn("battery_visual", build)

    def test_viewer_is_only_a_module_entry_point(self):
        source = (NATIVE / "apps/viewer/main.cpp").read_text()
        self.assertIn("battery_ui/application.hpp", source)
        self.assertIn("battery::ui::run(argc, argv)", source)
        self.assertNotIn("Simulation", source)
        self.assertNotIn("ImGui", source)
        header = (NATIVE / "ui/include/battery_ui/application.hpp").read_text()
        self.assertNotIn("#include", header)

    def test_minimal_presets_disable_optional_layers(self):
        presets = {p["name"]: p for p in json.loads((ROOT / "CMakePresets.json").read_text())["configurePresets"]}
        for name in ("core", "server"):
            options = presets[name]["cacheVariables"]
            for key in ("BATTERY_SIM_BUILD_VIEWER", "BATTERY_SIM_BUILD_TOOLS", "BUILD_TESTING"):
                self.assertEqual(options[key], "OFF")
        self.assertEqual(presets["core"]["cacheVariables"]["BATTERY_SIM_BUILD_RUNTIME"], "OFF")
        self.assertEqual(presets["server"]["cacheVariables"]["BATTERY_SIM_BUILD_RUNTIME"], "ON")

    def test_viewer_session_is_not_a_window(self):
        paths = [NATIVE / "ui/include/battery_ui/viewer_session.hpp",
                 NATIVE / "ui/src/application/viewer_session.cpp"]
        for path in paths:
            source = path.read_text()
            self.assertNotRegex(source, r'#include\s+[<"](?:GL/|GLFW/|imgui|implot|glm/)')
            self.assertNotIn("render/renderer.hpp", source)
            self.assertNotIn("ImGui::", source)
        cmake = (ROOT / "cmake/visualization.cmake").read_text()
        links = re.search(r'target_link_libraries\(battery_viewer_session\b([^)]*)\)', cmake)
        self.assertIsNotNone(links)
        self.assertNotRegex(links[1], r'glfw|imgui|implot|battery_renderer|OpenGL')

    def test_views_do_not_drive_physics(self):
        for directory in ("viewer", "platform", "editor/panels", "editor/views", "editor/forms"):
            for path in (NATIVE / "ui/src" / directory).rglob("*.cpp"):
                source = path.read_text()
                self.assertNotRegex(source, r'(?:->|\.)step\s*\(', str(path))
                self.assertNotIn("make_unique<Simulation>", source, str(path))
                self.assertNotIn("set_colored_kawasaki(", source, str(path))
        bootstrap = (NATIVE / "ui/src/application/application.cpp").read_text()
        self.assertNotIn("ImGui::", bootstrap)
        self.assertNotIn("glfw", bootstrap)

    def test_editor_state_and_commands_do_not_draw_widgets(self):
        for directory in ("editor/state", "editor/commands"):
            for path in (NATIVE / "ui/src" / directory).rglob("*.cpp"):
                source = path.read_text()
                self.assertNotIn("ImGui::", source, str(path))
                self.assertNotRegex(source, r'#include\s+[<"](?:GL/|GLFW/|imgui|implot|glm/)')

    def test_lifecycle_physics_and_medium_catalog_respect_layer_boundaries(self):
        # Layer 1 & Layer 2 own external aging specs and constitutive formulas, not native/run.
        aging_spec = NATIVE / "core/include/battery_native/model/aging_spec.hpp"
        ext_aging = NATIVE / "core/include/battery_native/electrical/external_aging.hpp"
        self.assertTrue(aging_spec.is_file())
        self.assertTrue(ext_aging.is_file())
        self.assertNotIn("nlohmann", aging_spec.read_text())
        self.assertNotIn("nlohmann", ext_aging.read_text())

        solver_cpp = (NATIVE / "run/src/lifecycle/lifecycle_solver.cpp").read_text()
        self.assertIn("battery_native/electrical/external_aging.hpp", solver_cpp)
        # No duplicated fluid property tables or hardcoded external Arrhenius energies in Layer 5.
        self.assertNotIn("Synthetic PAO (E-Fluid)", solver_cpp)
        self.assertNotIn("52000.0", solver_cpp)
        self.assertNotIn("65000.0", solver_cpp)

    def test_experiment_v1_schema_covers_cavity_medium_circulation_and_port_roles(self):
        schema = json.loads((ROOT / "schemas/experiment-v1.schema.json").read_text())
        gm_props = schema["properties"]["assembly"]["properties"]["gas_meshes"]["additionalProperties"]["properties"]
        self.assertIn("cavity_medium", gm_props)
        self.assertIn("circulation", gm_props)
        opening_props = gm_props["openings"]["items"]["properties"]
        self.assertIn("role", opening_props)
        self.assertIn("opening_pressure_pa", opening_props)


if __name__ == "__main__":
    unittest.main()
