#include "battery_ui/editor_document.hpp"
#include "battery_ui/experiment_files.hpp"
#include "battery_native/scenario_document.hpp"
#include <sys/inotify.h>
#include <unistd.h>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Fixture {
    std::filesystem::path path;
    int watcher = -1;
    Fixture() {
        char name[] = "/tmp/battery-editor-memory-XXXXXX";
        const auto dir = mkdtemp(name);
        if (!dir) throw std::runtime_error("mkdtemp failed");
        path = dir;
        watcher = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
        require(watcher >= 0, "Cannot monitor test files");
        require(inotify_add_watch(watcher, dir, IN_OPEN | IN_ACCESS | IN_MODIFY | IN_CREATE |
                                  IN_CLOSE_WRITE | IN_MOVED_TO | IN_DELETE) >= 0, "Cannot watch directory");
    }
    bool events() {
        alignas(inotify_event) char buffer[16384];
        bool found = false;
        while (::read(watcher, buffer, sizeof buffer) > 0) found = true;
        return found;
    }
    ~Fixture() {
        if (watcher >= 0) ::close(watcher);
        std::filesystem::remove_all(path);
    }
};
}
int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected experiment path");
        Fixture files;
        const auto saved = files.path / "experiment.json";
        battery::ui::EditorDocument doc;
        doc.load(argv[1]);
        doc.save(saved); // Explicit Save: establish a private fixture, never alter examples.
        doc.load(saved);
        files.events();
        auto immutable = doc.snapshot();
        doc.field_changed("name");
        doc.draft["name"] = "Unsaved memory draft";
        require(doc.commit_changes() && doc.dirty, "Edit did not mark draft dirty");
        doc.undo();
        doc.redo();
        for (int i = 0; i < 100; ++i) {
            doc.snapshot();
            require(!doc.commit_changes(), "Idle editor committed changes");
        }
        require(immutable->at("name") != doc.draft.at("name"), "Snapshot mutated");
        const auto compiled = doc.compile(); // Same memory path as preview/Run.
        const auto scenario = battery::scenario_from_json(compiled);
        (void)scenario;
        require(!files.events(), "Edit/Undo/Redo/compile/idle accessed experiment files");
        doc.path = files.path / "not-yet-saved.json";
        (void)doc.compile();
        {
            battery::ui::EditorDocument abandoned;
            abandoned.draft = doc.draft;
            abandoned.sidecar = doc.sidecar;
            abandoned.path = files.path / "abandoned.json";
            abandoned.dirty = true;
        }
        require(!files.events(), "Draft destruction or path change performed I/O");
        require(!std::filesystem::exists(doc.path), "Draft unexpectedly saved");
        doc.save(doc.path);
        require(files.events() && !doc.dirty, "Save did not persist/clear dirty flag");
        battery::ui::EditorDocument roundtrip;
        roundtrip.load(doc.path);
        require(roundtrip.draft == doc.draft, "Explicit Save lost edits");
        battery::ui::ExperimentFiles picker;
        picker.refresh(files.path);
        files.events();
        const auto count = picker.entries().size();
        for (int i = 0; i < 100; ++i) {
            require(picker.loaded() && picker.entries().size() == count && picker.error().empty(), "Cached browser changed");
            (void)picker.path();
        }
        require(!files.events(), "Idle file picker read disk");
        std::cout << "Editor: no file I/O during edits/Undo/Redo/compile/idle/destruction; explicit Save roundtrip; cached browser OK\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
