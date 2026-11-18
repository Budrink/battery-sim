#pragma once
#include <functional>
#include <string_view>
#include <utility>

namespace battery::ui::form {
// Scoped field-event routing. The editor binds accepted document fields and
// isolated validation buffers to different handlers. Drawing emits no events.
class FieldChanges {
  public:
    explicit FieldChanges(std::function<void(std::string_view)> handler)
        : handler_(std::move(handler)), previous_(current_) { current_ = this; }
    ~FieldChanges() { current_ = previous_; }
    FieldChanges(const FieldChanges&) = delete;
    FieldChanges& operator=(const FieldChanges&) = delete;
    static void emit(std::string_view field) {
        if (current_ && current_->handler_) current_->handler_(field);
    }
  private:
    std::function<void(std::string_view)> handler_;
    FieldChanges* previous_;
    inline static thread_local FieldChanges* current_ = nullptr;
};
inline void changed(std::string_view field) { FieldChanges::emit(field); }
} // namespace battery::ui::form
