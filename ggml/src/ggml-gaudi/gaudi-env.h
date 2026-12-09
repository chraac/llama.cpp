#pragma once

// h1327: the process environment, held in a std::unordered_map.
//
// knob_getenv() called libc getenv() on every read, and getenv is a linear
// scan of the whole environment with a string compare per entry. The backend
// reads it on per-op and per-pass paths (launch(), batch_flush(), the claim
// functions), so that scan was paid dozens of times per op.
//
// The map is rebuilt whenever the `environ` pointer array differs from the
// copy taken when it was built. setenv / unsetenv / putenv each change at
// least one pointer in that array, so the getter stays LIVE: code that changes
// the environment after the first read (the launcher's own GAUDI_SUBMIT
// default, a host test, a bring-up rung) is still seen, and nothing has to be
// reset.
//
// Keys and values are views into the environment's own NAME=VALUE strings, so a
// lookup allocates nothing. Header-only, so any file can ask for a value
// without libc getenv. A name that is changed in-process and must be read
// through libc getenv (GAUDI_SUBMIT in the session) stays on libc getenv.

#include <cstddef>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#    include <stdlib.h>  // _get_environ
inline char ** gaudi_environ() {
    return *_get_environ();
}
#else
// C linkage, exactly as <unistd.h> declares it: a C++-linkage redeclaration is
// a conflicting declaration in any translation unit that includes <unistd.h>.
extern "C" {
extern char ** environ;
}
inline char ** gaudi_environ() {
    return environ;
}
#endif

namespace ggml::gaudi {

// One instance per process. As thread-safe as getenv: concurrent readers are
// fine, and changing the environment while another thread reads it was never
// safe.
class env_snapshot {
  public:
    static env_snapshot & instance() {
        // Never deleted. Teardown code can read a knob after static destruction
        // has begun: the first version of this class was a function-local
        // static, and the shipped route segfaulted at process exit with it.
        static env_snapshot * const snapshot = new env_snapshot();
        return *snapshot;
    }

    // The value of `name`, or nullptr when it is unset. An empty value ("NAME=")
    // reads as "" exactly as getenv returns it.
    const char * find(const char * name) {
        char ** env = gaudi_environ();
        if (!same_array(env)) {
            rebuild(env);
        }
        const auto it = entries_.find(std::string_view(name));
        return it == entries_.end() ? nullptr : it->second.data();
    }

  private:
    env_snapshot() = default;

    // True when `env` is the same array, entry for entry, the map was built
    // from. Any setenv / unsetenv / putenv breaks this.
    bool same_array(char ** env) const {
        if (env == nullptr) {
            return seen_.empty();
        }
        size_t i = 0;
        for (; env[i] != nullptr; ++i) {
            if (i >= seen_.size() || seen_[i] != env[i]) {
                return false;
            }
        }
        return i == seen_.size();
    }

    void rebuild(char ** env) {
        seen_.clear();
        entries_.clear();
        for (char ** e = env; e != nullptr && *e != nullptr; ++e) {
            seen_.push_back(*e);
            const std::string_view entry(*e);
            const size_t           eq = entry.find('=');
            if (eq == std::string_view::npos || eq == 0) {
                continue;  // not a NAME=VALUE string
            }
            // emplace keeps the first of two entries with one name, as getenv does.
            entries_.emplace(entry.substr(0, eq), entry.substr(eq + 1));
        }
    }

    std::vector<const char *>                              seen_;     // the array the map was built from
    std::unordered_map<std::string_view, std::string_view> entries_;  // name -> value, views into `seen_`
};

}  // namespace ggml::gaudi
