#pragma once

// h1327: the process environment, held in a std::unordered_map.
//
// knob_getenv() called libc getenv() on every read, and getenv is a linear
// scan of the whole environment with a string compare per entry. The backend
// reads it on per-op and per-pass paths (launch(), batch_flush(), the claim
// functions), so that scan was paid dozens of times per op.
//
// The map is built once, in the constructor, and a read is a plain lookup. The
// environment cannot change during a run, so nothing is revalidated. A host
// test or a bring-up rung that changes it in-process goes through `env_writer`
// in tests/knob_env.h, the only code allowed to mutate the view. The launcher's
// own GAUDI_SUBMIT default is a libc setenv; nothing reads it through this map.
//
// Keys and values are views into the environment's own NAME=VALUE strings, so a
// lookup allocates nothing. Header-only, so any file can ask for a value
// without libc getenv. A name that is changed in-process and must be read
// through libc getenv (GAUDI_SUBMIT in the session) stays on libc getenv.

#include <cstddef>
#include <cstdlib>
#include <string_view>
#include <unordered_map>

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
    const char * find(const char * name) const {
        const auto it = entries_.find(std::string_view(name));
        return it == entries_.end() ? nullptr : it->second.data();
    }

  protected:
    // For a writer in test scope (tests/knob_env.h): the only way to change the
    // environment in-process and have find() see it. Static because a derived
    // class may not call a protected non-static member through a base object;
    // they act on the one instance, from inside the view.
    static void set(const char * name, const char * value, int overwrite) {
        ::setenv(name, value, overwrite);
        instance().reset();
    }

    static void unset(const char * name) {
        ::unsetenv(name);
        instance().reset();
    }

  private:
    env_snapshot() { reset(); }

    // Rebuild the map from the environment as it is now.
    void reset() {
        entries_.clear();
        for (char ** e = gaudi_environ(); e != nullptr && *e != nullptr; ++e) {
            const std::string_view entry(*e);
            const size_t           eq = entry.find('=');
            if (eq == std::string_view::npos || eq == 0) {
                continue;  // not a NAME=VALUE string
            }
            // emplace keeps the first of two entries with one name, as getenv does.
            entries_.emplace(entry.substr(0, eq), entry.substr(eq + 1));
        }
    }

    std::unordered_map<std::string_view, std::string_view> entries_;
};

}  // namespace ggml::gaudi
