#pragma once

// h1327: the only code allowed to change the environment in-process and have
// knob_getenv see it. Test scope only: a host test or a bring-up rung. Do not
// call libc setenv / unsetenv in a test: gaudi-env.h builds its map once per
// process and a change behind its back is not seen.

#include "../gaudi-env.h"

namespace ggml::gaudi {

// A writer for the process's environment view. It adds nothing but access to
// the view's protected setters.
class env_writer : public env_snapshot {
  public:
    static void setenv(const char * name, const char * value, int overwrite) {
        set(name, value, overwrite);
    }

    static void unsetenv(const char * name) {
        unset(name);
    }
};

}  // namespace ggml::gaudi

using ggml::gaudi::env_writer;
