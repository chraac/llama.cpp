#pragma once

// h1327: the only code allowed to change the environment in-process and have
// knob_getenv see it. Test scope only: a host test or a bring-up rung. Do not
// call libc setenv / unsetenv in a test: gaudi-env.h builds its map once per
// process and a change behind its back is not seen.
//
// h1327: the knob tables are built once per process too (each reads its knobs
// in its constructor), so a test that changes a knob must make the tables
// re-read it. The writer does that after every change; production has no
// reset at all.

#include "../gaudi-backend-knobs.h"
#include "../gaudi-env.h"
#include "../gaudi-ops-knobs.h"
#include "../gaudi-scal-pass-knobs.h"
#include "../gaudi-session-knobs.h"

namespace ggml::gaudi {

// A writer for the process's environment view. It adds nothing but access to
// the view's protected setters, and re-reads the knob tables after a change.
class env_writer : public env_snapshot {
  public:
    static void setenv(const char * name, const char * value, int overwrite) {
        set(name, value, overwrite);
        reset_knobs();
    }

    static void unsetenv(const char * name) {
        unset(name);
        reset_knobs();
    }

  private:
    static void reset_knobs() {
        backend_knobs::instance().reset();
        ops_knobs::instance().reset();
        scal_pass_knobs::instance().reset();
        session_knobs::instance().reset();
    }
};

}  // namespace ggml::gaudi

using ggml::gaudi::env_writer;
