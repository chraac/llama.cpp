/*
 * h1266: the GGML_GAUDI_* knob-registry host gate (card-free).
 *
 * Two jobs:
 *   1. the registry records ONLY reads that go through ggml::gaudi::knob_getenv
 *      — a planted raw getenv() is invisible to the one `[gaudi-knobs]` line,
 *      and the line is emitted exactly once, on demand;
 *   2. the source census bites: a planted unregistered getter is FLAGGED, and
 *      the nine backend files routed at h1266 carry no raw GGML_GAUDI_* getenv
 *      (the non-GGML literals — GAUDI_SUBMIT / GAUDI_SM_DCORE / GAUDI_SCAL_* —
 *      are named exceptions and are not GGML_GAUDI_* knobs).
 *
 * The census plants are the falsifier: if the scanner stops flagging a raw
 * registry read, test-gaudi-knobs fails before the tree's own sources matter.
 */

#include "knob_env.h"
#include "gaudi-env.h"  // h1327: the environment table behind knob_getenv
#include "gaudi-closer-plan.h"  // h1381/h1382: the closer plan predicates
#include "gaudi-ops.h"
#include "gaudi-qids.h"  // h1381: real TPC launch queue ids in the idle-queue tests

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <unistd.h>

#ifndef GAUDI_SOURCE_DIR
#    error "GAUDI_SOURCE_DIR must name the ggml-gaudi source dir (CMake compile definition)"
#endif

namespace {

// The P9 env-allowlist gate reads every GGML_GAUDI_* identifier in the backend
// sources, so this test's own plant names are assembled at runtime — split so
// a host-test fixture is not mistaken for a production knob.
const std::string & knob_prefix() {
    static const std::string p = std::string("GGML_") + "GAUDI_";
    return p;
}

std::string knob_name(const char * tail) {
    return knob_prefix() + tail;
}

// Everything knob_emit() writes lands on stderr; capture a call's output so the
// test can prove what the ONE line does and does not list.
std::string capture_stderr(const std::function<void()> & fn) {
    std::fflush(stderr);
    FILE * tmp = std::tmpfile();
    if (tmp == nullptr) {
        return "<tmpfile failed>";
    }
    const int saved = dup(fileno(stderr));
    dup2(fileno(tmp), fileno(stderr));
    fn();
    std::fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);

    std::rewind(tmp);
    std::string out;
    char        buf[512];
    size_t      n;
    while ((n = std::fread(buf, 1, sizeof(buf), tmp)) > 0) {
        out.append(buf, n);
    }
    std::fclose(tmp);
    return out;
}

std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return {};
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct violation {
    std::string file;
    int         line = 0;
    std::string name;
};

// A raw `getenv(` read of a GGML_GAUDI_* name (or a dynamic name) is a
// violation; a literal that is not GGML_GAUDI_* is a named non-knob exception.
// `knob_getenv(` is not raw: the character before `getenv(` is `_`.
std::vector<violation> scan_source(const std::string & text, const std::string & file) {
    static const std::string needle = "getenv(";
    static const std::string prefix = knob_prefix();

    std::vector<violation> out;
    size_t                 pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        const char prev = pos == 0 ? '\0' : text[pos - 1];
        const bool raw  = !(std::isalnum(static_cast<unsigned char>(prev)) || prev == '_');
        if (raw) {
            size_t arg = pos + needle.size();
            while (arg < text.size() && std::isspace(static_cast<unsigned char>(text[arg]))) {
                ++arg;
            }
            std::string name;
            if (arg < text.size() && text[arg] == '"') {
                const size_t end = text.find('"', arg + 1);
                name             = text.substr(arg + 1, end == std::string::npos ? 0 : end - arg - 1);
            } else {
                name = "<dynamic>";
            }
            const bool allowed = !name.empty() && name != "<dynamic>" && name.compare(0, prefix.size(), prefix) != 0;
            if (!allowed) {
                const int line = 1 + static_cast<int>(std::count(text.begin(),
                    text.begin() + static_cast<std::string::difference_type>(pos), '\n'));
                out.push_back({ file, line, name });
            }
        }
        pos += needle.size();
    }
    return out;
}

const char * const k_routed_files[] = {
    "gaudi-hlthunk-session.cpp", "gaudi-kernel-loader.cpp", "gaudi-host-map.cpp",
    "gaudi-scal-init.cpp",       "gaudi-scal-operands.cpp", "gaudi-scal-stream.cpp",
    "gaudi-launch-mock.cpp",     "gaudi-repack.cpp",        "gaudi-hlthunk-shim.cpp",
    // h1278: the launcher's own GAUDI_SUBMIT read moved to knob_getenv too.
    "gaudi-launch-hlthunk.cpp",
};

// h1278: the raw getenv sites the earlier lane left in headers were routed to
// knob_getenv, so the same census now holds these headers to the one rule.
// gaudi-prof.h's sites sit under GGML_GAUDI_PROFILING and gaudi-mme-desc.h's one
// under the card rung's inline path, but the SOURCE text is always scanned.
const char * const k_routed_headers[] = {
    "gaudi-launch.h", "gaudi-host-cpu-timer.h", "gaudi-timing.h", "gaudi-prof.h",
    "gaudi-mme-desc.h",
};

}  // namespace

// The registry records only knob_getenv reads; the ONE line names the control,
// never the plant; a second emit is silent; a read prints nothing.
TEST(knobs, registry_records_only_knob_getenv_reads) {
    // The registry keys on the name POINTER (production callers pass literals),
    // so keep these alive for the process lifetime.
    static const std::string plant_raw = knob_name("H1266_PLANT_RAW");
    static const std::string plant_ctl = knob_name("H1266_PLANT_CTL");
    const std::string        raw_recorded = plant_raw + "=";

    std::string before = capture_stderr([&] {
        env_writer::setenv(plant_raw.c_str(), "raw", 1);
        const char * raw = std::getenv(plant_raw.c_str());
        ASSERT_NE(raw, nullptr);
        ASSERT_STREQ(raw, "raw");
    });
    EXPECT_TRUE(before.empty()) << "a raw read must not print before the first dispatch";

    std::string control = capture_stderr([&] {
        env_writer::setenv(plant_ctl.c_str(), "ctl", 1);
        const char * v = ggml::gaudi::knob_getenv(plant_ctl.c_str());
        ASSERT_NE(v, nullptr);
        ASSERT_STREQ(v, "ctl");
    });
    EXPECT_TRUE(control.empty()) << "a registry read must not print; the line is emitted on demand";

    const std::string first = capture_stderr([] { ggml::gaudi::knob_emit(); });
    EXPECT_NE(first.find("[gaudi-knobs]"), std::string::npos) << first;
    EXPECT_NE(first.find(plant_ctl + "=ctl"), std::string::npos) << first;
    EXPECT_EQ(first.find(raw_recorded), std::string::npos)
        << "the planted raw getenv was recorded — the registry is not the only reader";

    const std::string second = capture_stderr([] { ggml::gaudi::knob_emit(); });
    EXPECT_TRUE(second.empty()) << "knob_emit must be idempotent (one line per process): " << second;
}

// The census is the gate; this proves it bites on a planted unregistered getter
// and stays silent on the same name read through the registry.
TEST(knobs, census_flags_a_planted_raw_getter) {
    const std::string planted_source = "x = getenv(\"" + knob_name("FAKE_PLANT") + "\");\n";
    const auto plant = scan_source(planted_source, "<plant>");
    ASSERT_EQ(plant.size(), 1u) << "the scanner did not flag a raw knob getenv";
    EXPECT_EQ(plant[0].name, knob_name("FAKE_PLANT"));

    const std::string control_source =
        "x = ggml::gaudi::knob_getenv(\"" + knob_name("FAKE_PLANT") + "\");\n";
    const auto control = scan_source(control_source, "<control>");
    EXPECT_TRUE(control.empty()) << "knob_getenv must not be counted as a raw read";

    const auto dynamic = scan_source("x = std::getenv(name);\n", "<dynamic>");
    EXPECT_EQ(dynamic.size(), 1u) << "a raw dynamic getenv(name) must be flagged";
}

// The real tree: zero raw GGML_GAUDI_* getenv in the nine routed files.
TEST(knobs, routed_backend_files_have_no_raw_GGML_GAUDI_getenv) {
    std::string report;
    for (const char * file : k_routed_files) {
        const std::string path = std::string(GAUDI_SOURCE_DIR) + "/" + file;
        const std::string text = read_file(path);
        ASSERT_FALSE(text.empty()) << "cannot read " << path << " (census would be vacuous)";
        for (const auto & v : scan_source(text, file)) {
            report += v.file + ":" + std::to_string(v.line) + ": raw getenv(\"" + v.name + "\")\n";
        }
    }
    EXPECT_TRUE(report.empty()) << "unregistered GGML_GAUDI_* getenv sites remain:\n" << report;
}

// h1278: the headers routed in this lane carry no raw GGML_GAUDI_* getenv.
TEST(knobs, routed_headers_have_no_raw_GGML_GAUDI_getenv) {
    std::string report;
    for (const char * file : k_routed_headers) {
        const std::string path = std::string(GAUDI_SOURCE_DIR) + "/" + file;
        const std::string text = read_file(path);
        ASSERT_FALSE(text.empty()) << "cannot read " << path << " (census would be vacuous)";
        for (const auto & v : scan_source(text, file)) {
            report += v.file + ":" + std::to_string(v.line) + ": raw getenv(\"" + v.name + "\")\n";
        }
    }
    EXPECT_TRUE(report.empty()) << "unregistered GGML_GAUDI_* getenv sites remain:\n" << report;
}

// h1327: knob_getenv reads a std::unordered_map of the environment, not libc
// getenv. The map is built once, so a change is seen after the view's
// setenv / unsetenv rebuilt it, and not before. This goes through the view
// directly, so the knob registry's record (tested above) is not involved.
TEST(knobs, env_snapshot_sees_a_change_after_it_is_applied) {
    // assembled at runtime: the allowlist gate reads every GGML_GAUDI_* literal
    // in the sources, so a host test's own names must not look like a knob.
    static const std::string    name = knob_name("H1327_ENV_SNAPSHOT");
    static const std::string    late = knob_name("H1327_ENV_SNAPSHOT_LATE");
    ggml::gaudi::env_snapshot & env  = ggml::gaudi::env_snapshot::instance();

    env_writer::unsetenv(name.c_str());
    EXPECT_EQ(env.find(name.c_str()), nullptr) << "an unset name must read as unset";

    env_writer::setenv(name.c_str(), "one", 1);
    ASSERT_NE(env.find(name.c_str()), nullptr);
    EXPECT_STREQ(env.find(name.c_str()), "one");

    env_writer::setenv(name.c_str(), "two", 1);  // overwritten in place
    ASSERT_NE(env.find(name.c_str()), nullptr);
    EXPECT_STREQ(env.find(name.c_str()), "two");

    env_writer::setenv(name.c_str(), "", 1);  // an empty value is "", not unset
    ASSERT_NE(env.find(name.c_str()), nullptr);
    EXPECT_STREQ(env.find(name.c_str()), "");

    env_writer::unsetenv(name.c_str());
    EXPECT_EQ(env.find(name.c_str()), nullptr) << "an unset after the first read must be seen";

    // a name first seen after the map was last rebuilt
    env_writer::setenv(late.c_str(), "late", 1);
    ASSERT_NE(env.find(late.c_str()), nullptr);
    EXPECT_STREQ(env.find(late.c_str()), "late");
    env_writer::unsetenv(late.c_str());
    EXPECT_EQ(env.find(late.c_str()), nullptr);

    // A libc change made behind the view's back is not seen. That is what lets
    // a read be a plain lookup; this is the one deliberate raw setenv in tests/.
    env_writer::setenv(name.c_str(), "two", 1);
    setenv(name.c_str(), "three", 1);
    EXPECT_STREQ(env.find(name.c_str()), "two");
    env_writer::setenv(name.c_str(), "three", 1);
    EXPECT_STREQ(env.find(name.c_str()), "three");
    env_writer::unsetenv(name.c_str());

    // a name that was already in the environment when the map was built
    if (const char * path = std::getenv("PATH"); path != nullptr) {
        EXPECT_STREQ(env.find("PATH"), path);
    }
}

// h1332: the scal-pass default flip (2026-12-10). One shared compare decides
// GGML_GAUDI_SCAL_PASS (ON unless exactly "0"); GGML_GAUDI_SCAL_OPERANDS and
// GGML_GAUDI_SCAL_COPY follow it when unset/empty and never override an
// explicit value; GGML_GAUDI_SCAL_PASS_ROUTE defaults to vendor and follows the
// pass knob back to the raw ring only under the explicit opt-out. All three
// readers are init-time, so the env_writer's table reload makes each arm
// observable here. (The vendor route's invalid-value warning + fallback is
// pinned through the submit path in test-gaudi-scal-stream.)
TEST(knobs, scal_pass_defaults_and_opt_out) {
    auto clear = [] {
        // Route first: a stale invalid value in the host env would otherwise
        // make the table reload print its named warning while the others clear.
        env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_ROUTE");
        env_writer::unsetenv("GGML_GAUDI_SCAL_PASS");
        env_writer::unsetenv("GGML_GAUDI_SCAL_OPERANDS");
        env_writer::unsetenv("GGML_GAUDI_SCAL_COPY");
    };
    clear();

    // all four unset: the pass, the seam, the copy transport and the vendor
    // route are selected.
    EXPECT_FALSE(ggml::gaudi::scal_pass_knob_off());
    EXPECT_TRUE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));
    EXPECT_TRUE(ggml::gaudi::session_knobs::instance().scal_copy());
    EXPECT_EQ((int) ggml::gaudi::scal_pass_knobs::instance().submit_route(),
              (int) ggml::gaudi::scal_pass_route::vendor);

    // the explicit opt-out: GGML_GAUDI_SCAL_PASS=0 turns all of them off / raw,
    // i.e. exactly the pre-change backend.
    env_writer::setenv("GGML_GAUDI_SCAL_PASS", "0", 1);
    EXPECT_TRUE(ggml::gaudi::scal_pass_knob_off());
    EXPECT_FALSE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));
    EXPECT_FALSE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_COPY"));
    EXPECT_FALSE(ggml::gaudi::session_knobs::instance().scal_copy());
    EXPECT_EQ((int) ggml::gaudi::scal_pass_knobs::instance().submit_route(),
              (int) ggml::gaudi::scal_pass_route::raw_ring);

    // an explicit operands/copy value still wins over the pass opt-out.
    env_writer::setenv("GGML_GAUDI_SCAL_OPERANDS", "1", 1);
    env_writer::setenv("GGML_GAUDI_SCAL_COPY", "1", 1);
    EXPECT_TRUE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));
    EXPECT_TRUE(ggml::gaudi::session_knobs::instance().scal_copy());

    // ... and an explicit "0" is OFF even with the pass on.
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS");
    env_writer::setenv("GGML_GAUDI_SCAL_OPERANDS", "0", 1);
    env_writer::setenv("GGML_GAUDI_SCAL_COPY", "0", 1);
    EXPECT_FALSE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));
    EXPECT_FALSE(ggml::gaudi::session_knobs::instance().scal_copy());

    // the pass value: unset and empty are ON; only the literal "0" is OFF.
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS");
    EXPECT_FALSE(ggml::gaudi::scal_pass_knob_off());
    env_writer::setenv("GGML_GAUDI_SCAL_PASS", "", 1);
    EXPECT_FALSE(ggml::gaudi::scal_pass_knob_off());
    env_writer::setenv("GGML_GAUDI_SCAL_PASS", "1", 1);
    EXPECT_FALSE(ggml::gaudi::scal_pass_knob_off());
    env_writer::setenv("GGML_GAUDI_SCAL_PASS", "00", 1);
    EXPECT_FALSE(ggml::gaudi::scal_pass_knob_off());
    env_writer::setenv("GGML_GAUDI_SCAL_PASS", "0", 1);
    EXPECT_TRUE(ggml::gaudi::scal_pass_knob_off());

    // the route's explicit values still win ("0" is the raw-ring opt-out).
    env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUTE", "0", 1);
    EXPECT_EQ((int) ggml::gaudi::scal_pass_knobs::instance().submit_route(),
              (int) ggml::gaudi::scal_pass_route::raw_ring);
    env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUTE", "vendor", 1);
    EXPECT_EQ((int) ggml::gaudi::scal_pass_knobs::instance().submit_route(),
              (int) ggml::gaudi::scal_pass_route::vendor);

    clear();
}

// h1357: the MME default flip. GGML_GAUDI_MME_MUL_MAT and GGML_GAUDI_MME_IN_PASS
// are ON unless exactly "0" (unset and empty are ON); GGML_GAUDI_MME_STATIC_OPCODE
// defaults to "sfg" when unset/empty and keeps any other value; GGML_GAUDI_MME_DT
// is a three-state selector (auto / fp16 / bf16). Both knob classes are checked
// because the claim and supports_op deliberately keep separate copies.
TEST(knobs, mme_defaults_and_opt_outs) {
    auto clear = [] {
        env_writer::unsetenv("GGML_GAUDI_MME_MUL_MAT");
        env_writer::unsetenv("GGML_GAUDI_MME_IN_PASS");
        env_writer::unsetenv("GGML_GAUDI_MME_STATIC_OPCODE");
        env_writer::unsetenv("GGML_GAUDI_MME_DT");
    };
    clear();

    using ggml::gaudi::mme_dt_t;

    // MME_MUL_MAT / MME_IN_PASS: unset and empty are ON (the flagless flip).
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mme_mul_mat());
    EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().mme_mul_mat());
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mme_in_pass());
    env_writer::setenv("GGML_GAUDI_MME_MUL_MAT", "", 1);
    env_writer::setenv("GGML_GAUDI_MME_IN_PASS", "", 1);
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mme_mul_mat());
    EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().mme_mul_mat());
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mme_in_pass());
    // exactly "0" is the opt-out; "1" (and anything else) is ON.
    env_writer::setenv("GGML_GAUDI_MME_MUL_MAT", "0", 1);
    env_writer::setenv("GGML_GAUDI_MME_IN_PASS", "0", 1);
    EXPECT_FALSE(ggml::gaudi::ops_knobs::instance().mme_mul_mat());
    EXPECT_FALSE(ggml::gaudi::backend_knobs::instance().mme_mul_mat());
    EXPECT_FALSE(ggml::gaudi::ops_knobs::instance().mme_in_pass());
    env_writer::setenv("GGML_GAUDI_MME_MUL_MAT", "1", 1);
    env_writer::setenv("GGML_GAUDI_MME_IN_PASS", "1", 1);
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mme_mul_mat());
    EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().mme_mul_mat());
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mme_in_pass());

    // MME_STATIC_OPCODE: unset and empty default to "sfg" (nibble 5).
    env_writer::unsetenv("GGML_GAUDI_MME_STATIC_OPCODE");
    EXPECT_STREQ(ggml::gaudi::session_knobs::instance().mme_static_opcode(), "sfg");
    env_writer::setenv("GGML_GAUDI_MME_STATIC_OPCODE", "", 1);
    EXPECT_STREQ(ggml::gaudi::session_knobs::instance().mme_static_opcode(), "sfg");
    // Any non-empty value keeps its old meaning, including the negative control.
    for (const char * v : { "0", "1", "sfg", "sfg6", "5", "6" }) {
        env_writer::setenv("GGML_GAUDI_MME_STATIC_OPCODE", v, 1);
        EXPECT_STREQ(ggml::gaudi::session_knobs::instance().mme_static_opcode(), v);
    }

    // MME_DT: unset and empty are AUTO; "bf16" pins bf16; any other non-empty
    // value pins fp16 (the pre-flip meaning).
    env_writer::unsetenv("GGML_GAUDI_MME_DT");
    EXPECT_EQ(static_cast<int>(ggml::gaudi::ops_knobs::instance().mme_dt()),
              static_cast<int>(mme_dt_t::auto_));
    EXPECT_EQ(static_cast<int>(ggml::gaudi::backend_knobs::instance().mme_dt()),
              static_cast<int>(mme_dt_t::auto_));
    env_writer::setenv("GGML_GAUDI_MME_DT", "", 1);
    EXPECT_EQ(static_cast<int>(ggml::gaudi::ops_knobs::instance().mme_dt()),
              static_cast<int>(mme_dt_t::auto_));
    EXPECT_EQ(static_cast<int>(ggml::gaudi::backend_knobs::instance().mme_dt()),
              static_cast<int>(mme_dt_t::auto_));
    for (const char * v : { "0", "1", "f16" }) {
        env_writer::setenv("GGML_GAUDI_MME_DT", v, 1);
        EXPECT_EQ(static_cast<int>(ggml::gaudi::ops_knobs::instance().mme_dt()),
                  static_cast<int>(mme_dt_t::fp16)) << v;
        EXPECT_EQ(static_cast<int>(ggml::gaudi::backend_knobs::instance().mme_dt()),
                  static_cast<int>(mme_dt_t::fp16)) << v;
    }
    env_writer::setenv("GGML_GAUDI_MME_DT", "bf16", 1);
    EXPECT_EQ(static_cast<int>(ggml::gaudi::ops_knobs::instance().mme_dt()),
              static_cast<int>(mme_dt_t::bf16));
    EXPECT_EQ(static_cast<int>(ggml::gaudi::backend_knobs::instance().mme_dt()),
              static_cast<int>(mme_dt_t::bf16));

    clear();
}

// h1411: the FP8 and MoE MUL_MAT_ID default flip (2026-12-20). Both knobs are
// default ON in both tables (supports_op/features/set_tensor and the claim):
// unset, empty and exactly "1" are ON; exactly "0" is the same-binary opt-out;
// anything else is ON and the parse !ok flag drives exactly one warning per
// knob per process. GGML_GAUDI_FP8_TPC_PLANE stays strict opt-in (default OFF).
TEST(knobs, fp8_and_mul_mat_id_default_on_tri_state_and_warn_once) {
    using ggml::gaudi::backend_knobs;
    using ggml::gaudi::ops_knobs;

    auto clear = [] {
        env_writer::unsetenv("GGML_GAUDI_FP8");
        env_writer::unsetenv("GGML_GAUDI_MUL_MAT_ID");
        env_writer::unsetenv("GGML_GAUDI_FP8_TPC_PLANE");
    };
    clear();

    // unset, empty and exactly "1" are ON in both tables.
    for (const char * v : { "unset", "", "1" }) {
        if (v[0] == 'u') {
            env_writer::unsetenv("GGML_GAUDI_FP8");
            env_writer::unsetenv("GGML_GAUDI_MUL_MAT_ID");
        } else {
            env_writer::setenv("GGML_GAUDI_FP8", v, 1);
            env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", v, 1);
        }
        EXPECT_TRUE(backend_knobs::instance().fp8()) << v;
        EXPECT_TRUE(ops_knobs::instance().fp8()) << v;
        EXPECT_TRUE(backend_knobs::instance().mul_mat_id()) << v;
        EXPECT_TRUE(ops_knobs::instance().mul_mat_id()) << v;
    }
    // Exactly "0" opts each out independently; the plane knob stays default OFF.
    env_writer::setenv("GGML_GAUDI_FP8", "0", 1);
    env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "0", 1);
    EXPECT_FALSE(backend_knobs::instance().fp8());
    EXPECT_FALSE(ops_knobs::instance().fp8());
    EXPECT_FALSE(backend_knobs::instance().mul_mat_id());
    EXPECT_FALSE(ops_knobs::instance().mul_mat_id());
    EXPECT_FALSE(backend_knobs::instance().fp8_tpc_plane());

    // Invalid values stay ON in both tables, and each knob warns exactly once
    // per process at parse time (both tables parse it; the second is silent).
    ggml::gaudi::fp8::knob_warn_reset_for_test();
    ggml::gaudi::moe::knob_warn_reset_for_test();
    const std::string w1 = capture_stderr([] {
        env_writer::setenv("GGML_GAUDI_FP8", "bogus", 1);
        env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "bogus", 1);
    });
    const std::string fp8_warn  = "ignoring GGML_GAUDI_FP8=\"bogus\"";
    const std::string moe_warn  = "ignoring GGML_GAUDI_MUL_MAT_ID=\"bogus\"";
    EXPECT_NE(w1.find(fp8_warn), std::string::npos) << w1;
    EXPECT_EQ(w1.find(fp8_warn), w1.rfind(fp8_warn)) << "one FP8 warning per process: " << w1;
    EXPECT_NE(w1.find(moe_warn), std::string::npos) << w1;
    EXPECT_EQ(w1.find(moe_warn), w1.rfind(moe_warn)) << "one MUL_MAT_ID warning per process: " << w1;
    EXPECT_TRUE(backend_knobs::instance().fp8());
    EXPECT_TRUE(ops_knobs::instance().fp8());
    EXPECT_TRUE(backend_knobs::instance().mul_mat_id());
    EXPECT_TRUE(ops_knobs::instance().mul_mat_id());
    const std::string w2 = capture_stderr([] {
        env_writer::setenv("GGML_GAUDI_FP8", "2", 1);
        env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "2", 1);
    });
    EXPECT_EQ(w2.find("ignoring GGML_GAUDI_FP8"), std::string::npos) << w2;
    EXPECT_EQ(w2.find("ignoring GGML_GAUDI_MUL_MAT_ID"), std::string::npos) << w2;

    clear();
    EXPECT_TRUE(backend_knobs::instance().fp8());
    EXPECT_TRUE(backend_knobs::instance().mul_mat_id());
    EXPECT_FALSE(backend_knobs::instance().fp8_tpc_plane());
}

// h1417 (FP8 #1) introduced GGML_GAUDI_FP8_MOE_HOIST as opt-in; h1438 makes it
// the default: unset and empty are ON, exactly "0" is OFF, any other non-empty
// value is ON. Read once in ops_knobs::load through knob_getenv (so the census
// line lists it).
TEST(knobs, fp8_moe_hoist_is_default_on_not_zero) {
    using ggml::gaudi::ops_knobs;
    auto clear = [] { env_writer::unsetenv("GGML_GAUDI_FP8_MOE_HOIST"); };
    clear();
    EXPECT_TRUE(ops_knobs::instance().fp8_moe_hoist());
    for (const char * v : { "", "1", "on", "yes" }) {
        env_writer::setenv("GGML_GAUDI_FP8_MOE_HOIST", v, 1);
        EXPECT_TRUE(ops_knobs::instance().fp8_moe_hoist()) << "'" << v << "'";
    }
    for (const char * v : { "0" }) {
        env_writer::setenv("GGML_GAUDI_FP8_MOE_HOIST", v, 1);
        EXPECT_FALSE(ops_knobs::instance().fp8_moe_hoist()) << "'" << v << "'";
    }
    clear();
    EXPECT_TRUE(ops_knobs::instance().fp8_moe_hoist());
}

// h1421 introduced GGML_GAUDI_BF16_CAST_CACHE as opt-in; h1442 makes it the
// default: unset and empty are ON, exactly "0" is OFF, any other non-empty
// value is ON. Read once in ops_knobs::load through knob_getenv.
TEST(knobs, bf16_cast_cache_is_default_on_not_zero) {
    using ggml::gaudi::ops_knobs;
    auto clear = [] { env_writer::unsetenv("GGML_GAUDI_BF16_CAST_CACHE"); };
    clear();
    EXPECT_TRUE(ops_knobs::instance().bf16_cast_cache());
    for (const char * v : { "", "1", "on", "yes" }) {
        env_writer::setenv("GGML_GAUDI_BF16_CAST_CACHE", v, 1);
        EXPECT_TRUE(ops_knobs::instance().bf16_cast_cache()) << "'" << v << "'";
    }
    for (const char * v : { "0" }) {
        env_writer::setenv("GGML_GAUDI_BF16_CAST_CACHE", v, 1);
        EXPECT_FALSE(ops_knobs::instance().bf16_cast_cache()) << "'" << v << "'";
    }
    clear();
    EXPECT_TRUE(ops_knobs::instance().bf16_cast_cache());
}

// h1357: the seam choice. Under AUTO a BF16 weight selects the bf16 seam and an
// F16 weight the fp16 seam; an explicit selector pins the seam regardless of the
// weight (the claim's separate type-match then refuses the mismatched weight).
TEST(knobs, mme_dt_auto_follows_the_weight_and_explicit_pins) {
    using ggml::gaudi::mme_dt_t;
    using ggml::gaudi::mme_seam_is_bf16;

    env_writer::unsetenv("GGML_GAUDI_MME_DT");
    const mme_dt_t auto_dt = ggml::gaudi::backend_knobs::instance().mme_dt();
    ASSERT_EQ(static_cast<int>(auto_dt), static_cast<int>(mme_dt_t::auto_));
    EXPECT_TRUE(mme_seam_is_bf16(auto_dt, GGML_TYPE_BF16));
    EXPECT_FALSE(mme_seam_is_bf16(auto_dt, GGML_TYPE_F16));

    env_writer::setenv("GGML_GAUDI_MME_DT", "bf16", 1);
    const mme_dt_t pinned_bf16 = ggml::gaudi::backend_knobs::instance().mme_dt();
    EXPECT_EQ(static_cast<int>(pinned_bf16), static_cast<int>(mme_dt_t::bf16));
    EXPECT_TRUE(mme_seam_is_bf16(pinned_bf16, GGML_TYPE_BF16));
    // pinned bf16: the seam stays bf16 even for an F16 weight; the claim's
    // type-match is what refuses that combination.
    EXPECT_TRUE(mme_seam_is_bf16(pinned_bf16, GGML_TYPE_F16));

    env_writer::setenv("GGML_GAUDI_MME_DT", "f16", 1);
    const mme_dt_t pinned_f16 = ggml::gaudi::backend_knobs::instance().mme_dt();
    EXPECT_EQ(static_cast<int>(pinned_f16), static_cast<int>(mme_dt_t::fp16));
    EXPECT_FALSE(mme_seam_is_bf16(pinned_f16, GGML_TYPE_BF16));
    EXPECT_FALSE(mme_seam_is_bf16(pinned_f16, GGML_TYPE_F16));

    env_writer::unsetenv("GGML_GAUDI_MME_DT");
}

// h1377: GGML_GAUDI_WAIT_CLOCK_THROTTLE is a strict opt-in (unset/empty/exactly
// "0" = OFF, any other non-empty value = ON), read once through the backend
// knob table.
TEST(knobs, wait_clock_throttle_is_strict_opt_in) {
    auto clear = [] { env_writer::unsetenv("GGML_GAUDI_WAIT_CLOCK_THROTTLE"); };
    clear();
    EXPECT_FALSE(ggml::gaudi::backend_knobs::instance().wait_clock_throttle());

    env_writer::setenv("GGML_GAUDI_WAIT_CLOCK_THROTTLE", "", 1);
    EXPECT_FALSE(ggml::gaudi::backend_knobs::instance().wait_clock_throttle());

    env_writer::setenv("GGML_GAUDI_WAIT_CLOCK_THROTTLE", "0", 1);
    EXPECT_FALSE(ggml::gaudi::backend_knobs::instance().wait_clock_throttle());

    for (const char * v : { "1", "on", "00", "0x0" }) {
        env_writer::setenv("GGML_GAUDI_WAIT_CLOCK_THROTTLE", v, 1);
        EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().wait_clock_throttle()) << v;
    }
    clear();
}

// h1377: a simulated poll loop with the throttled clock still checks the word
// every poll, still times out, and bounds the timeout overrun to one interval.
TEST(knobs, wait_clock_throttle_preserves_completion_and_bounded_timeout) {
    using ggml::gaudi::k_wait_clock_throttle_polls;
    using ggml::gaudi::wait_clock_due;

    EXPECT_TRUE(wait_clock_due(1, false));
    EXPECT_TRUE(wait_clock_due(2, false));
    EXPECT_TRUE(wait_clock_due(1025, false));

    EXPECT_TRUE(wait_clock_due(1, true));
    EXPECT_FALSE(wait_clock_due(2, true));
    EXPECT_FALSE(wait_clock_due(k_wait_clock_throttle_polls - 1, true));
    EXPECT_TRUE(wait_clock_due(k_wait_clock_throttle_polls, true));
    EXPECT_FALSE(wait_clock_due(k_wait_clock_throttle_polls + 1, true));
    EXPECT_TRUE(wait_clock_due(2 * k_wait_clock_throttle_polls, true));

    struct sim_result {
        size_t polls         = 0;
        size_t clock_reads   = 0;
        size_t completed_at  = 0;
        bool   timed_out     = false;
    };
    // The word changes only at `complete_at` (0 = never), the check runs on
    // every poll, each failed poll advances the fake clock `us_per_poll`, and
    // the timeout clock is read only when wait_clock_due says so.
    auto run = [](bool throttle, size_t complete_at, double us_per_poll, double bud) {
        sim_result r;
        double     now = 0.0;
        for (;;) {
            r.polls++;
            now += us_per_poll;
            if (complete_at != 0 && r.polls == complete_at) {
                r.completed_at = r.polls;
                break;
            }
            if (wait_clock_due(r.polls, throttle)) {
                r.clock_reads++;
                if (now > bud) {
                    r.timed_out = true;
                    break;
                }
            }
        }
        return r;
    };

    // OFF: every failed poll reads the clock; times out on poll 101.
    const sim_result off = run(false, 0, 1.0, 100.0);
    EXPECT_TRUE(off.timed_out);
    EXPECT_EQ(off.polls, 101u);
    EXPECT_EQ(off.clock_reads, off.polls);

    // ON: the first failed poll still checks the clock, so the budget bounds
    // from t0; the next check is at poll 1024, within one interval of `bud`.
    const sim_result on = run(true, 0, 1.0, 100.0);
    EXPECT_TRUE(on.timed_out);
    EXPECT_EQ(on.polls, k_wait_clock_throttle_polls);
    EXPECT_EQ(on.clock_reads, 2u);
    EXPECT_LE((double) on.polls * 1.0, 100.0 + (double) k_wait_clock_throttle_polls);

    // ON with the first poll already past the budget: the first check fires.
    const sim_result early = run(true, 0, 10.0, 5.0);
    EXPECT_TRUE(early.timed_out);
    EXPECT_EQ(early.polls, 1u);
    EXPECT_EQ(early.clock_reads, 1u);

    // ON with completion on a non-clock poll: the word check is never skipped.
    const sim_result done = run(true, 5000, 1.0, 100000.0);
    EXPECT_FALSE(done.timed_out);
    EXPECT_EQ(done.polls, 5000u);
    EXPECT_EQ(done.completed_at, 5000u);
    EXPECT_EQ(done.clock_reads, 1u + 5000u / k_wait_clock_throttle_polls);
}

// ---------------------------------------------------------------------------
// h1381 (C-A: GGML_GAUDI_BATCH_CLOSER_EARLY, default ON since h1386), h1382
// (C-C: GGML_GAUDI_BATCH_CLOSER_TAILFOLD, strict opt-in): closer knobs. Pure
// predicates, card-free.
// ---------------------------------------------------------------------------

// C-A default-on parse: unset / empty / exactly "1" = ON; exactly "0" = OFF
// (the same-binary opt-out); anything else is invalid (still ON, the launcher
// warns once).
TEST(knobs, closer_early_is_default_on_with_zero_opt_out) {
    using ggml::gaudi::backend_knobs;
    using ggml::gaudi::closer_opt_in;

    const char * name = "GGML_GAUDI_BATCH_CLOSER_EARLY";
    env_writer::unsetenv(name);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_early_state(), (int) closer_opt_in::on);

    env_writer::setenv(name, "", 1);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_early_state(), (int) closer_opt_in::on);
    env_writer::setenv(name, "0", 1);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_early_state(), (int) closer_opt_in::off);
    env_writer::setenv(name, "1", 1);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_early_state(), (int) closer_opt_in::on);

    for (const char * v : { "2", "on", "true", "00", "01", "0x1", " 1", "1 ", "10" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_EQ((int) backend_knobs::instance().batch_closer_early_state(), (int) closer_opt_in::invalid) << v;
        EXPECT_EQ((int) ggml::gaudi::closer_default_on_parse(v), (int) closer_opt_in::invalid) << v;
        // The launcher treats invalid as ON (early != off).
        EXPECT_NE((int) backend_knobs::instance().batch_closer_early_state(), (int) closer_opt_in::off) << v;
    }
    env_writer::unsetenv(name);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_early_state(), (int) closer_opt_in::on);

    EXPECT_EQ((int) ggml::gaudi::closer_default_on_parse(nullptr), (int) closer_opt_in::on);
    EXPECT_EQ((int) ggml::gaudi::closer_default_on_parse(""), (int) closer_opt_in::on);
    EXPECT_EQ((int) ggml::gaudi::closer_default_on_parse("0"), (int) closer_opt_in::off);
    EXPECT_EQ((int) ggml::gaudi::closer_default_on_parse("1"), (int) closer_opt_in::on);
    env_writer::unsetenv(name);
}

// C-C strict opt-in parse: unset / empty / exactly "0" = OFF; exactly "1" = ON;
// anything else is invalid (OFF, the launcher warns once).
TEST(knobs, closer_tailfold_is_strict_opt_in) {
    using ggml::gaudi::backend_knobs;
    using ggml::gaudi::closer_opt_in;

    const char * name = "GGML_GAUDI_BATCH_CLOSER_TAILFOLD";
    env_writer::unsetenv(name);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_tailfold_state(), (int) closer_opt_in::off);

    env_writer::setenv(name, "", 1);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_tailfold_state(), (int) closer_opt_in::off);
    env_writer::setenv(name, "0", 1);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_tailfold_state(), (int) closer_opt_in::off);
    env_writer::setenv(name, "1", 1);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_tailfold_state(), (int) closer_opt_in::on);

    for (const char * v : { "2", "on", "true", "00", "01", "0x1", " 1", "1 ", "10" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_EQ((int) backend_knobs::instance().batch_closer_tailfold_state(), (int) closer_opt_in::invalid) << v;
        EXPECT_EQ((int) ggml::gaudi::closer_opt_in_parse(v), (int) closer_opt_in::invalid) << v;
    }
    env_writer::unsetenv(name);
    EXPECT_EQ((int) backend_knobs::instance().batch_closer_tailfold_state(), (int) closer_opt_in::off);

    EXPECT_EQ((int) ggml::gaudi::closer_opt_in_parse(nullptr), (int) closer_opt_in::off);
    EXPECT_EQ((int) ggml::gaudi::closer_opt_in_parse(""), (int) closer_opt_in::off);
    EXPECT_EQ((int) ggml::gaudi::closer_opt_in_parse("0"), (int) closer_opt_in::off);
    EXPECT_EQ((int) ggml::gaudi::closer_opt_in_parse("1"), (int) closer_opt_in::on);
    env_writer::unsetenv(name);
}

// h1381 (C-A): idle-TPC-queue selection, the all-queues-used fallback, the
// depth-not-1 / split-closer fallbacks and the knob-off path.
TEST(knobs, closer_early_picks_an_idle_tpc_queue_and_falls_back) {
    using namespace ggml::gaudi;

    std::vector<uint32_t> all_qids;
    for (uint32_t t = 0; t < 24; t++) {
        all_qids.push_back(gaudi2_tpc_qid(t, 0));
    }
    const uint32_t fb = all_qids[0];

    // Knob off: shipped placement (the last op's first queue).
    {
        const auto p = closer_early_select(false, closer_kind::fused, 1, { all_qids[0] }, all_qids, fb);
        EXPECT_FALSE(p.early);
        EXPECT_EQ((int) p.fallback, (int) closer_early_fallback::knob_off);
        EXPECT_EQ(p.qid, fb);
    }
    // 1-queue pass: the first candidate queue not used (TPC 1's queue).
    {
        const auto p = closer_early_select(true, closer_kind::fused, 1, { all_qids[0] }, all_qids, fb);
        EXPECT_TRUE(p.early);
        EXPECT_EQ((int) p.fallback, (int) closer_early_fallback::none);
        EXPECT_EQ(p.qid, gaudi2_tpc_qid(1, 0));
    }
    // 8-queue pass: every used queue is skipped; TPC 8's queue is chosen.
    {
        std::vector<uint32_t> used(all_qids.begin(), all_qids.begin() + 8);
        const auto p = closer_early_select(true, closer_kind::fused, 1, used, all_qids, fb);
        EXPECT_TRUE(p.early);
        EXPECT_EQ(p.qid, gaudi2_tpc_qid(8, 0));
    }
    // 16-queue pass: TPC 16's queue is chosen.
    {
        std::vector<uint32_t> used(all_qids.begin(), all_qids.begin() + 16);
        const auto p = closer_early_select(true, closer_kind::fused, 1, used, all_qids, fb);
        EXPECT_TRUE(p.early);
        EXPECT_EQ(p.qid, gaudi2_tpc_qid(16, 0));
    }
    // 24-part pass: every queue used -> today's placement, all_used.
    {
        const auto p = closer_early_select(true, closer_kind::fused, 1, all_qids, all_qids, fb);
        EXPECT_FALSE(p.early);
        EXPECT_EQ((int) p.fallback, (int) closer_early_fallback::all_used);
        EXPECT_EQ(p.qid, fb);
    }
    // A shrunken candidate set (SRAM-clamped or dcore-masked TPCs) all used.
    {
        std::vector<uint32_t> cand(all_qids.begin(), all_qids.begin() + 4);
        const auto p = closer_early_select(true, closer_kind::fused, 1, cand, cand, fb);
        EXPECT_FALSE(p.early);
        EXPECT_EQ((int) p.fallback, (int) closer_early_fallback::all_used);
        EXPECT_EQ(p.qid, fb);
    }
    // Depth != 1 never moves the closer, even with idle queues available.
    {
        const auto p = closer_early_select(true, closer_kind::fused, 2, { all_qids[0] }, all_qids, fb);
        EXPECT_FALSE(p.early);
        EXPECT_EQ((int) p.fallback, (int) closer_early_fallback::depth_not_1);
        EXPECT_EQ(p.qid, fb);
    }
    // Split closer (fused refused by a diagnostic) falls back too.
    {
        const auto p = closer_early_select(true, closer_kind::split, 1, { all_qids[0] }, all_qids, fb);
        EXPECT_FALSE(p.early);
        EXPECT_EQ((int) p.fallback, (int) closer_early_fallback::not_fused);
        EXPECT_EQ(p.qid, fb);
    }
    // No known TPC launch queues at all.
    {
        const std::vector<uint32_t> no_qids;
        const auto p = closer_early_select(true, closer_kind::fused, 1, no_qids, no_qids, fb);
        EXPECT_FALSE(p.early);
        EXPECT_EQ((int) p.fallback, (int) closer_early_fallback::no_candidates);
        EXPECT_EQ(p.qid, fb);
    }
    // Duplicate/foreign qids in `used_qids` do not confuse the scan.
    {
        const auto p = closer_early_select(true, closer_kind::fused, 1,
                                           { all_qids[0], all_qids[0], gaudi2_tpc_qid(24, 0) }, all_qids, fb);
        EXPECT_TRUE(p.early);
        EXPECT_EQ(p.qid, gaudi2_tpc_qid(1, 0));
    }
}

// h1382 (C-C): the tailfold predicate selects only the depth-1 fused closer on
// a built pass whose closer queue still owns a pending completion word.
TEST(knobs, closer_tailfold_folds_only_the_fused_depth1_closer_queue) {
    using namespace ggml::gaudi;

    const uint32_t q0 = gaudi2_tpc_qid(0, 0);
    const uint32_t q1 = gaudi2_tpc_qid(1, 0);
    const uint32_t q2 = gaudi2_tpc_qid(2, 0);
    const uint64_t w0 = 0x100000000ull;
    const uint64_t w1 = 0x100000004ull;
    const std::unordered_map<uint32_t, uint64_t> pending = { { q0, w0 }, { q1, w1 } };

    {
        const auto p = closer_tailfold_select(true, closer_kind::fused, 1, false, q0, pending);
        EXPECT_TRUE(p.fold);
        EXPECT_EQ(p.pub_va, w0);
    }
    EXPECT_FALSE(closer_tailfold_select(false, closer_kind::fused, 1, false, q0, pending).fold);
    EXPECT_FALSE(closer_tailfold_select(true, closer_kind::fused, 2, false, q0, pending).fold);
    EXPECT_FALSE(closer_tailfold_select(true, closer_kind::split, 1, false, q0, pending).fold);
    EXPECT_FALSE(closer_tailfold_select(true, closer_kind::none, 1, false, q0, pending).fold);
    EXPECT_FALSE(closer_tailfold_select(true, closer_kind::fused, 1, true, q0, pending).fold);
    EXPECT_FALSE(closer_tailfold_select(true, closer_kind::fused, 1, false, q2, pending).fold);
    const std::unordered_map<uint32_t, uint64_t> zero = { { q0, 0 } };
    EXPECT_FALSE(closer_tailfold_select(true, closer_kind::fused, 1, false, q0, zero).fold);
}

// h1381/h1382: C-A and C-C are mutually exclusive in v1; C-A wins and C-C is
// dropped.
TEST(knobs, closer_knobs_mutual_exclusion_c_a_wins) {
    using ggml::gaudi::closer_knobs_resolve;

    {
        const auto s = closer_knobs_resolve(false, false);
        EXPECT_FALSE(s.early);
        EXPECT_FALSE(s.tailfold);
        EXPECT_FALSE(s.tailfold_dropped);
    }
    {
        const auto s = closer_knobs_resolve(true, false);
        EXPECT_TRUE(s.early);
        EXPECT_FALSE(s.tailfold);
        EXPECT_FALSE(s.tailfold_dropped);
    }
    {
        const auto s = closer_knobs_resolve(false, true);
        EXPECT_FALSE(s.early);
        EXPECT_TRUE(s.tailfold);
        EXPECT_FALSE(s.tailfold_dropped);
    }
    {
        // Both requested: C-A wins, C-C dropped.
        const auto s = closer_knobs_resolve(true, true);
        EXPECT_TRUE(s.early);
        EXPECT_FALSE(s.tailfold);
        EXPECT_TRUE(s.tailfold_dropped);
    }
}

// h1381/h1382: the OFF path (C-A="0" with C-C unset/"0"/"") reproduces the
// pre-h1381 closer plan. The expected values below were read from the code
// BEFORE the edit: fused plan selection, chunk counts (op chunks + one tail
// signal per queue + one fused closer chunk) and the wait-index list (each
// queue's last word; the full word list only when the last-word map is empty).
TEST(knobs, closer_knobs_off_path_matches_pre_h1381_plan) {
    using namespace ggml::gaudi;

    struct test_word {
        uint64_t va = 0;
    };
    const uint64_t mail_va = 0x100000000ull;
    std::vector<test_word> build;
    for (uint32_t i = 0; i < 8; i++) {
        build.push_back({ mail_va + (uint64_t) i * 4u });
    }

    // Pre-change plan selection and closer chunk counts (C1 default ON).
    EXPECT_EQ((int) closer_plan_select(true, true, true, true, true), (int) closer_kind::fused);
    EXPECT_EQ((int) closer_plan_select(true, true, true, true, false), (int) closer_kind::split);
    EXPECT_EQ(closer_chunk_count(closer_kind::fused), 1u);
    EXPECT_EQ(closer_chunk_count(closer_kind::split), 2u);

    // Pre-change pass shapes: total chunks = op chunks + n_queues tail signals
    // + 1 fused closer; widx = one last word per queue.
    struct pass_shape {
        uint32_t op_chunks;
        uint32_t queues;
        uint32_t pre_chunks;
        size_t   pre_widx;
    };
    const pass_shape shapes[] = {
        { 1u, 1u, 3u, 1u },
        { 8u, 1u, 10u, 1u },
        { 8u, 8u, 17u, 8u },
        { 16u, 16u, 33u, 16u },
        { 24u, 24u, 49u, 24u },
    };
    for (const pass_shape & s : shapes) {
        std::unordered_map<uint32_t, uint64_t> last;
        for (uint32_t q = 0; q < s.queues; q++) {
            last[gaudi2_tpc_qid(q, 0)] = mail_va + (uint64_t) q * 4u;
        }
        const std::vector<test_word> words = build;
        const auto widx = closer_wait_indices(mail_va, last, words);
        EXPECT_EQ(widx.size(), s.pre_widx) << s.queues << " queue(s)";
        EXPECT_EQ(s.op_chunks + s.queues + closer_chunk_count(closer_kind::fused), s.pre_chunks);
    }

    const std::unordered_map<uint32_t, uint64_t> last1 = { { 20u, mail_va } };
    const auto w1 = closer_wait_indices(mail_va, last1, build);
    ASSERT_EQ(w1.size(), 1u);
    EXPECT_EQ(w1[0], 0u);

    std::unordered_map<uint32_t, uint64_t> last8;
    for (uint32_t q = 0; q < 8u; q++) {
        last8[20u + q] = mail_va + (uint64_t) q * 4u;
    }
    const auto w8 = closer_wait_indices(mail_va, last8, build);
    ASSERT_EQ(w8.size(), 8u);
    for (uint32_t q = 0; q < 8u; q++) {
        EXPECT_NE(std::find(w8.begin(), w8.end(), q), w8.end()) << q;
    }

    // Empty last-word bookkeeping: full word list fallback, in index order.
    const std::unordered_map<uint32_t, uint64_t> none;
    const auto wf = closer_wait_indices(mail_va, none, build);
    ASSERT_EQ(wf.size(), 8u);
    for (uint32_t i = 0; i < 8u; i++) {
        EXPECT_EQ(wf[i], i);
    }
    // No words at all: empty wait list.
    const std::vector<test_word> no_words;
    EXPECT_TRUE(closer_wait_indices(mail_va, none, no_words).empty());

    // The OFF arm is C-A="0" (the same-binary opt-out) and C-C unset/"0"/"".
    // Every OFF spelling resolves to the pre-change plan: no early queue move,
    // no tailfold, and the same wait list as the 3-argument pre-change call.
    {
        const closer_opt_in e_off = closer_default_on_parse("0");
        EXPECT_EQ((int) e_off, (int) closer_opt_in::off);
    }
    for (const char * v : { (const char *) nullptr, "", "0" }) {
        const closer_opt_in st = closer_opt_in_parse(v);
        const bool         on = st == closer_opt_in::on;
        EXPECT_FALSE(on) << (v == nullptr ? "<unset>" : v);
        const closer_knob_selection sel = closer_knobs_resolve(false, on);
        EXPECT_FALSE(sel.early);
        EXPECT_FALSE(sel.tailfold);
        EXPECT_FALSE(sel.tailfold_dropped);

        const closer_early_pick p =
            closer_early_select(sel.early, closer_kind::fused, 1, { 20u }, { 20u }, 20u);
        EXPECT_FALSE(p.early);
        EXPECT_EQ((int) p.fallback, (int) closer_early_fallback::knob_off);
        EXPECT_EQ(p.qid, 20u);

        const std::unordered_map<uint32_t, uint64_t> pending = { { 20u, mail_va } };
        EXPECT_FALSE(closer_tailfold_select(sel.tailfold, closer_kind::fused, 1, false, 20u, pending).fold);
        EXPECT_EQ(closer_wait_indices(mail_va, last8, build, UINT32_MAX), w8);
        EXPECT_EQ(closer_wait_indices(mail_va, last8, build), w8);
    }

    // The tailfold drop only bites when asked: dropping one queue's entry
    // leaves the others; dropping the only queue leaves an EMPTY list (no
    // fallback to the full word list).
    const std::unordered_map<uint32_t, uint64_t> two = { { 20u, mail_va }, { 24u, mail_va + 4u } };
    const auto dropped = closer_wait_indices(mail_va, two, build, 20u);
    ASSERT_EQ(dropped.size(), 1u);
    EXPECT_EQ(dropped[0], 1u);
    const auto sole = closer_wait_indices(mail_va, last1, build, 20u);
    EXPECT_TRUE(sole.empty());
    EXPECT_EQ(closer_wait_indices(mail_va, last1, build), w1);
}

// h1422 Item 3b: the dense BF16 decode GEMV shape gate (GGML_GAUDI_BF16_GEMV_BODY
// = auto, the default). The pure function's table is the p16 card-cell evidence;
// the knob's forced names override it and "auto"/unset resolve through it.
TEST(knobs, bf16_gemv_body_auto_gate_and_force) {
    using ggml::gaudi::bf16_gemv_gate;
    using ggml::gaudi::ops_knobs;

    struct row {
        uint32_t    k;
        uint32_t    n;
        const char * kernel;
        uint32_t    rows;
    };
    // Every measured dense decode shape (Item 2 + Item 3a cells, p16).
    const row measured[] = {
        { 2048, 8192, "ggml_gemv_bf16a_r6", 6 },  // r6 77.7 vs 225.3
        { 256, 8192, "ggml_gemv_bf16a_r2", 2 },   // r2 46.5 vs 53.4 (r6 loses)
        { 2048, 512, "ggml_gemv_bf16a_r6", 6 },   // r6 33.2 vs 41.3
        { 2048, 4096, "ggml_gemv_bf16a_r6", 6 },  // r6 54.4 vs 128.0
        { 4096, 2048, "ggml_gemv_bf16a_r6", 6 },  // r6 48.9 vs 86.8
        { 8192, 256, "ggml_gemv_bf16a_r6", 6 },   // r6 39.4 vs 43.9
        { 8192, 4, "ggml_gemv_bf16a_r2", 2 },     // r2 26.6 vs bf16a 26.4 tie
        { 2048, 32, "ggml_gemv_bf16a_r6", 6 },    // r6 25.7 vs 31.4
        { 2048, 128, "ggml_gemv_bf16a_r6", 6 },   // r6 28.9 vs 32.9
        { 512, 2048, "ggml_gemv_bf16a_r6", 6 },   // r6 39.1 vs bf16a 38.0 (+2.9 %)
        { 2048, 2048, "ggml_gemv_bf16a_r6", 6 },  // r6 43.2 vs 78.9
    };
    for (const row & r : measured) {
        const auto c = bf16_gemv_gate(r.k, r.n);
        EXPECT_STREQ(c.kernel, r.kernel) << r.k << "x" << r.n;
        EXPECT_EQ(c.rows, r.rows) << r.k << "x" << r.n;
    }
    // Boundaries of the two rules: k <= 256 or n < 32 -> r2, else r6.
    EXPECT_STREQ(bf16_gemv_gate(1024, 31).kernel, "ggml_gemv_bf16a_r2"); // n<32
    EXPECT_STREQ(bf16_gemv_gate(1024, 32).kernel, "ggml_gemv_bf16a_r6"); // n>=32
    EXPECT_STREQ(bf16_gemv_gate(4, 31).kernel, "ggml_gemv_bf16a_r2");    // n<32 -> r2
    EXPECT_STREQ(bf16_gemv_gate(256, 32).kernel, "ggml_gemv_bf16a_r2");  // k<=256
    EXPECT_STREQ(bf16_gemv_gate(257, 32).kernel, "ggml_gemv_bf16a_r6");  // 256<k -> r6
    EXPECT_STREQ(bf16_gemv_gate(512, 32).kernel, "ggml_gemv_bf16a_r6");
    EXPECT_STREQ(bf16_gemv_gate(513, 32).kernel, "ggml_gemv_bf16a_r6");  // k>512

    // The knob: unset and "auto" use the gate on any measured shape.
    env_writer::unsetenv("GGML_GAUDI_BF16_GEMV_BODY");
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(2048, 8192), "ggml_gemv_bf16a_r6");
    EXPECT_EQ(ops_knobs::instance().bf16_gemv_rows(2048, 8192), 6u);
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(256, 8192), "ggml_gemv_bf16a_r2");
    EXPECT_EQ(ops_knobs::instance().bf16_gemv_rows(256, 8192), 2u);
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(8192, 4), "ggml_gemv_bf16a_r2");
    EXPECT_EQ(ops_knobs::instance().bf16_gemv_rows(8192, 4), 2u);
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(512, 2048), "ggml_gemv_bf16a_r6");
    EXPECT_EQ(ops_knobs::instance().bf16_gemv_rows(512, 2048), 6u);
    env_writer::setenv("GGML_GAUDI_BF16_GEMV_BODY", "auto", 1);
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(2048, 8192), "ggml_gemv_bf16a_r6");

    // Forced names bypass the gate, including on a shape the gate would not pick.
    env_writer::setenv("GGML_GAUDI_BF16_GEMV_BODY", "bf16a_r2", 1);
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(2048, 8192), "ggml_gemv_bf16a_r2");
    EXPECT_EQ(ops_knobs::instance().bf16_gemv_rows(2048, 8192), 2u);
    env_writer::setenv("GGML_GAUDI_BF16_GEMV_BODY", "bf16a_r6", 1);
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(8192, 4), "ggml_gemv_bf16a_r6");
    EXPECT_EQ(ops_knobs::instance().bf16_gemv_rows(8192, 4), 6u);

    // The removed one-row spelling is unknown now and falls back to auto.
    env_writer::setenv("GGML_GAUDI_BF16_GEMV_BODY", "bf16a", 1);
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(256, 8192), "ggml_gemv_bf16a_r2");
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(2048, 8192), "ggml_gemv_bf16a_r6");
    // Unknown text falls back to auto (the default).
    env_writer::setenv("GGML_GAUDI_BF16_GEMV_BODY", "bogus_body", 1);
    EXPECT_STREQ(ops_knobs::instance().bf16_gemv_kernel(2048, 8192), "ggml_gemv_bf16a_r6");
    env_writer::unsetenv("GGML_GAUDI_BF16_GEMV_BODY");
}


// Step 1/3: f32 / f16a / f16 decode GEMV body selectors. Unset/auto resolve
// through the pure gates; the named old body (f32/f16a/f16) and new names are
// force values; unknown warns and falls back to auto.
TEST(knobs, f32_f16a_f16_gemv_body_selectors) {
    using ggml::gaudi::ops_knobs;
    env_writer::unsetenv("GGML_GAUDI_F32_GEMV_BODY");
    env_writer::unsetenv("GGML_GAUDI_F16A_GEMV_BODY");
    env_writer::unsetenv("GGML_GAUDI_F16_GEMV_BODY");
    ops_knobs::instance().reset();
    EXPECT_STREQ(ops_knobs::instance().f32_gemv_kernel(2048, 256), "ggml_gemv_f32_r6");
    EXPECT_EQ(ops_knobs::instance().f32_gemv_rows(2048, 256), 6u);
    EXPECT_STREQ(ops_knobs::instance().f32_gemv_kernel(2048, 1), "ggml_gemv_f32");
    EXPECT_EQ(ops_knobs::instance().f32_gemv_rows(2048, 1), 1u);
    EXPECT_STREQ(ops_knobs::instance().f16a_gemv_kernel(2048, 8192), "ggml_gemv_f16a_r6");
    EXPECT_EQ(ops_knobs::instance().f16a_gemv_rows(2048, 8192), 6u);
    EXPECT_STREQ(ops_knobs::instance().f16a_gemv_kernel(256, 8192), "ggml_gemv_f16a_r2");
    EXPECT_STREQ(ops_knobs::instance().f16a_gemv_kernel(8192, 4), "ggml_gemv_f16a_r2");
    EXPECT_STREQ(ops_knobs::instance().f16_gemv_kernel(2048, 8192), "ggml_gemv_f16_r2");
    EXPECT_EQ(ops_knobs::instance().f16_gemv_rows(2048, 8192), 2u);
    EXPECT_STREQ(ops_knobs::instance().f16_gemv_kernel(2048, 1), "ggml_gemv_f16");
    // auto is the default.
    env_writer::setenv("GGML_GAUDI_F32_GEMV_BODY", "auto", 1);
    env_writer::setenv("GGML_GAUDI_F16A_GEMV_BODY", "auto", 1);
    env_writer::setenv("GGML_GAUDI_F16_GEMV_BODY", "auto", 1);
    ops_knobs::instance().reset();
    EXPECT_STREQ(ops_knobs::instance().f32_gemv_kernel(2048, 256), "ggml_gemv_f32_r6");
    EXPECT_STREQ(ops_knobs::instance().f16a_gemv_kernel(256, 8192), "ggml_gemv_f16a_r2");
    EXPECT_STREQ(ops_knobs::instance().f16_gemv_kernel(2048, 8192), "ggml_gemv_f16_r2");
    // Forced names bypass the gates (old controls and row names).
    env_writer::setenv("GGML_GAUDI_F32_GEMV_BODY", "f32", 1);
    env_writer::setenv("GGML_GAUDI_F16A_GEMV_BODY", "f16a", 1);
    env_writer::setenv("GGML_GAUDI_F16_GEMV_BODY", "f16", 1);
    ops_knobs::instance().reset();
    EXPECT_STREQ(ops_knobs::instance().f32_gemv_kernel(2048, 256), "ggml_gemv_f32");
    EXPECT_EQ(ops_knobs::instance().f32_gemv_rows(2048, 256), 1u);
    EXPECT_STREQ(ops_knobs::instance().f16a_gemv_kernel(2048, 8192), "ggml_gemv_f16a");
    EXPECT_STREQ(ops_knobs::instance().f16_gemv_kernel(2048, 8192), "ggml_gemv_f16");
    env_writer::setenv("GGML_GAUDI_F32_GEMV_BODY", "f32_r2", 1);
    env_writer::setenv("GGML_GAUDI_F32_GEMV_BODY", "f32_r4", 1);
    env_writer::setenv("GGML_GAUDI_F32_GEMV_BODY", "f32_r6", 1);
    env_writer::setenv("GGML_GAUDI_F16A_GEMV_BODY", "f16a_r2", 1);
    env_writer::setenv("GGML_GAUDI_F16_GEMV_BODY", "f16_r2", 1);
    ops_knobs::instance().reset();
    EXPECT_STREQ(ops_knobs::instance().f32_gemv_kernel(2048, 1), "ggml_gemv_f32_r6");
    EXPECT_EQ(ops_knobs::instance().f32_gemv_rows(2048, 1), 6u);
    EXPECT_STREQ(ops_knobs::instance().f16a_gemv_kernel(2048, 8192), "ggml_gemv_f16a_r2");
    EXPECT_STREQ(ops_knobs::instance().f16_gemv_kernel(2048, 1), "ggml_gemv_f16_r2");
    env_writer::setenv("GGML_GAUDI_F16A_GEMV_BODY", "f16a_r6", 1);
    ops_knobs::instance().reset();
    EXPECT_STREQ(ops_knobs::instance().f16a_gemv_kernel(256, 8192), "ggml_gemv_f16a_r6");
    // Unknown text warns and falls back to auto.
    env_writer::setenv("GGML_GAUDI_F32_GEMV_BODY", "bogus", 1);
    env_writer::setenv("GGML_GAUDI_F16A_GEMV_BODY", "bogus", 1);
    env_writer::setenv("GGML_GAUDI_F16_GEMV_BODY", "bogus", 1);
    ops_knobs::instance().reset();
    EXPECT_STREQ(ops_knobs::instance().f32_gemv_kernel(2048, 256), "ggml_gemv_f32_r6");
    EXPECT_STREQ(ops_knobs::instance().f16a_gemv_kernel(2048, 8192), "ggml_gemv_f16a_r6");
    EXPECT_STREQ(ops_knobs::instance().f16_gemv_kernel(2048, 8192), "ggml_gemv_f16_r2");
    env_writer::unsetenv("GGML_GAUDI_F32_GEMV_BODY");
    env_writer::unsetenv("GGML_GAUDI_F16A_GEMV_BODY");
    env_writer::unsetenv("GGML_GAUDI_F16_GEMV_BODY");
    ops_knobs::instance().reset();
}

// h1422 Job 2: GGML_GAUDI_CAST_BODY = shipped (default) | unroll, read once.
TEST(knobs, cast_body_default_shipped_and_unroll) {
    using ggml::gaudi::ops_knobs;
    env_writer::unsetenv("GGML_GAUDI_CAST_BODY");
    EXPECT_FALSE(ops_knobs::instance().cast_unroll());
    env_writer::setenv("GGML_GAUDI_CAST_BODY", "", 1);
    EXPECT_FALSE(ops_knobs::instance().cast_unroll());
    env_writer::setenv("GGML_GAUDI_CAST_BODY", "shipped", 1);
    EXPECT_FALSE(ops_knobs::instance().cast_unroll());
    env_writer::setenv("GGML_GAUDI_CAST_BODY", "unroll", 1);
    EXPECT_TRUE(ops_knobs::instance().cast_unroll());
    env_writer::setenv("GGML_GAUDI_CAST_BODY", "bogus", 1);
    EXPECT_FALSE(ops_knobs::instance().cast_unroll());
    env_writer::unsetenv("GGML_GAUDI_CAST_BODY");
}
