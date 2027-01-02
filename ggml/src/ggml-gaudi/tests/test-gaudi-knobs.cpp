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
#include "gaudi-cont-claim.h"    // h1443 (h1431 port): the CONT claim form predicate
#include "gaudi-h1441-claims.h"  // h1441: HC post / scalar MUL / attention CONT form predicates
#include "gaudi-h1443-claims.h"  // h1443: MoE dim0-broadcast MUL and narrow decode-only CONCAT form predicates
#include "gaudi-sigmoid-exact-gate.h"  // h1440: the exact-SIGMOID claim's decode-form gate
#include "gaudi-scale-decode-gate.h"  // h1443: the exact-SCALE decode claim's shape gate
#include "gaudi-router-claim.h"  // h1451: the MoE router chain's decode form predicates
#include "gaudi-router-chain.h"  // h1451 Stage B: the fused router chain plan + armed helper
#include "gaudi-ops.h"
#include "gaudi-qids.h"  // h1381: real TPC launch queue ids in the idle-queue tests
#include "gaudi-conv-update-claims.h"  // h1479 L3: the decode conv-update claim forms

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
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

// Whitespace-free view of comment-stripped source: source-scan literals stay
// valid when a formatter re-aligns the code (the h1493 getter literal broke on
// alignment spaces once).
std::string squeeze_ws(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (const unsigned char c : s) {
        if (!std::isspace(c)) {
            out += (char) c;
        }
    }
    return out;
}

// Strip // and /* */ comments so the source census tests the code, not prose.
std::string strip_cc_comments(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (i + 1 < s.size() && s[i] == '/' && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') {
                ++i;
            }
        } else if (i + 1 < s.size() && s[i] == '/' && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                ++i;
            }
            i = (i + 1 < s.size()) ? i + 2 : s.size();
        } else {
            out += s[i++];
        }
    }
    return out;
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

// h1332/h1465: the scal default. GGML_GAUDI_SCAL_OPERANDS and
// GGML_GAUDI_SCAL_COPY follow one rule: unset or empty is ON, exactly "0" is
// OFF, any other value is ON. GGML_GAUDI_SCAL_PASS_ROUTE defaults to vendor and
// "0" is the explicit raw-ring opt-out. All readers are init-time, so the
// env_writer's table reload makes each arm observable here. (The vendor route's
// invalid-value warning + fallback is pinned through the submit path in
// test-gaudi-scal-stream.)
TEST(knobs, scal_pass_defaults_and_opt_out) {
    auto clear = [] {
        // Route first: a stale invalid value in the host env would otherwise
        // make the table reload print its named warning while the others clear.
        env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_ROUTE");
        env_writer::unsetenv("GGML_GAUDI_SCAL_OPERANDS");
        env_writer::unsetenv("GGML_GAUDI_SCAL_COPY");
    };
    clear();

    // all unset: the seam, the copy transport and the vendor route are selected.
    EXPECT_TRUE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));
    EXPECT_TRUE(ggml::gaudi::session_knobs::instance().scal_copy());
    EXPECT_EQ((int) ggml::gaudi::scal_pass_knobs::instance().submit_route(),
              (int) ggml::gaudi::scal_pass_route::vendor);

    // empty is ON too.
    env_writer::setenv("GGML_GAUDI_SCAL_OPERANDS", "", 1);
    EXPECT_TRUE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));

    // any explicit value other than exactly "0" is ON.
    env_writer::setenv("GGML_GAUDI_SCAL_OPERANDS", "1", 1);
    env_writer::setenv("GGML_GAUDI_SCAL_COPY", "1", 1);
    EXPECT_TRUE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));
    EXPECT_TRUE(ggml::gaudi::session_knobs::instance().scal_copy());

    // exactly "0" is OFF.
    env_writer::setenv("GGML_GAUDI_SCAL_OPERANDS", "0", 1);
    env_writer::setenv("GGML_GAUDI_SCAL_COPY", "0", 1);
    EXPECT_FALSE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));
    EXPECT_FALSE(ggml::gaudi::session_knobs::instance().scal_copy());

    // anything else, including "00", is ON.
    env_writer::setenv("GGML_GAUDI_SCAL_OPERANDS", "00", 1);
    EXPECT_TRUE(ggml::gaudi::scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS"));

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

// h1492 (Phase 3 Item 1): GGML_GAUDI_Q8_STRIP_STORE_PARTS = 8 (default) or a
// decimal integer in 1..24; unset/empty/invalid fall back to 1.
TEST(knobs, q8_strip_store_parts_default_and_bounds) {
    using ggml::gaudi::ops_knobs;
    env_writer::unsetenv("GGML_GAUDI_Q8_STRIP_STORE_PARTS");
    EXPECT_EQ(ops_knobs::instance().q8_strip_store_parts(), 8u);
    env_writer::setenv("GGML_GAUDI_Q8_STRIP_STORE_PARTS", "", 1);
    EXPECT_EQ(ops_knobs::instance().q8_strip_store_parts(), 8u);
    for (const char * v : { "1", "8", "24" }) {
        env_writer::setenv("GGML_GAUDI_Q8_STRIP_STORE_PARTS", v, 1);
        EXPECT_EQ(ops_knobs::instance().q8_strip_store_parts(),
                  static_cast<uint32_t>(std::strtoul(v, nullptr, 10)))
            << v;
    }
    for (const char * v : { "0", "25", "-1", "8x", "abc", " 8" }) {
        env_writer::setenv("GGML_GAUDI_Q8_STRIP_STORE_PARTS", v, 1);
        EXPECT_EQ(ops_knobs::instance().q8_strip_store_parts(), 8u) << v;
    }
    env_writer::unsetenv("GGML_GAUDI_Q8_STRIP_STORE_PARTS");
    EXPECT_EQ(ops_knobs::instance().q8_strip_store_parts(), 8u);
}

// h1492 Q4 sibling: GGML_GAUDI_Q4_STRIP_STORE_PARTS = 8 (default) or a
// decimal integer in 1..24; unset/empty/invalid fall back to 8.
TEST(knobs, q4_strip_store_parts_default_and_bounds) {
    using ggml::gaudi::ops_knobs;
    env_writer::unsetenv("GGML_GAUDI_Q4_STRIP_STORE_PARTS");
    EXPECT_EQ(ops_knobs::instance().q4_strip_store_parts(), 8u);
    env_writer::setenv("GGML_GAUDI_Q4_STRIP_STORE_PARTS", "", 1);
    EXPECT_EQ(ops_knobs::instance().q4_strip_store_parts(), 8u);
    for (const char * v : { "1", "8", "24" }) {
        env_writer::setenv("GGML_GAUDI_Q4_STRIP_STORE_PARTS", v, 1);
        EXPECT_EQ(ops_knobs::instance().q4_strip_store_parts(),
                  static_cast<uint32_t>(std::strtoul(v, nullptr, 10)))
            << v;
    }
    for (const char * v : { "0", "25", "-1", "8x", "abc", " 8" }) {
        env_writer::setenv("GGML_GAUDI_Q4_STRIP_STORE_PARTS", v, 1);
        EXPECT_EQ(ops_knobs::instance().q4_strip_store_parts(), 8u) << v;
    }
    env_writer::unsetenv("GGML_GAUDI_Q4_STRIP_STORE_PARTS");
    EXPECT_EQ(ops_knobs::instance().q4_strip_store_parts(), 8u);
}

// h1493 (Phase 3 Item 2): GGML_GAUDI_HOST_ACT_STAGE is STRICT OPT-IN, default
// OFF: only the exact literal "1" enables the host-buffer activation staging
// route; unset, empty, "0" and every other text are OFF (not env_on, whose
// "0" arm is ON). Read once in ops_knobs through knob_getenv (registered in
// the [gaudi-knobs] line); the cast guard reads the cached getter.
TEST(knobs, h1493_host_act_stage_knob_strict_opt_in_default_off) {
    using ggml::gaudi::ops_knobs;
    const char *      name = "GGML_GAUDI_HOST_ACT_STAGE";
    const char *      orig = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_FALSE(ops_knobs::instance().host_act_stage()) << "unset defaults OFF";
    env_writer::setenv(name, "", 1);
    EXPECT_FALSE(ops_knobs::instance().host_act_stage()) << "empty is OFF";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(ops_knobs::instance().host_act_stage()) << "exactly \"0\" is OFF";
    for (const char * v : { "1", "on", "yes", "00", " 1", "1x" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_EQ(ops_knobs::instance().host_act_stage(), std::strcmp(v, "1") == 0) << "\"" << v << "\"";
    }
    env_writer::setenv(name, "1", 1);
    EXPECT_TRUE(ops_knobs::instance().host_act_stage());
    env_writer::unsetenv(name);
    EXPECT_FALSE(ops_knobs::instance().host_act_stage()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }

    const std::string knobs_code = strip_cc_comments(
        read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops-knobs.h"));
    EXPECT_NE(knobs_code.find("str(\"GGML_GAUDI_HOST_ACT_STAGE\")"), std::string::npos)
        << "the knob is read once in ops_knobs (knob_getenv registry)";
    EXPECT_NE(knobs_code.find("host_act_stage() const"), std::string::npos) << "the knob getter exists";
    const std::string ops = strip_cc_comments(read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp"));
    EXPECT_NE(ops.find("ops_knobs::instance().host_act_stage()"), std::string::npos)
        << "desc_cast_wide_act reads the cached getter";
    EXPECT_EQ(ops.find("knob_getenv(\"GGML_GAUDI_HOST_ACT_STAGE\")"), std::string::npos)
        << "gaudi-ops.cpp must not read the knob directly";
}

// h1493 stage fix: the host-activation staging route is scoped to the Q8 strip
// A-cast, and its blocking h2d MUST follow a synchronize() (submit the open
// pass + drain every pending pass), because the producer of the host
// activation can be a Gaudi-claimed MUL in the SAME open pass that has not run
// at graph-build time. The L10 replay loop must likewise retire pending passes
// before re-issuing a recorded copy. Whitespace-tolerant source scans.
TEST(knobs, h1493_host_act_stage_fix_staging_order_and_scope) {
    const std::string ops = squeeze_ws(strip_cc_comments(read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp")));
    EXPECT_NE(ops.find("boolstage_host_act=false)"), std::string::npos)
        << "desc_cast_wide_act has a trailing stage_host_act default";
    const std::string guard = "if(stage_host_act&&ops_knobs::instance().host_act_stage())";
    const size_t      branch = ops.find(guard);
    ASSERT_NE(branch, std::string::npos) << "staging is gated by stage_host_act AND the cached knob";

    // Inside the staging branch: synchronize() strictly before copy_h2d, the
    // note strictly after the copy, and no reliance on the old range drain.
    const size_t sync_at = ops.find("if(l.flush_pass()!=0||l.synchronize()!=0)", branch);
    const size_t copy_at = ops.find("gaudi_session_copy_h2d(fd,stage_va,x->data,bytes)", branch);
    const size_t note_at = ops.find("pass_cache_note_h2d(stage_va,", branch);
    ASSERT_NE(sync_at, std::string::npos) << "staging must flush + synchronize before the copy";
    ASSERT_NE(copy_at, std::string::npos);
    ASSERT_NE(note_at, std::string::npos);
    EXPECT_LT(sync_at, copy_at) << "synchronize() (submit + drain) must precede copy_h2d";
    EXPECT_LT(copy_at, note_at) << "the copy is noted after it lands";
    const size_t branch_end = ops.find("autod=ggml::gaudi::gaudi_build(l,kernel,{cast_items,n_tok},ggml::gaudi::in(x),", branch);
    ASSERT_NE(branch_end, std::string::npos) << "the direct-cast fallback follows the staging branch";
    const std::string stage_block = ops.substr(branch, branch_end - branch);
    EXPECT_EQ(stage_block.find("launcher_drain_for_range"), std::string::npos)
        << "staging must not rely on the already-submitted-only range drain";

    // Scope: ONLY the Q8 strip call site passes stage_host_act=true; the Q4
    // strip call (same cast helper, same shape) keeps the default (false).
    EXPECT_NE(ops.find("desc_cast_wide_act(l,\"ggml_cast_f32_to_f16\",x,a16_va,k,n_tok,1u,0u,0u,true)"),
              std::string::npos)
        << "the Q8 strip claim opts into staging";
    EXPECT_NE(ops.find("desc_cast_wide_act(l,\"ggml_cast_f32_to_f16\",x,a16_va,k,n_tok,1u))"), std::string::npos)
        << "the Q4 strip claim must stay on the default (no staging)";

    // The L10 replay loop drains pending passes through the retiring helper
    // before its copies run.
    const std::string lh = squeeze_ws(
        strip_cc_comments(read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-launch-hlthunk.cpp")));
    EXPECT_NE(lh.find("prepared_replay_h2ds_retiring(*hit,hi,(uint32_t)i,[this](){returnbatch_wait_all();},"
                      "[this](constprepared_pass_table::h2d_copy&h){returnreplay_h2d(h);})"),
              std::string::npos)
        << "the replay loop must call batch_wait_all before re-issuing staged copies";

    // The retiring helper itself drains BEFORE prepared_replay_h2ds.
    const std::string pt =
        squeeze_ws(strip_cc_comments(read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-pass-table.h")));
    const size_t help_at = pt.find("inlineboolprepared_replay_h2ds_retiring(");
    ASSERT_NE(help_at, std::string::npos) << "the retiring helper exists";
    const size_t help_drain = pt.find("if(!drain())", help_at);
    const size_t help_copy  = pt.find("returnprepared_replay_h2ds(e,cursor,pass_ordinal,copy);", help_at);
    ASSERT_NE(help_drain, std::string::npos);
    ASSERT_NE(help_copy, std::string::npos);
    EXPECT_LT(help_drain, help_copy) << "drain must precede the copy in the retiring helper";
}

// h1441: the three compound-sigmoid-island knobs. Default ON, `=0` off:
// unset, empty and any value but exactly "0" are ON; exactly "0" is OFF.
TEST(knobs, h1441_claim_knobs_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;

    const char * names[3] = { "GGML_GAUDI_HC_POST", "GGML_GAUDI_CLAIM_MUL_SCALAR", "GGML_GAUDI_CLAIM_CONT_ATTN" };
    auto         getter   = [](int i) -> bool {
        const backend_knobs & k = backend_knobs::instance();
        return i == 0 ? k.hc_post() : i == 1 ? k.claim_mul_scalar() : k.claim_cont_attn();
    };
    std::string saved[3];
    bool        had[3] = {};
    for (int i = 0; i < 3; i++) {
        if (const char * v = std::getenv(names[i])) {
            had[i]   = true;
            saved[i] = v;
        }
    }

    for (int i = 0; i < 3; i++) {
        env_writer::unsetenv(names[i]);
        EXPECT_TRUE(getter(i)) << names[i] << " unset";
        env_writer::setenv(names[i], "", 1);
        EXPECT_TRUE(getter(i)) << names[i] << " empty";
        env_writer::setenv(names[i], "0", 1);
        EXPECT_FALSE(getter(i)) << names[i] << "=\"0\"";
        for (const char * v : { "1", "on", "yes" }) {
            env_writer::setenv(names[i], v, 1);
            EXPECT_TRUE(getter(i)) << names[i] << "=\"" << v << "\"";
        }
        env_writer::unsetenv(names[i]);
        EXPECT_TRUE(getter(i)) << names[i] << " restored unset";
    }
    for (int i = 0; i < 3; i++) {
        if (had[i]) {
            env_writer::setenv(names[i], saved[i].c_str(), 1);
        }
    }
}

// h1441: the form predicates (gaudi-h1441-claims.h) against the Qwen4 graph
// forms and their refusals. Admitted: the DSV4_HC_POST identity comb at decode
// and prefill, its {4,1} x2.0 SIGMOID-fed SCALE, the scalar-b MUL over
// {2048,1} and {2048,4,1}, and the attention gate's strided CONT. Everything
// else stays on the CPU.
TEST(knobs, h1441_form_predicates_model_shapes_and_refusals) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::cont_attn_claim_refusal;
    using ggml::gaudi::hc_post_claim_refusal;
    using ggml::gaudi::hc_post_scale_claim_refusal;
    using ggml::gaudi::mul_scalar_claim_refusal;

    // --- A: GGML_OP_DSV4_HC_POST ------------------------------------------
    {
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
        ggml_tensor * r  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);
        ggml_tensor * p  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1);
        ggml_tensor * op = ggml_dsv4_hc_post(ctx, x, r, p, nullptr);
        ASSERT_EQ(op->op, GGML_OP_DSV4_HC_POST);
        EXPECT_EQ(hc_post_claim_refusal(op), nullptr) << "decode shape";

        // every n_tokens is admitted: the resolve probe builds at
        // n_tokens_per_seq * n_seqs, so prefill must be claimable too.
        ggml_tensor * x8  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8);
        ggml_tensor * r8  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 8);
        ggml_tensor * p8  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);
        ggml_tensor * op8 = ggml_dsv4_hc_post(ctx, x8, r8, p8, nullptr);
        EXPECT_EQ(hc_post_claim_refusal(op8), nullptr) << "prefill shape";

        // comb != nullptr is refused (the op is claimed for the identity comb
        // only).
        ggml_tensor * comb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, 1);
        ggml_tensor * opc  = ggml_dsv4_hc_post(ctx, x, r, p, comb);
        EXPECT_STREQ(hc_post_claim_refusal(opc), "comb != nullptr");

        // non-F32 stays on the CPU (ggml_dsv4_hc_post admits F32/BF16 only).
        ggml_tensor * xh  = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, 2048, 1, 1);
        ggml_tensor * rh  = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, 2048, 4, 1);
        ggml_tensor * ph  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 4, 1);
        ggml_tensor * oph = ggml_dsv4_hc_post(ctx, xh, rh, ph, nullptr);
        EXPECT_STREQ(hc_post_claim_refusal(oph), "not F32");
    }

    // --- A: the {4,1} x2.0 SCALE that feeds the fused op -------------------
    {
        ggml_tensor * inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1);
        ggml_tensor * sig    = ggml_sigmoid(ctx, inject);
        ggml_tensor * w      = ggml_scale(ctx, sig, 2.0f);
        EXPECT_EQ(hc_post_scale_claim_refusal(w), nullptr) << "the HC post weight";

        ggml_tensor * w3 = ggml_scale(ctx, sig, 3.0f);
        EXPECT_STREQ(hc_post_scale_claim_refusal(w3), "scale != 2.0");

        ggml_tensor * wb = ggml_scale_bias(ctx, sig, 2.0f, 0.5f);
        EXPECT_STREQ(hc_post_scale_claim_refusal(wb), "bias != 0");

        // decode-only: at n_tokens > 1 w is {4, T}, not the tiny {4,1}.
        ggml_tensor * inject8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);
        ggml_tensor * sig8    = ggml_sigmoid(ctx, inject8);
        ggml_tensor * w8      = ggml_scale(ctx, sig8, 2.0f);
        EXPECT_STREQ(hc_post_scale_claim_refusal(w8), "not the HC post weight shape {4,1}");

        // the producer must be the SIGMOID (no other SCALE node is admitted).
        ggml_tensor * ns = ggml_scale(ctx, inject, 2.0f);
        EXPECT_STREQ(hc_post_scale_claim_refusal(ns), "src not SIGMOID");
    }

    // --- B: the scalar-broadcast MUL --------------------------------------
    {
        ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
        ggml_tensor * b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_tensor * m  = ggml_mul(ctx, a, b);
        EXPECT_EQ(mul_scalar_claim_refusal(m), nullptr) << "shared_expert_gate shape";

        ggml_tensor * ap = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);
        ggml_tensor * mp = ggml_mul(ctx, ap, b);
        EXPECT_EQ(mul_scalar_claim_refusal(mp), nullptr) << "ple_gate {2048,4,1} shape";

        ggml_tensor * w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
        ggml_tensor * mw = ggml_mul(ctx, a, w);
        EXPECT_STREQ(mul_scalar_claim_refusal(mw), "b not scalar {1,1}");

        ggml_tensor * s1    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
        ggml_tensor * msame = ggml_mul(ctx, a, s1);
        EXPECT_NE(mul_scalar_claim_refusal(msame), nullptr) << "same-shape MUL is the existing claim's";

        ggml_tensor * a1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 4);
        ggml_tensor * m1 = ggml_mul(ctx, a1, b);
        EXPECT_STREQ(mul_scalar_claim_refusal(m1), "a dim0 == 1 (same-shape/broadcast form owns it)");

        ggml_tensor * af = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2048, 1);
        ggml_tensor * bf = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1);
        ggml_tensor * mf = ggml_mul(ctx, af, bf);
        EXPECT_STREQ(mul_scalar_claim_refusal(mf), "not F32");
    }

    // --- C: the attention gate's strided CONT ------------------------------
    {
        ggml_tensor * qfull = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 1);
        ggml_tensor * gate =
            ggml_view_3d(ctx, qfull, 256, 16, 1, 4 * 256 * 2, 4 * 256 * 2 * 16, 4 * 256);
        ggml_tensor * c = ggml_cont_2d(ctx, gate, 256 * 16, 1);
        ASSERT_EQ(c->op, GGML_OP_CONT);
        EXPECT_EQ(cont_attn_claim_refusal(c), nullptr) << "attention gate decode form";

        // the Q half of the same packed view (offset 0) is not the gate.
        ggml_tensor * qview = ggml_view_3d(ctx, qfull, 256, 16, 1, 4 * 256 * 2, 4 * 256 * 2 * 16, 0);
        ggml_tensor * cq    = ggml_cont_2d(ctx, qview, 256 * 16, 1);
        EXPECT_STREQ(cont_attn_claim_refusal(cq), "not the gate half offset");

        // decode only: prefill stays on the CPU.
        ggml_tensor * qfull8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 8);
        ggml_tensor * gate8 =
            ggml_view_3d(ctx, qfull8, 256, 16, 8, 4 * 256 * 2, 4 * 256 * 2 * 16, 4 * 256);
        ggml_tensor * c8 = ggml_cont_2d(ctx, gate8, 256 * 16, 8);
        EXPECT_STREQ(cont_attn_claim_refusal(c8), "not decode 2-D dst");

        // the h1431 stream-mean 2-D densify (2-D view, dense dim0) is not
        // admitted by this predicate.
        ggml_tensor * gated = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);
        ggml_tensor * mixed = ggml_view_2d(ctx, gated, 2048, 1, 2048 * 4 * 4, 0);
        ggml_tensor * c2    = ggml_cont(ctx, mixed);
        EXPECT_STREQ(cont_attn_claim_refusal(c2), "not the packed Q+gate row stride");

        // a non-doubled row stride is not the packed Q+gate layout.
        ggml_tensor * gs = ggml_view_3d(ctx, qfull, 256, 16, 1, 4 * 256, 4 * 256 * 16, 4 * 256);
        ggml_tensor * cs = ggml_cont_2d(ctx, gs, 256 * 16, 1);
        EXPECT_STREQ(cont_attn_claim_refusal(cs), "not the packed Q+gate row stride");

        // non-F32 stays on the CPU.
        ggml_tensor * qf16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8192, 1);
        ggml_tensor * gf16 = ggml_view_3d(ctx, qf16, 256, 16, 1, 2 * 256 * 2, 2 * 256 * 2 * 16, 2 * 256);
        ggml_tensor * cf16 = ggml_cont_2d(ctx, gf16, 256 * 16, 1);
        EXPECT_STREQ(cont_attn_claim_refusal(cf16), "not F32");
    }

    ggml_free(ctx);
}

// h1443: GGML_GAUDI_CLAIM_MUL_DIM0 is default ON, `=0` off: ON for unset,
// empty and any value but exactly "0"; OFF for exactly "0".
TEST(knobs, h1443_claim_mul_dim0_knob_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char * name = "GGML_GAUDI_CLAIM_MUL_DIM0";
    const char * orig = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().claim_mul_dim0()) << "unset";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().claim_mul_dim0()) << "empty";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().claim_mul_dim0()) << "\"0\"";
    for (const char * v : { "1", "on", "yes" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().claim_mul_dim0()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().claim_mul_dim0()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1443: the dim0-broadcast MUL form predicate (gaudi-h1443-claims.h) against
// the Qwen4 MoE weighted-combine shape and its refusals. Admitted: the decode
// {2048,8,1} x {1,8,1} f32 form. Refused: the hc-combine k=4 form, prefill,
// scalar and same-shape b, non-f32, non-contiguous b, and non-MUL nodes.
TEST(knobs, h1443_mul_dim0_form_predicates_model_shape_and_refusals) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::mul_dim0_claim_refusal;

    // --- the admitted MoE weighted-combine decode form {2048,8,1} x {1,8,1} ---
    ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 8, 1);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, 1);
    ggml_tensor * m = ggml_mul(ctx, a, b);
    ASSERT_EQ(m->op, GGML_OP_MUL);
    EXPECT_EQ(m->ne[0], 2048);
    EXPECT_EQ(m->ne[1], 8);
    EXPECT_EQ(m->ne[2], 1);
    EXPECT_EQ(mul_dim0_claim_refusal(m), nullptr) << "MoE weighted-combine shape";

    // the hc-combine multiply is {2048,4,1} x {1,4,1}: a different family.
    ggml_tensor * ah = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);
    ggml_tensor * bh = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 4, 1);
    ggml_tensor * mh = ggml_mul(ctx, ah, bh);
    EXPECT_STREQ(mul_dim0_claim_refusal(mh), "not the MoE weighted shape {2048,8,1}");

    // decode only: a prefill-shaped pair (token axis 2) stays on the CPU.
    ggml_tensor * a8 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 8, 2);
    ggml_tensor * b8 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, 2);
    ggml_tensor * m8 = ggml_mul(ctx, a8, b8);
    EXPECT_STREQ(mul_dim0_claim_refusal(m8), "not decode (token axis != 1)");

    // the scalar-broadcast form (b {1,1,1}) is the h1441 claim's, not this one.
    ggml_tensor * bs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * ms = ggml_mul(ctx, a, bs);
    EXPECT_STREQ(mul_dim0_claim_refusal(ms), "b not {1,8,1,1}");

    // a same-shape b is the existing MUL claim's, not this one.
    ggml_tensor * bfull  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 8, 1);
    ggml_tensor * mfull  = ggml_mul(ctx, a, bfull);
    EXPECT_STREQ(mul_dim0_claim_refusal(mfull), "b not {1,8,1,1}");

    // non-contiguous b (dim1 stride 8 B instead of 4 B) is refused.
    ggml_tensor * bbase = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 16, 1);
    ggml_tensor * bnc   = ggml_view_3d(ctx, bbase, 1, 8, 1, 2 * 4, 2 * 4 * 16, 0);
    ggml_tensor * mnc   = ggml_mul(ctx, a, bnc);
    EXPECT_STREQ(mul_dim0_claim_refusal(mnc), "not contiguous");

    // non-F32 stays on the CPU.
    ggml_tensor * af = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 2048, 8, 1);
    ggml_tensor * bf = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 1, 8, 1);
    ggml_tensor * mf = ggml_mul(ctx, af, bf);
    EXPECT_STREQ(mul_dim0_claim_refusal(mf), "not F32");

    // a non-MUL node is refused.
    ggml_tensor * ma = ggml_add(ctx, a, a);
    EXPECT_STREQ(mul_dim0_claim_refusal(ma), "not MUL");

    ggml_free(ctx);
}

// h1440 Item 2: GGML_GAUDI_SIGMOID_EXACT was strict opt-in; the user's
// decision of 2026-12-23 makes it default ON in the not_zero form: unset,
// empty and any value but exactly "0" are ON; the literal "0" is the opt-out.
TEST(knobs, h1440_sigmoid_exact_knob_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char * name = "GGML_GAUDI_SIGMOID_EXACT";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().sigmoid_exact()) << "unset";
    for (const char * v : { "", "1", "on", "yes", "00" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().sigmoid_exact()) << "\"" << v << "\"";
    }
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().sigmoid_exact()) << "\"0\"";
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().sigmoid_exact()) << "restored unset";
}

// h1440 Item 2: the SIGMOID exact-claim shape gate
// (gaudi-sigmoid-exact-gate.h). Admitted: exactly the three large decode forms
// (hc_gate {8192}, z gate {128,32} view of the 12288-wide qkvz row, attention
// gate dense {4096}). The three tiny forms are refused with stable strings:
// hc_inject {4,1} (80), beta {1,32} (30) and the scalar {1,1} (41). Also
// refused: prefill, every other shape/stride, non-f32, non-contiguous sources,
// and non-SIGMOID/non-UNARY nodes.
TEST(knobs, h1440_sigmoid_exact_form_predicates_model_shapes_and_refusals) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::sigmoid_exact_claim_refusal;
    using ggml::gaudi::sigmoid_exact_form_refusal;

    // --- the three admitted decode model forms ------------------------------
    // hc_gate: dense {8192, 1} (build_hc_mix: gate = w_up {256, 8192} * lo).
    ggml_tensor * hc_src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8192);
    ggml_tensor * hc     = ggml_sigmoid(ctx, hc_src);
    ASSERT_EQ(hc->ne[0], 8192);
    ASSERT_EQ(hc->ne[1], 1);
    ASSERT_EQ(hc_src->nb[1], (size_t) 32768);
    ASSERT_EQ(hc_src->nb[2], (size_t) 32768);
    ASSERT_EQ(hc_src->nb[3], (size_t) 32768);
    EXPECT_EQ(sigmoid_exact_claim_refusal(hc), nullptr) << "hc_gate decode form";

    // beta gate: ba {64, 1} -> view_4d(1, 32, 1, 1, nb1=4, nb2=256, nb3=256).
    // TINY FORM, refused since h1443b (the 2026-12-23 card A/B).
    ggml_tensor * ba   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);
    ggml_tensor * beta = ggml_view_4d(ctx, ba, 1, 32, 1, 1, 4, ba->nb[1], ba->nb[1], 0);
    ASSERT_EQ(ba->nb[1], (size_t) 256);
    ASSERT_EQ(beta->nb[1], (size_t) 4);
    ASSERT_EQ(beta->nb[2], (size_t) 256);
    ASSERT_EQ(beta->nb[3], (size_t) 256);
    ggml_tensor * beta_sig = ggml_sigmoid(ctx, beta);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(beta_sig), "tiny form refused: beta {1,32}")
        << "beta gate is a tiny form";

    // z gate: qkvz {12288, 1} -> z view_2d(4096,1, nb1=49152) ->
    // view_4d(128, 32, 1, 1, nb1=512, nb2=49152, nb3=49152)
    ggml_tensor * qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12288, 1);
    ggml_tensor * z2d  = ggml_view_2d(ctx, qkvz, 4096, 1, qkvz->nb[1], 8192 * 4);
    ggml_tensor * z    = ggml_view_4d(ctx, z2d, 128, 32, 1, 1, 512, z2d->nb[1], z2d->nb[1], 0);
    ASSERT_EQ(qkvz->nb[1], (size_t) 49152);
    ASSERT_EQ(z->nb[1], (size_t) 512);
    ASSERT_EQ(z->nb[2], (size_t) 49152);
    ASSERT_EQ(z->nb[3], (size_t) 49152);
    ggml_tensor * z_sig = ggml_sigmoid(ctx, z);
    EXPECT_EQ(sigmoid_exact_claim_refusal(z_sig), nullptr) << "z gate decode form";

    // --- prefill: token/sequence dimension > 1 is refused -------------------
    ggml_tensor * hc_pre_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 2);
    ggml_tensor * hc_pre     = ggml_sigmoid(ctx, hc_pre_src);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(hc_pre), "token dimension > 1") << "hc_gate prefill";

    ggml_tensor * ba8   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
    ggml_tensor * beta8 = ggml_view_4d(ctx, ba8, 1, 32, 2, 1, 4, ba8->nb[1], ba8->nb[1] * 2, 0);
    ggml_tensor * beta_pre = ggml_sigmoid(ctx, beta8);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(beta_pre), "token dimension > 1") << "beta prefill";

    ggml_tensor * qkvz8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12288, 2);
    ggml_tensor * z2d8  = ggml_view_2d(ctx, qkvz8, 4096, 2, qkvz8->nb[1], 8192 * 4);
    ggml_tensor * z8    = ggml_view_4d(ctx, z2d8, 128, 32, 2, 1, 512, z2d8->nb[1], z2d8->nb[1] * 2, 0);
    ggml_tensor * z_pre = ggml_sigmoid(ctx, z8);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(z_pre), "token dimension > 1") << "z prefill";

    // --- dense shapes of the same element counts are not the views ----------
    ggml_tensor * dense_beta = ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 32));
    EXPECT_STREQ(sigmoid_exact_claim_refusal(dense_beta), "tiny form refused: beta {1,32}")
        << "the unaligned fixture's dense {1,32} reshape is refused as a tiny form";

    ggml_tensor * dense_z = ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 32));
    EXPECT_STREQ(sigmoid_exact_claim_refusal(dense_z), "z gate stride mismatch");

    ggml_tensor * dense_256 = ggml_sigmoid(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256));
    EXPECT_STREQ(sigmoid_exact_claim_refusal(dense_256), "not a decode model form");

    // the attention gate's cont_2d output IS dense {4096, 1} (admitted since the
    // 2026-12-23 widening; before it this case was refused)
    ggml_tensor * dense_4096 = ggml_sigmoid(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096));
    EXPECT_EQ(sigmoid_exact_claim_refusal(dense_4096), nullptr) << "attention gate decode form";

    // --- the three compound-island forms (h1441): all tiny, all refused -------
    // hc_inject: lo_inject {260, 1} -> view_2d(4, 1, nb1 = 1040, offset 256 * 4)
    ggml_tensor * lo_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 260, 1);
    ggml_tensor * inject    = ggml_view_2d(ctx, lo_inject, 4, 1, lo_inject->nb[1], 256 * 4);
    ASSERT_EQ(lo_inject->nb[1], (size_t) 1040);
    ASSERT_EQ(inject->nb[2], (size_t) 1040);
    ggml_tensor * inject_sig = ggml_sigmoid(ctx, inject);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(inject_sig), "tiny form refused: hc_inject {4,1}")
        << "hc_inject is a tiny form";

    ggml_tensor * lo_inject8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 260, 2);
    ggml_tensor * inject8    = ggml_view_2d(ctx, lo_inject8, 4, 2, lo_inject8->nb[1], 256 * 4);
    // a two-token inject view is strided (nb1 = 1040 for 4 columns), so the
    // generic contiguity check refuses it first; a dense {4, 2} passes the
    // generic checks and gets the tiny refusal from the branch
    EXPECT_STREQ(sigmoid_exact_claim_refusal(ggml_sigmoid(ctx, inject8)), "source not contiguous")
        << "hc_inject prefill view";
    EXPECT_STREQ(sigmoid_exact_claim_refusal(ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2))),
                 "tiny form refused: hc_inject {4,1}") << "hc_inject prefill, dense";

    // shared-expert gate scalar and PLE gate: dense {1, 1}
    ggml_tensor * scalar_sig = ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1));
    EXPECT_STREQ(sigmoid_exact_claim_refusal(scalar_sig), "tiny form refused: scalar {1,1}")
        << "scalar gate is a tiny form";
    EXPECT_STREQ(sigmoid_exact_claim_refusal(ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2))),
                 "tiny form refused: scalar {1,1}") << "scalar gate prefill";

    // attention gate at prefill: {4096, 2}
    EXPECT_STREQ(sigmoid_exact_claim_refusal(ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 2))),
                 "token dimension > 1") << "attention gate prefill";

    ggml_tensor * dense_64 = ggml_sigmoid(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64));
    EXPECT_STREQ(sigmoid_exact_claim_refusal(dense_64), "not a decode model form");

    // --- non-contiguous source (same extents, wrong stride) -----------------
    ggml_tensor * base_big = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
    ggml_tensor * nc_beta  = ggml_view_4d(ctx, base_big, 1, 32, 1, 1, 8, 8 * 32, 8 * 32, 0);
    ggml_tensor * nc_sig   = ggml_sigmoid(ctx, nc_beta);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(nc_sig), "source not contiguous");

    // hc_gate extents with a non-dense word stride: contiguity ignores dim1/2
    // (ne == 1 there), so the exact-form check catches the stride.
    ggml_tensor * base_hc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16384);
    ggml_tensor * hc_bad  = ggml_view_4d(ctx, base_hc, 8192, 1, 1, 1, 32772, 32772, 32772, 0);
    ggml_tensor * hc_bad_sig = ggml_sigmoid(ctx, hc_bad);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(hc_bad_sig), "hc_gate stride mismatch");

    // --- non-f32, other unaries, non-unary ----------------------------------
    ggml_tensor * hc_f16     = ggml_sigmoid(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 8192));
    EXPECT_STREQ(sigmoid_exact_claim_refusal(hc_f16), "not F32");

    ggml_tensor * silu_8192 = ggml_silu(ctx, hc_src);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(silu_8192), "not SIGMOID")
        << "SILU stays unclaimed by this knob's gate";

    ggml_tensor * add_8192 = ggml_add(ctx, hc_src, hc_src);
    EXPECT_STREQ(sigmoid_exact_claim_refusal(add_8192), "not UNARY");
    EXPECT_STREQ(sigmoid_exact_claim_refusal(nullptr), "not UNARY");

    // --- pure form check: destination layout and shape -----------------------
    {
        const int64_t sne[4] = { 8192, 1, 1, 1 };
        const size_t  snb[4] = { 4, 32768, 32768, 32768 };
        int64_t       dne[4] = { 8192, 1, 1, 1 };
        size_t        dnb[4] = { 4, 32768, 32768, 32768 };
        EXPECT_EQ(sigmoid_exact_form_refusal(true, true, sne, snb, dne, dnb), nullptr);

        size_t bad_nb[4] = { 4, 32768, 65536, 32768 };
        EXPECT_STREQ(sigmoid_exact_form_refusal(true, true, sne, snb, dne, bad_nb), "dst not dense");

        int64_t bad_ne[4] = { 8192, 2, 1, 1 };
        EXPECT_STREQ(sigmoid_exact_form_refusal(true, true, sne, snb, bad_ne, dnb), "dst shape != src shape");

        int64_t zero_ne[4] = { 0, 1, 1, 1 };
        EXPECT_STREQ(sigmoid_exact_form_refusal(true, true, zero_ne, snb, zero_ne, dnb), "empty");

        size_t bad_snb0[4] = { 8, 32768, 32768, 32768 };
        EXPECT_STREQ(sigmoid_exact_form_refusal(true, true, sne, bad_snb0, dne, dnb), "source dim0 not dense");

        EXPECT_STREQ(sigmoid_exact_form_refusal(false, true, sne, snb, dne, dnb), "not F32");
        EXPECT_STREQ(sigmoid_exact_form_refusal(true, false, sne, snb, dne, dnb), "not F32");
    }

    ggml_free(ctx);
}


// h1443: GGML_GAUDI_CLAIM_SCALE_DECODE is default ON, `=0` off: ON for unset,
// empty and any value but exactly "0"; OFF for exactly "0".
TEST(knobs, h1443_claim_scale_decode_knob_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char * name = "GGML_GAUDI_CLAIM_SCALE_DECODE";
    const char * orig = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().claim_scale_decode()) << "unset";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().claim_scale_decode()) << "empty";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().claim_scale_decode()) << "\"0\"";
    for (const char * v : { "1", "on", "yes" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().claim_scale_decode()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().claim_scale_decode()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1443: the SCALE exact-claim shape gate (gaudi-scale-decode-gate.h).
// Admitted: the two decode model forms — the hyper-connection mix / head
// result_norm dense {2048,1} and the indexer pooled-key mean dense {128,1},
// both at scale 1/hc = 1/kpool = 0.25. Refused: prefill, biased scales,
// non-finite scales, the h1441 {4,1} x2.0 combine weight, other shapes,
// non-f32, non-contiguous layouts, and non-SCALE nodes.
TEST(knobs, h1443_scale_decode_form_predicates_model_shapes_and_refusals) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::scale_decode_claim_refusal;
    using ggml::gaudi::scale_decode_form_refusal;

    // --- the two admitted decode model forms --------------------------------
    ggml_tensor * mixed_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    ggml_tensor * mixed     = ggml_scale(ctx, mixed_src, 0.25f);
    ASSERT_EQ(mixed->ne[0], 2048);
    ASSERT_EQ(mixed->ne[1], 1);
    ASSERT_EQ(mixed_src->nb[1], (size_t) 8192);
    EXPECT_EQ(scale_decode_claim_refusal(mixed), nullptr) << "hc_mixed / result_norm decode form";

    ggml_tensor * pooled_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    ggml_tensor * pooled     = ggml_scale(ctx, pooled_src, 0.25f);
    ASSERT_EQ(pooled_src->nb[1], (size_t) 512);
    EXPECT_EQ(scale_decode_claim_refusal(pooled), nullptr) << "indexer pooled-key decode form";

    // --- prefill / multi-token: token axis (dim1) > 1 ------------------------
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 2), 0.25f)),
                 "token dimension > 1") << "mixed prefill";
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 2), 0.25f)),
                 "token dimension > 1") << "pooled prefill";

    // --- biased scale refused, any bias value --------------------------------
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale_bias(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1), 0.25f,
                                                             1.0f)),
                 "bias != 0");
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale_bias(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1), 0.25f,
                                                             -1e-30f)),
                 "bias != 0");

    // --- non-finite scale refused --------------------------------------------
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1),
                                                       std::numeric_limits<float>::infinity())),
                 "scale not finite");
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1),
                                                       std::numeric_limits<float>::quiet_NaN())),
                 "scale not finite");

    // --- the h1441 {4,1} x2.0 hyper-connection weight is NOT this form -------
    ggml_tensor * hc_w = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1), 2.0f);
    EXPECT_STREQ(scale_decode_claim_refusal(hc_w), "not a decode model form")
        << "the {4,1} x2.0 combine weight stays with its own claim";

    // --- other shapes / non-f32 / non-SCALE -----------------------------------
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64), 0.25f)),
                 "not a decode model form");
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1), 0.25f)),
                 "not a decode model form");
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2048, 1), 0.25f)),
                 "not F32");
    EXPECT_STREQ(scale_decode_claim_refusal(ggml_add(ctx, mixed_src, mixed_src)), "not SCALE");
    EXPECT_STREQ(scale_decode_claim_refusal(nullptr), "not SCALE");

    // --- pure form check: layout, shape, dims ---------------------------------
    {
        const int64_t sne[4] = { 2048, 1, 1, 1 };
        const size_t  snb[4] = { 4, 8192, 8192, 8192 };
        int64_t       dne[4] = { 2048, 1, 1, 1 };
        size_t        dnb[4] = { 4, 8192, 8192, 8192 };
        EXPECT_EQ(scale_decode_form_refusal(true, true, sne, snb, dne, dnb, 0.25f, 0.0f), nullptr);

        const int64_t p_ne[4] = { 128, 1, 1, 1 };
        const size_t  p_nb[4] = { 4, 512, 512, 512 };
        EXPECT_EQ(scale_decode_form_refusal(true, true, p_ne, p_nb, p_ne, p_nb, 0.25f, 0.0f), nullptr);

        size_t bad_snb0[4] = { 8, 8192, 8192, 8192 };
        EXPECT_STREQ(scale_decode_form_refusal(true, true, sne, bad_snb0, dne, dnb, 0.25f, 0.0f),
                     "source not contiguous");
        size_t bad_dnb0[4] = { 8, 8192, 8192, 8192 };
        EXPECT_STREQ(scale_decode_form_refusal(true, true, sne, snb, dne, bad_dnb0, 0.25f, 0.0f),
                     "destination not contiguous");

        int64_t bad_dne[4] = { 1024, 1, 1, 1 };
        EXPECT_STREQ(scale_decode_form_refusal(true, true, sne, snb, bad_dne, dnb, 0.25f, 0.0f),
                     "dst shape != src shape");

        int64_t zero_ne[4] = { 0, 1, 1, 1 };
        EXPECT_STREQ(scale_decode_form_refusal(true, true, zero_ne, snb, zero_ne, dnb, 0.25f, 0.0f), "empty");

        int64_t rank3_ne[4] = { 2048, 1, 2, 1 };
        EXPECT_STREQ(scale_decode_form_refusal(true, true, rank3_ne, snb, rank3_ne, dnb, 0.25f, 0.0f), "rank > 2");

        // a multi-token source with a non-packed dim1 stride is refused as
        // prefill first (dim1 is the token axis)
        const int64_t pre_ne[4] = { 2048, 2, 1, 1 };
        const size_t  pre_nb[4] = { 4, 16384, 16384, 16384 };
        EXPECT_STREQ(scale_decode_form_refusal(true, true, pre_ne, pre_nb, pre_ne, pre_nb, 0.25f, 0.0f),
                     "token dimension > 1");

        // finite-scale acceptance is generic (the body is any s); the model
        // happens to use 0.25, and 2.0 is only refused for the {4,1} shape
        EXPECT_EQ(scale_decode_form_refusal(true, true, sne, snb, dne, dnb, 2.0f, 0.0f), nullptr);
        EXPECT_STREQ(scale_decode_form_refusal(true, true, sne, snb, dne, dnb, 0.25f, 1.0f), "bias != 0");
        EXPECT_STREQ(scale_decode_form_refusal(true, true, sne, snb, dne, dnb,
                                               std::numeric_limits<float>::infinity(), 0.0f),
                     "scale not finite");
        EXPECT_STREQ(scale_decode_form_refusal(false, true, sne, snb, dne, dnb, 0.25f, 0.0f), "not F32");
        EXPECT_STREQ(scale_decode_form_refusal(true, false, sne, snb, dne, dnb, 0.25f, 0.0f), "not F32");
    }

    ggml_free(ctx);
}

// h1443: GGML_GAUDI_CLAIM_CONCAT_DECODE is the narrow, decode-only CONCAT
// claim (the 31 conv-state/PLE + 10 indexer packed-row islands). Default ON,
// `=0` off: ON for unset, empty and any value but exactly "0"; OFF for exactly
// "0". It is independent of the broad GGML_GAUDI_CONCAT_DECODE knob in both
// directions, so enabling it cannot turn on the SSM_CONV claim (which is what
// breaks a `-lm mmap` load).
TEST(knobs, h1443_claim_concat_decode_knob_default_on_and_independent) {
    using ggml::gaudi::backend_knobs;
    const char * name = "GGML_GAUDI_CLAIM_CONCAT_DECODE";
    const char * orig = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";
    const char * orig_broad = std::getenv("GGML_GAUDI_CONCAT_DECODE");
    const std::string saved_broad = orig_broad != nullptr ? orig_broad : "";

    env_writer::unsetenv("GGML_GAUDI_CLAIM_EXTRA");
    env_writer::unsetenv("GGML_GAUDI_CONCAT_DECODE");
    env_writer::unsetenv(name);

    EXPECT_TRUE(backend_knobs::instance().claim_concat_decode()) << "unset";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().claim_concat_decode()) << "empty";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().claim_concat_decode()) << "\"0\"";
    for (const char * v : { "1", "on", "yes", "00" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().claim_concat_decode()) << "\"" << v << "\"";
        // the narrow knob must not arm the broad CONCAT_DECODE gate or the
        // CLAIM_EXTRA family (the SSM_CONV branch reads only those two).
        EXPECT_FALSE(backend_knobs::instance().concat_decode()) << "narrow must not set the broad knob";
        EXPECT_FALSE(backend_knobs::instance().claim_extra()) << "narrow must not set CLAIM_EXTRA";
    }

    // the broad knob does not arm the narrow claim either
    env_writer::setenv(name, "0", 1);
    env_writer::setenv("GGML_GAUDI_CONCAT_DECODE", "1", 1);
    EXPECT_TRUE(backend_knobs::instance().concat_decode());
    EXPECT_FALSE(backend_knobs::instance().claim_concat_decode());
    env_writer::unsetenv("GGML_GAUDI_CONCAT_DECODE");

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().claim_concat_decode()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
    if (orig_broad != nullptr) {
        env_writer::setenv("GGML_GAUDI_CONCAT_DECODE", saved_broad.c_str(), 1);
    }
}

// h1443: the narrow CONCAT form predicate (gaudi-h1443-claims.h) against the
// Qwen4 decode graph forms and their refusals. Admitted: the 10 indexer packed
// rows ({128,1} | {128,1} -> {256,1}). Refused: the 31 conv-state / PLE
// prepends (the device copy is exact; the h1448 gate measured -2.16 % tg128
// for claiming them) with one stable refusal, and everything else stays on
// the CPU.
TEST(knobs, h1443_concat_decode_form_predicates_model_shapes_and_refusals) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::concat_decode_claim_refusal;
    const char * conv_refused = "conv-state form: transposed source not walkable on the device";

    // --- (A) the conv-state / PLE forms are REFUSED outright -----------------
    // The device copy is exact: the 2026-12-23 card run's tail mismatch was
    // the test's own check, and the h1448 gate measured -2.16 % tg128 for
    // claiming these forms, so they stay on the CPU. Every conv-state shape
    // gets the one stable refusal, before any other form check.

    // --- (A) the delta conv-state form: build_conv_state_at:1729 ------------
    // state = conv_state_at {3, 8192, 1} dense; x = linear_attn_qkv_mixed
    // {8192, 1, 1} view of the packed qkvz row (12288 f32 = 8192 + 4096 z);
    // b = transpose(x) {1, 8192, 1}, nb0 = 12288*4 (the packed row stride),
    // nb1 = 4; dst = {4, 8192, 1}.
    ggml_tensor * state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 8192, 1);
    ggml_tensor * qkvz  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12288, 1);
    ggml_tensor * qmix  = ggml_view_3d(ctx, qkvz, 8192, 1, 1, qkvz->nb[1], qkvz->nb[1], 0);
    ggml_tensor * bdelta = ggml_transpose(ctx, qmix);
    ASSERT_EQ(bdelta->ne[0], 1);
    ASSERT_EQ(bdelta->ne[1], 8192);
    ASSERT_EQ(bdelta->nb[0], (size_t) 12288 * 4);
    ASSERT_EQ(bdelta->nb[1], (size_t) 4);
    ggml_tensor * conv = ggml_concat(ctx, state, bdelta, 0);
    ASSERT_EQ(conv->ne[0], 4);
    ASSERT_EQ(conv->ne[1], 8192);
    EXPECT_STREQ(concat_decode_claim_refusal(conv), conv_refused)
        << "delta conv-state form (packed qkv row) is refused";

    // dense {8192, 1, 1} x (no packed row): the same transpose layout, nb0 = 8192*4
    ggml_tensor * x_dense = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8192, 1, 1);
    ggml_tensor * bdense  = ggml_transpose(ctx, x_dense);
    ggml_tensor * conv_d  = ggml_concat(ctx, state, bdense, 0);
    EXPECT_STREQ(concat_decode_claim_refusal(conv_d), conv_refused)
        << "delta conv-state form (dense x) is refused";

    // --- (A) the PLE form: qwen4exp.cpp:1812 (hist = 9, hc_dim = 8192) -------
    ggml_tensor * ple_state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 9, 8192, 1);
    ggml_tensor * ple_x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8192, 1, 1);
    ggml_tensor * ple_b     = ggml_transpose(ctx, ple_x);
    ggml_tensor * ple       = ggml_concat(ctx, ple_state, ple_b, 0);
    ASSERT_EQ(ple->ne[0], 10);
    EXPECT_STREQ(concat_decode_claim_refusal(ple), conv_refused) << "PLE conv-state form is refused";

    // --- (B) the indexer packed row: build_qsa_sel:1025 ---------------------
    ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    ggml_tensor * pzero = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    ggml_tensor * packed = ggml_concat(ctx, k_raw, pzero, 0);
    ASSERT_EQ(packed->ne[0], 256);
    ASSERT_EQ(packed->ne[1], 1);
    EXPECT_EQ(concat_decode_claim_refusal(packed), nullptr) << "indexer packed-row decode concat";

    // --- prefill: token axis > 1 is refused ---------------------------------
    ggml_tensor * x2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8192, 2, 1);
    ggml_tensor * b2 = ggml_transpose(ctx, x2);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, state, b2, 0)), conv_refused)
        << "delta conv prefill is refused by the conv-state branch";
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, ple_state, b2, 0)), conv_refused)
        << "PLE conv prefill is refused by the conv-state branch";
    ggml_tensor * k_raw2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 2);
    ggml_tensor * pzero2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 2);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, k_raw2, pzero2, 0)), "token dimension > 1")
        << "indexer prefill";

    // --- the I32 sel_idx concat (build_qsa_mask:1166) stays on the CPU ------
    ggml_tensor * sel_i32  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 256, 1);
    ggml_tensor * tail_i32 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 1);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, sel_i32, tail_i32, 0)), "not F32");

    // --- the F32 `live` concat (build_qsa_mask:1198) with the run's 259-wide
    //     row (live_pool {256,1} + live_tail {3,1}) is NOT the packed row -----
    ggml_tensor * live_pool = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    ggml_tensor * live_tail = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 1);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, live_pool, live_tail, 0)),
                 "not a decode model concat form");

    // --- dim != 0 is refused ------------------------------------------------
    ggml_tensor * k_col = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, k_col, k_col, 1)), "not dim0 concat");

    // --- wrong conv-state width (d_conv != 4) -------------------------------
    ggml_tensor * st5 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8192, 1);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, st5, bdense, 0)), conv_refused)
        << "wrong conv-state width still hits the conv-state refusal";

    // --- wrong channel count is not the model form --------------------------
    ggml_tensor * st4k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 4096, 1);
    ggml_tensor * x4k  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4096, 1, 1);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, st4k, ggml_transpose(ctx, x4k), 0)),
                 "not a decode model concat form");

    // --- indexer width other than 128 is not the model form -----------------
    ggml_tensor * k64 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);
    ggml_tensor * p64 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, k64, p64, 0)), "not a decode model concat form");

    // --- n_seqs > 1 is refused (sequence dimension) -------------------------
    ggml_tensor * st3s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 8192, 2);
    ggml_tensor * x2s  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8192, 1, 2);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, st3s, ggml_transpose(ctx, x2s), 0)), conv_refused)
        << "n_seqs > 1 still hits the conv-state refusal";

    // --- the transposed operand must have channel stride nb[1] == 4 ----------
    ggml_tensor * big = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8192 * 8);
    ggml_tensor * b_bad_nb1 = ggml_view_4d(ctx, big, 1, 8192, 1, 1, 8, 8192 * 8, 8192 * 8, 0);
    ASSERT_EQ(b_bad_nb1->nb[1], (size_t) 8);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, state, b_bad_nb1, 0)), conv_refused)
        << "bad transposed layout still hits the conv-state refusal";

    // --- the state must be the dense reshape of the history row -------------
    ggml_tensor * a_bad = ggml_view_4d(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * 8192 * 5), 3, 8192, 1, 1,
                                       16, 16 * 8192, 16 * 8192, 0);
    ASSERT_EQ(a_bad->nb[1], (size_t) 16);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, a_bad, bdense, 0)), conv_refused)
        << "non-dense state still hits the conv-state refusal";

    // --- F16 is refused -----------------------------------------------------
    ggml_tensor * h_state = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3, 8192, 1);
    ggml_tensor * h_x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 8192, 1, 1);
    EXPECT_STREQ(concat_decode_claim_refusal(ggml_concat(ctx, h_state, ggml_transpose(ctx, h_x), 0)), "not F32");

    // --- not CONCAT ---------------------------------------------------------
    EXPECT_STREQ(concat_decode_claim_refusal(nullptr), "not CONCAT");
    ggml_tensor * mul = ggml_mul(ctx, k_col, k_col);
    EXPECT_STREQ(concat_decode_claim_refusal(mul), "not CONCAT");

    // --- destination / indexer-source layout guards (synthetic layouts the
    //     ggml view builders cannot make for a width-1 tensor) --------------
    {
        ggml_tensor * iop = ggml_concat(ctx, k_raw, pzero, 0);

        ggml_tensor bad_dst = *iop;
        bad_dst.nb[0]       = 8;  // dst dim0 no longer element-dense
        EXPECT_STREQ(concat_decode_claim_refusal(&bad_dst), "dst not contiguous");

        ggml_tensor bad_a = *k_raw;
        bad_a.nb[0]       = 8;  // dim0 not element-dense
        ggml_tensor bad_b = *pzero;
        bad_b.nb[0]       = 8;
        ggml_tensor op_a  = *iop;
        op_a.src[0]       = &bad_a;
        EXPECT_STREQ(concat_decode_claim_refusal(&op_a), "indexer src not contiguous");
        ggml_tensor op_b = *iop;
        op_b.src[1]      = &bad_b;
        EXPECT_STREQ(concat_decode_claim_refusal(&op_b), "indexer src not contiguous");
    }

    ggml_free(ctx);
}

// h1443: host check that the narrow claim reuses the SHIPPED CONCAT dispatch
// (gaudi-ops.cpp `case GGML_OP_CONCAT`), whose body is the pure copy
// kernels/concat_f32_gaudi2.c, and that the SSM_CONV branch is untouched (the
// narrow knob never reaches it). The body's ideal bitwise copy at the decode
// shapes is checked by the host twin in tests/test-gaudi-concat-twin.cpp; the
// device does NOT walk the conv-state form (A)'s non-unit dim0 stride (card
// run 2026-12-23; the predicate refuses it), so only the indexer form is
// claimed.
TEST(knobs, h1443_concat_dispatch_is_the_copy_body_and_ssm_conv_untouched) {
    const std::string ops = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp");
    ASSERT_FALSE(ops.empty());

    const size_t cat0 = ops.find("case GGML_OP_CONCAT:");
    ASSERT_NE(cat0, std::string::npos);
    const size_t cat1 = ops.find("case GGML_OP_FILL:", cat0);
    ASSERT_NE(cat1, std::string::npos);
    const std::string cat_block = ops.substr(cat0, cat1 - cat0);
    EXPECT_NE(cat_block.find("d.kernel_name                    = \"ggml_concat_f32\";"), std::string::npos)
        << "the CONCAT dispatch must launch the shipped copy body ggml_concat_f32";
    EXPECT_NE(cat_block.find("const uint32_t es = 4;"), std::string::npos);
    EXPECT_NE(cat_block.find("gaudi_tensor_view_strided(a, fd, es)"), std::string::npos);
    EXPECT_NE(cat_block.find("gaudi_tensor_view_strided(b, fd, es)"), std::string::npos);
    EXPECT_NE(cat_block.find("gaudi_tensor_view(dst, fd)"), std::string::npos);
    EXPECT_EQ(cat_block.find("ssm_conv"), std::string::npos) << "CONCAT dispatch is not the SSM_CONV body";

    const size_t ssm0 = ops.find("case GGML_OP_SSM_CONV:");
    ASSERT_NE(ssm0, std::string::npos);
    ASSERT_LT(ssm0, cat0);
    const std::string ssm_block = ops.substr(ssm0, cat1 - ssm0);
    EXPECT_EQ(ssm_block.find("claim_concat_decode"), std::string::npos)
        << "the SSM_CONV dispatch must not read the narrow CONCAT knob";

    const std::string dev = read_file(std::string(GAUDI_SOURCE_DIR) + "/ggml-gaudi.cpp");
    ASSERT_FALSE(dev.empty());

    const size_t cat_dev0 = dev.find("if (op->op == GGML_OP_CONCAT) {");
    ASSERT_NE(cat_dev0, std::string::npos);
    const size_t cat_dev1 = dev.find("if (op->op == GGML_OP_SSM_CONV) {", cat_dev0);
    ASSERT_NE(cat_dev1, std::string::npos);
    const std::string cat_dev = dev.substr(cat_dev0, cat_dev1 - cat_dev0);
    EXPECT_NE(cat_dev.find("claim_concat_decode()"), std::string::npos);
    EXPECT_NE(cat_dev.find("concat_decode_claim_refusal(op)"), std::string::npos)
        << "the narrow CONCAT claim must go through the form predicate";

    const size_t ssm_dev0 = dev.find("if (op->op == GGML_OP_SSM_CONV) {");
    ASSERT_NE(ssm_dev0, std::string::npos);
    const size_t ssm_dev1 = dev.find("if (op->op == GGML_OP_FILL)", ssm_dev0);
    ASSERT_NE(ssm_dev1, std::string::npos);
    const std::string ssm_dev = dev.substr(ssm_dev0, ssm_dev1 - ssm_dev0);
    EXPECT_EQ(ssm_dev.find("claim_concat_decode"), std::string::npos)
        << "the narrow CONCAT knob must not enable the SSM_CONV claim";

    const std::string kern = read_file(std::string(GAUDI_SOURCE_DIR) + "/kernels/concat_f32_gaudi2.c");
    ASSERT_FALSE(kern.empty());
    EXPECT_NE(kern.find("v_f32_ld_tnsr_b(c, a)"), std::string::npos);
    EXPECT_NE(kern.find("v_f32_ld_tnsr_b(sc, b)"), std::string::npos);
    EXPECT_NE(kern.find("v_f32_st_tnsr(c, out, v)"), std::string::npos);
    EXPECT_NE(kern.find("v_f32_st_tnsr_partial(c, out, v, left - 1, 0)"), std::string::npos);
    EXPECT_EQ(kern.find("v_f32_mul_b"), std::string::npos) << "the concat body must be a pure copy";
    EXPECT_EQ(kern.find("v_f32_add_b"), std::string::npos) << "the concat body must be a pure copy";
}

// h1443 (port of the h1431 candidate): the CONT claim knob. Default ON, `=0`
// off: ON for unset, empty and any value but exactly "0"; OFF for exactly "0".
TEST(knobs, h1443_claim_cont_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char * name = "GGML_GAUDI_CLAIM_CONT";
    const char * orig = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().claim_cont()) << "unset";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().claim_cont()) << "empty";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().claim_cont()) << "\"0\"";
    for (const char * v : { "1", "on", "yes", "00" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().claim_cont()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().claim_cont()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1443 (h1431 port): the stream-mean CONT form predicate
// (gaudi-cont-claim.h). Admitted: the Qwen4 hyper-connection stream-mean
// densify, a decode-time 2-D f32 view of a wider-row 3-D {2048, hc, 1}
// tensor copied to a contiguous {2048, 1} f32 tensor. Refused: prefill, the
// attention gate's 3-D -> 2-D CONT, the QSA indexer's pooled-key slice (the
// h1431 predicate admitted it by form; the width gate refuses it), the PLE
// conv's permuted CONT, non-f32, non-dense dim0, overlapping / non-strided
// strides, and views that are not the stream-0 slice of a dense wider base.
TEST(knobs, h1443_cont_form_predicate_model_shape_and_refusals) {
    using ggml::gaudi::cont_claim_refusal;

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 160 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    // The model's graph (src/models/qwen4exp.cpp build_hc_mix): the MUL is
    // {hc_dim = n_embd*hc = 8192, nt}; ggml_reshape_3d views it as
    // {2048, hc=4, nt}; mixed is its stream-0 2-D view with row stride
    // row_size(F32, 2048) * 4 = 32768 B; ggml_cont densifies it. ggml's view
    // chain resolves the source base to the 2-D {8192, 1} MUL tensor.
    auto model_stream_cont = [&](int64_t nt, int64_t hc) {
        ggml_tensor * flat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048 * hc, nt);
        ggml_tensor * gated = ggml_reshape_3d(ctx, flat, 2048, hc, nt);
        ggml_tensor * mixed = ggml_view_2d(ctx, gated, 2048, nt, ggml_row_size(flat->type, 2048) * hc, 0);
        return ggml_cont(ctx, mixed);
    };
    {
        ggml_tensor * cont = model_stream_cont(1, 4);
        ASSERT_EQ(cont->op, GGML_OP_CONT);
        ASSERT_EQ(cont->src[0]->nb[1], (size_t) 2048 * 4 * 4);
        ASSERT_EQ(cont->src[0]->view_src->ne[0], (int64_t) 8192);
        ASSERT_EQ(cont->src[0]->view_src->ne[1], (int64_t) 1);
        EXPECT_EQ(cont_claim_refusal(cont), nullptr) << "model decode stream-mean shape";
    }

    // decode only: at n_tok > 1 the ADD chain's stream views are non-contiguous
    // and stay CPU, so CONT stays CPU with them.
    {
        ggml_tensor * cont = model_stream_cont(8, 4);
        EXPECT_STREQ(cont_claim_refusal(cont), "not decode (ne1 != 1)");
    }

    // the attention gate (build_layer_attn): ggml_cont_2d of a packed 3-D
    // Q+gate view — shape mismatch and handled by h1441's own predicate.
    {
        ggml_tensor * qcur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 16, 1);
        ggml_tensor * gate = ggml_view_3d(ctx, qcur, 256, 16, 1, ggml_element_size(qcur) * 256 * 2,
                                          ggml_element_size(qcur) * 256 * 2 * 16, ggml_element_size(qcur) * 256);
        ggml_tensor * cont = ggml_cont_2d(ctx, gate, 256 * 16, 1);
        EXPECT_STREQ(cont_claim_refusal(cont), "shape mismatch");
    }

    // the QSA indexer's pooled-key slice (qwen4exp.cpp:1038-1039): the same
    // 2-D view-of-wider-row form at decode, width 128. The h1431 predicate
    // admitted this (91 islands); the width gate refuses it (81).
    {
        ggml_tensor * flat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4);
        ggml_tensor * rows  = ggml_reshape_3d(ctx, flat, 128, 4, 1);
        ggml_tensor * slice = ggml_view_2d(ctx, rows, 128, 1, rows->nb[2], 0);
        ggml_tensor * cont  = ggml_cont(ctx, slice);
        ASSERT_EQ(cont->ne[0], 128);
        ASSERT_EQ(cont->src[0]->nb[1], (size_t) 4 * 128 * 4);
        EXPECT_STREQ(cont_claim_refusal(cont), "not the stream-mean width (n_embd != 2048)");
    }

    // the PLE conv's permuted CONT (32K, {8192, 1}, dim1 stride size-1).
    {
        ggml_tensor * y4 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 8192, 1);
        ggml_tensor * pv = ggml_permute(ctx, y4, 2, 1, 0, 3);
        ggml_tensor * c  = ggml_cont(ctx, pv);
        ASSERT_EQ(c->ne[0], 8192);
        ASSERT_EQ(c->ne[1], 1);
        EXPECT_STREQ(cont_claim_refusal(c), "not the stream-mean width (n_embd != 2048)");
    }

    // a 4-D PLE permute-then-cont shape stays on the CPU.
    {
        ggml_tensor * y4 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 1, 2048, 2);
        ggml_tensor * p  = ggml_permute(ctx, y4, 2, 1, 0, 3);
        ggml_tensor * c  = ggml_cont(ctx, p);
        EXPECT_STREQ(cont_claim_refusal(c), "not 2-D");
    }

    // a transposed source can have a non-dense dim0.
    {
        ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32768);
        ggml_tensor * v    = ggml_view_2d(ctx, base, 1, 2048, 64, 0);
        ggml_tensor * cont = ggml_cont(ctx, ggml_transpose(ctx, v));
        ASSERT_EQ(cont->ne[0], 2048);
        ASSERT_EQ(cont->ne[1], 1);
        ASSERT_NE(cont->src[0]->nb[0], (size_t) 4);
        EXPECT_STREQ(cont_claim_refusal(cont), "src dim0 not dense");
    }

    // non-f32 stays on the CPU (the copy body is f32-only).
    {
        ggml_tensor * flat = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8192, 1);
        ggml_tensor * m    = ggml_view_2d(ctx, flat, 2048, 1, ggml_row_size(flat->type, 2048) * 4, 0);
        ggml_tensor * cont = ggml_cont(ctx, m);
        EXPECT_STREQ(cont_claim_refusal(cont), "not F32");
    }

    // overlapping / non-strided / misaligned row strides.
    {
        ggml_tensor * flat = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 1);
        ggml_tensor * ov   = ggml_cont(ctx, ggml_view_2d(ctx, flat, 2048, 1, 4096, 0));
        EXPECT_STREQ(cont_claim_refusal(ov), "src rows overlap");

        ggml_tensor * ns = ggml_cont(ctx, ggml_view_2d(ctx, flat, 2048, 1, 8192, 0));
        EXPECT_STREQ(cont_claim_refusal(ns), "src not strided");

        ggml_tensor * al = ggml_cont(ctx, ggml_view_2d(ctx, flat, 2048, 1, 32770, 0));
        EXPECT_STREQ(cont_claim_refusal(al), "src row stride not f32-aligned");
    }

    // the view must be the stream-0 slice of a dense wider base at offset 0
    // (this also disjoints it from h1441's packed Q+gate form).
    {
        ggml_tensor * base_narrow = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 2);
        ggml_tensor * vn = ggml_cont(ctx, ggml_view_2d(ctx, base_narrow, 2048, 1, 16384, 0));
        EXPECT_STREQ(cont_claim_refusal(vn), "view base not a wider stream tensor");

        ggml_tensor * flat = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 1);
        ggml_tensor * off  = ggml_cont(ctx, ggml_view_2d(ctx, flat, 2048, 1, 32768, 8192));
        EXPECT_STREQ(cont_claim_refusal(off), "view offset != 0");

        ggml_tensor * ws = ggml_cont(ctx, ggml_view_2d(ctx, flat, 2048, 1, 16384, 0));
        EXPECT_STREQ(cont_claim_refusal(ws), "view stride != base row stride");
    }

    ggml_free(ctx);
}

// h1450 route C: GGML_GAUDI_MOE_SLOT_TPC is the seven claims' not_zero form,
// default ON: unset, empty and any value but exactly "0" are ON; exactly "0"
// is OFF. Read once in backend_knobs.
TEST(knobs, h1450_moe_slot_tpc_knob_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char *      name  = "GGML_GAUDI_MOE_SLOT_TPC";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_tpc()) << "unset";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_tpc()) << "empty";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().moe_slot_tpc()) << "\"0\"";
    for (const char * v : { "1", "on", "yes", "00" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().moe_slot_tpc()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_tpc()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1450 route C: the dispatch and the pass-cache fold call the SAME predicate
// (moe_slot_tpc_node in gaudi-moe-slot-gate.h), the knob is read once in
// backend_knobs with the not_zero form and no pass-path source reads it
// from the environment, and the slot dispatch does no host ids handling.
TEST(knobs, h1450_moe_slot_tpc_predicate_shared_and_no_host_ids) {
    const std::string gate = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-moe-slot-gate.h");
    ASSERT_FALSE(gate.empty());
    EXPECT_NE(gate.find("inline bool moe_slot_tpc_node(const ggml_tensor * node)"), std::string::npos);
    EXPECT_NE(gate.find("backend_knobs::instance().moe_slot_tpc()"), std::string::npos);

    const std::string fold = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-pass-fold.h");
    ASSERT_FALSE(fold.empty());
    const size_t f0 = fold.find("inline bool gaudi_pass_node_content_dependent(");
    ASSERT_NE(f0, std::string::npos);
    const size_t      f1        = fold.find("gaudi_pass_graph_content_dependent", f0);
    ASSERT_NE(f1, std::string::npos);
    const std::string fold_body = fold.substr(f0, f1 - f0);
    EXPECT_NE(fold_body.find("moe_slot_tpc_node(node)"), std::string::npos)
        << "the fold must call the shared slot predicate";

    const std::string ops = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp");
    ASSERT_FALSE(ops.empty());
    const size_t d0 = ops.find("static int moe_slot_tpc_dispatch(");
    ASSERT_NE(d0, std::string::npos);
    const size_t      d1            = ops.find("static bool gaudi_compute_mul_mat_id(", d0);
    ASSERT_NE(d1, std::string::npos);
    const std::string slot_dispatch = strip_cc_comments(ops.substr(d0, d1 - d0));
    EXPECT_NE(slot_dispatch.find("moe_slot_tpc_node(dst)"), std::string::npos)
        << "the dispatch must call the shared slot predicate";
    for (const char * forbidden :
         { "group_rows", "ids->data", "moe_read_bytes", "memcpy", "gaudi_session_copy_h2d", "set_rows_f32",
           "synchronize()" }) {
        EXPECT_EQ(slot_dispatch.find(forbidden), std::string::npos)
            << "the slot dispatch must not use " << forbidden;
    }
    // the launch list: amax, quant, K-contiguous fused GEMV (the shared pair at
    // b_rows == 1, the per-column pair at b_rows > 1), one fixed fused launch
    // reading the existing MME plane; the N-fastest body is not dispatched.
    EXPECT_NE(slot_dispatch.find("\"ggml_moe_f8_slot_gemv_kc\""), std::string::npos);
    EXPECT_EQ(slot_dispatch.find("\"ggml_moe_f8_slot_gemv\""), std::string::npos)
        << "the slot dispatch must use the K-contiguous body, not the N-fastest one";
    EXPECT_NE(slot_dispatch.find("fp8_tensor_view(pv.plane_va, k_u, n_u, 1)"), std::string::npos)
        << "w_q must be addressed at the MME expert plane";
    EXPECT_NE(slot_dispatch.find("d.index_space[0]    = n_used_u * n_u;"), std::string::npos);
    EXPECT_EQ(slot_dispatch.find("tpc_plane_va"), std::string::npos)
        << "the slot dispatch must not ask for the TPC plane";
    EXPECT_NE(slot_dispatch.find("\"ggml_fp8_amax_f32\""), std::string::npos);
    EXPECT_NE(slot_dispatch.find("\"ggml_fp8_amax_cols_f32\""), std::string::npos);
    EXPECT_NE(slot_dispatch.find("\"ggml_fp8_quant_dyn_f32\""), std::string::npos);
    EXPECT_NE(slot_dispatch.find("\"ggml_fp8_quant_dyn_cols_f32\""), std::string::npos);
    EXPECT_NE(slot_dispatch.find("d.items_are_streams = true;"), std::string::npos);
    EXPECT_NE(slot_dispatch.find("d.parts_hint        = 24u;"), std::string::npos);

    // set_tensor builds no TPC plane for the slot knob: the only plane
    // switch there is GGML_GAUDI_FP8_TPC_PLANE, and the slot predicate's
    // weight form is never consulted.
    const std::string gguf = read_file(std::string(GAUDI_SOURCE_DIR) + "/ggml-gaudi.cpp");
    ASSERT_FALSE(gguf.empty());
    const std::string gguf_code = strip_cc_comments(gguf);
    EXPECT_EQ(gguf_code.find("moe_slot_tpc"), std::string::npos)
        << "ggml-gaudi.cpp must not build a plane for the slot knob";
    EXPECT_EQ(gguf_code.find("moe_slot_tpc_weight_form"), std::string::npos)
        << "set_tensor must not branch on the slot weight form";

    // the dispatch reaches the slot path before the entry synchronize / ids read
    const size_t call = ops.find("const int slot_rc = moe_slot_tpc_dispatch(l, dst);");
    ASSERT_NE(call, std::string::npos);
    const size_t sync = ops.find("entry synchronize", call);
    ASSERT_NE(sync, std::string::npos);
    EXPECT_LT(call, sync);

    // the knob is never read from the environment on the dispatch/fold/plane
    // path: in the production sources (comments stripped) the knob literal
    // appears only as backend_knobs' not_zero read, and no env-read call
    // names it anywhere else.
    for (const char * file :
         { "gaudi-ops.cpp", "ggml-gaudi.cpp", "gaudi-pass-fold.h", "gaudi-moe-slot-gate.h" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("GGML_GAUDI_MOE_SLOT_TPC"), std::string::npos)
            << file << " must not name the knob (backend_knobs owns the one read)";
    }
    const std::string bknobs = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-backend-knobs.h");
    ASSERT_FALSE(bknobs.empty());
    const std::string bknobs_code = strip_cc_comments(bknobs);
    EXPECT_NE(bknobs_code.find("not_zero(\"GGML_GAUDI_MOE_SLOT_TPC\")"), std::string::npos)
        << "the knob is read once in backend_knobs with the not_zero form";
    EXPECT_EQ(bknobs_code.find("knob_getenv(\"GGML_GAUDI_MOE_SLOT_TPC\")"), std::string::npos)
        << "backend_knobs reads its knobs through its own parse helpers";
}

// h1451 Stage A: GGML_GAUDI_ROUTER_NORM_EXACT is default ON (the not_zero
// form): unset, empty and any value but exactly "0" are ON; exactly "0" is the
// same-binary OFF arm. Read once in backend_knobs.
TEST(knobs, h1451_router_norm_exact_knob_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char *      name  = "GGML_GAUDI_ROUTER_NORM_EXACT";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().router_norm_exact()) << "unset defaults ON";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().router_norm_exact()) << "empty is ON";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().router_norm_exact()) << "exactly \"0\" is OFF";
    for (const char * v : { "1", "on", "yes" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().router_norm_exact()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().router_norm_exact()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1452: GGML_GAUDI_MOE_SLOT_MERGE is default ON (the not_zero form): unset,
// empty and any value but exactly "0" are ON; exactly "0" is the same-binary
// OFF arm. Read once in backend_knobs.
TEST(knobs, h1452_moe_slot_merge_knob_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char *      name  = "GGML_GAUDI_MOE_SLOT_MERGE";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_merge()) << "unset defaults ON";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_merge()) << "empty is ON";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().moe_slot_merge()) << "exactly \"0\" is OFF";
    for (const char * v : { "1", "on", "yes" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().moe_slot_merge()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_merge()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1451 Stage B: GGML_GAUDI_ROUTER_NORM_FUSED is default ON (the not_zero
// form) with the same parse as GGML_GAUDI_ROUTER_NORM_EXACT;
// router_norm_fused_armed() honours it ONLY when
// GGML_GAUDI_ROUTER_NORM_EXACT is also on.
TEST(knobs, h1451_router_norm_fused_knob_default_on_not_zero_and_requires_exact) {
    using ggml::gaudi::backend_knobs;
    using ggml::gaudi::router_norm_fused_armed;
    const char *      fname = "GGML_GAUDI_ROUTER_NORM_FUSED";
    const char *      ename = "GGML_GAUDI_ROUTER_NORM_EXACT";
    const char *      of    = std::getenv(fname);
    const char *      oe    = std::getenv(ename);
    const std::string sf    = of != nullptr ? of : "";
    const std::string se    = oe != nullptr ? oe : "";

    // both unset: both default ON and the fused chain is armed
    env_writer::unsetenv(ename);
    env_writer::unsetenv(fname);
    EXPECT_TRUE(backend_knobs::instance().router_norm_exact()) << "exact unset defaults ON";
    EXPECT_TRUE(backend_knobs::instance().router_norm_fused()) << "fused unset defaults ON";
    EXPECT_TRUE(router_norm_fused_armed()) << "both unset arms the fused chain";

    // the fused parse: unset/empty/any but "0" are ON, exactly "0" is OFF
    env_writer::setenv(fname, "", 1);
    EXPECT_TRUE(backend_knobs::instance().router_norm_fused()) << "empty is ON";
    env_writer::setenv(fname, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().router_norm_fused()) << "exactly \"0\" is OFF";
    EXPECT_FALSE(router_norm_fused_armed()) << "fused \"0\" must not arm";
    for (const char * v : { "1", "on", "yes" }) {
        env_writer::setenv(fname, v, 1);
        EXPECT_TRUE(backend_knobs::instance().router_norm_fused()) << "\"" << v << "\"";
        EXPECT_TRUE(router_norm_fused_armed()) << "exact unset (ON) + fused \"" << v << "\" arms";
    }
    // exact "0" disarms the chain even with the fused knob on
    env_writer::setenv(ename, "0", 1);
    env_writer::setenv(fname, "1", 1);
    EXPECT_TRUE(backend_knobs::instance().router_norm_fused());
    EXPECT_FALSE(backend_knobs::instance().router_norm_exact());
    EXPECT_FALSE(router_norm_fused_armed());
    // fused restored unset (default ON), exact still "0": still not armed
    env_writer::unsetenv(fname);
    EXPECT_TRUE(backend_knobs::instance().router_norm_fused()) << "fused restored unset";
    EXPECT_FALSE(router_norm_fused_armed()) << "exact \"0\" still disarms";
    // both restored unset: default ON and armed again
    env_writer::unsetenv(ename);
    EXPECT_TRUE(backend_knobs::instance().router_norm_exact()) << "exact restored unset";
    EXPECT_TRUE(router_norm_fused_armed()) << "both restored unset arms again";

    if (of != nullptr) {
        env_writer::setenv(fname, sf.c_str(), 1);
    }
    if (oe != nullptr) {
        env_writer::setenv(ename, se.c_str(), 1);
    }
    backend_knobs::instance().reset();
}

// h1451 Stage A: the shared router form predicates (gaudi-router-claim.h).
// Positives at the Qwen4 decode shapes: the C72 chain
//   weights {8,1} reshape -> SUM_ROWS {1,1} -> CLAMP [2^-14, +inf] -> DIV [8,1]/[1,1]
// plus the Stage B/C plain SOFT_MAX {256,1} (no mask/sinks, scale 1, max_bias 0)
// and DESC ARGSORT {256,1}.  Negatives: prefill (token axis > 1), other shapes,
// clamp bounds other than 2^-14/+inf, non-f32, mask/scale/max_bias/sinks on
// SOFT_MAX, ASC/other ARGSORT, wrong op and null.
TEST(knobs, h1451_router_claim_form_predicates_model_shapes_and_refusals) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 256 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::router_argsort_refusal;
    using ggml::gaudi::router_clamp_refusal;
    using ggml::gaudi::router_div_refusal;
    using ggml::gaudi::router_norm_claim_refusal;
    using ggml::gaudi::router_soft_max_refusal;
    using ggml::gaudi::router_sum_rows_refusal;

    const float kMin = 6.103515625e-5f;  // 2^-14
    const float kInf = std::numeric_limits<float>::infinity();

    // --- the model's C72 decode chain ---------------------------------------
    ggml_tensor * raw_weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, 1);
    ggml_tensor * weights     = ggml_reshape_2d(ctx, raw_weights, 8, 1);
    ggml_tensor * sum         = ggml_sum_rows(ctx, weights);
    ggml_tensor * clamped     = ggml_clamp(ctx, sum, kMin, kInf);
    ggml_tensor * norm        = ggml_div(ctx, weights, clamped);
    ASSERT_EQ(weights->ne[0], 8);
    ASSERT_EQ(weights->ne[1], 1);
    ASSERT_EQ(sum->ne[0], 1);
    ASSERT_EQ(sum->ne[1], 1);
    ASSERT_EQ(clamped->ne[0], 1);
    ASSERT_EQ(norm->ne[0], 8);
    ASSERT_EQ(norm->ne[1], 1);
    EXPECT_EQ(router_sum_rows_refusal(sum), nullptr) << "SUM_ROWS [8,1] -> [1,1]";
    EXPECT_EQ(router_clamp_refusal(clamped), nullptr) << "CLAMP [1,1] min 2^-14 max +inf";
    EXPECT_EQ(router_div_refusal(norm), nullptr) << "DIV [8,1] / [1,1]";
    EXPECT_EQ(router_norm_claim_refusal(sum), nullptr);
    EXPECT_EQ(router_norm_claim_refusal(clamped), nullptr);
    EXPECT_EQ(router_norm_claim_refusal(norm), nullptr);

    // --- prefill (token axis > 1) stays on the CPU ---------------------------
    ggml_tensor * weights_pre = ggml_reshape_2d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, 2), 8, 2);
    ggml_tensor * sum_pre     = ggml_sum_rows(ctx, weights_pre);
    ggml_tensor * clamp_pre   = ggml_clamp(ctx, sum_pre, kMin, kInf);
    ggml_tensor * div_pre     = ggml_div(ctx, weights_pre, clamp_pre);
    EXPECT_STREQ(router_sum_rows_refusal(sum_pre), "prefill refused: token axis > 1");
    EXPECT_STREQ(router_clamp_refusal(clamp_pre), "prefill refused: token axis > 1");
    EXPECT_STREQ(router_div_refusal(div_pre), "prefill refused: token axis > 1");
    EXPECT_STREQ(router_clamp_refusal(ggml_clamp(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2), kMin, kInf)),
                 "prefill refused: token axis > 1");
    EXPECT_STREQ(router_sum_rows_refusal(ggml_sum_rows(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2))),
                 "prefill refused: token axis > 1");

    // --- other shapes --------------------------------------------------------
    EXPECT_STREQ(router_sum_rows_refusal(ggml_sum_rows(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1))),
                 "not the router weights shape {8,1}");
    EXPECT_STREQ(router_clamp_refusal(ggml_clamp(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1), kMin, kInf)),
                 "not the router sum shape {1,1}");
    EXPECT_STREQ(router_div_refusal(ggml_div(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1),
                                               ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1))),
                 "not the router weights shape {8,1}");
    EXPECT_STREQ(router_div_refusal(ggml_div(ctx, weights, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1))),
                 "divisor not the {1,1} clamped sum");

    // --- clamp bounds other than the router's (the "scale" parameter) --------
    EXPECT_STREQ(router_clamp_refusal(ggml_clamp(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1), 0.0f, kInf)),
                 "clamp min != 2^-14");
    EXPECT_STREQ(router_clamp_refusal(ggml_clamp(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1), -0.0f, kInf)),
                 "clamp min != 2^-14");
    EXPECT_STREQ(router_clamp_refusal(ggml_clamp(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1), kMin, 1.0f)),
                 "clamp max != +inf");
    EXPECT_STREQ(router_clamp_refusal(ggml_clamp(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1), kMin,
                                                 -std::numeric_limits<float>::infinity())),
                 "clamp max != +inf");

    // --- non-f32 -------------------------------------------------------------
    EXPECT_STREQ(router_sum_rows_refusal(ggml_sum_rows(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 1))),
                 "not F32");
    EXPECT_STREQ(router_clamp_refusal(ggml_clamp(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1, 1), kMin, kInf)),
                 "not F32");
    EXPECT_STREQ(router_div_refusal(ggml_div(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 1),
                                               ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1, 1))),
                 "not F32");

    // --- wrong op / null -----------------------------------------------------
    EXPECT_STREQ(router_norm_claim_refusal(nullptr), "null");
    EXPECT_STREQ(router_norm_claim_refusal(weights), "not a Stage A router-norm op");
    EXPECT_STREQ(router_sum_rows_refusal(nullptr), "not SUM_ROWS");
    EXPECT_STREQ(router_clamp_refusal(weights), "not CLAMP");
    EXPECT_STREQ(router_div_refusal(weights), "not DIV");

    // --- Stage B/C shared forms: SOFT_MAX / ARGSORT --------------------------
    ggml_tensor * logits   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    ggml_tensor * sm       = ggml_soft_max(ctx, logits);
    ggml_tensor * mask     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    ggml_tensor * sm_mask  = ggml_soft_max_ext(ctx, logits, mask, 1.0f, 0.0f);
    ggml_tensor * sm_scale = ggml_soft_max_ext(ctx, logits, nullptr, 0.5f, 0.0f);
    ggml_tensor * sinks    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_soft_max_add_sinks(sm, sinks);
    EXPECT_STREQ(router_soft_max_refusal(ggml_soft_max(ctx, logits)), nullptr) << "plain router SOFT_MAX";
    EXPECT_STREQ(router_soft_max_refusal(sm_mask), "mask not supported");
    EXPECT_STREQ(router_soft_max_refusal(sm_scale), "scale != 1.0");
    EXPECT_STREQ(router_soft_max_refusal(sm), "sinks not supported");
    EXPECT_STREQ(router_soft_max_refusal(ggml_soft_max(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1))),
                 "not the router logits shape {256,1}");
    EXPECT_STREQ(router_soft_max_refusal(ggml_soft_max(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2))),
                 "prefill refused: token axis > 1");
    EXPECT_STREQ(router_soft_max_refusal(ggml_soft_max(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 1))),
                 "not F32");
    EXPECT_STREQ(router_soft_max_refusal(logits), "not SOFT_MAX");

    ggml_tensor * arg_desc = ggml_argsort(ctx, logits, GGML_SORT_ORDER_DESC);
    ggml_tensor * arg_asc  = ggml_argsort(ctx, logits, GGML_SORT_ORDER_ASC);
    EXPECT_STREQ(router_argsort_refusal(arg_desc), nullptr) << "router ARGSORT DESC";
    EXPECT_STREQ(router_argsort_refusal(arg_asc), "not DESC");
    EXPECT_STREQ(router_argsort_refusal(ggml_argsort(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1),
                                                      GGML_SORT_ORDER_DESC)),
                 "not the router logits shape {256,1}");
    EXPECT_STREQ(router_argsort_refusal(ggml_argsort(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2),
                                                      GGML_SORT_ORDER_DESC)),
                 "prefill refused: token axis > 1");
    EXPECT_STREQ(router_argsort_refusal(logits), "not ARGSORT");

    ggml_free(ctx);
}

// h1451 Stage A: the knob is read once in backend_knobs with the not_zero
// parse (default ON); the claim and dispatch call the shared predicate, and
// neither the dispatch path nor the predicate reads the environment or keeps
// file-scope state.
TEST(knobs, h1451_router_claim_knob_and_predicate_wiring) {
    const std::string bknobs = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-backend-knobs.h");
    ASSERT_FALSE(bknobs.empty());
    const std::string bknobs_code = strip_cc_comments(bknobs);
    EXPECT_NE(bknobs_code.find("not_zero(\"GGML_GAUDI_ROUTER_NORM_EXACT\")"), std::string::npos)
        << "the knob is read once in backend_knobs with the not_zero parse (default ON)";
    EXPECT_EQ(bknobs_code.find("knob_getenv(\"GGML_GAUDI_ROUTER_NORM_EXACT\")"),
              std::string::npos)
        << "backend_knobs reads its knobs through its own parse helpers";

    for (const char * file : { "gaudi-ops.cpp", "ggml-gaudi.cpp", "gaudi-router-claim.h" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("GGML_GAUDI_ROUTER_NORM_EXACT"), std::string::npos)
            << file << " must not name the knob (backend_knobs owns the one read)";
    }

    const std::string gguf = read_file(std::string(GAUDI_SOURCE_DIR) + "/ggml-gaudi.cpp");
    ASSERT_FALSE(gguf.empty());
    const std::string gguf_code = strip_cc_comments(gguf);
    EXPECT_NE(gguf_code.find("kb.router_norm_exact()"), std::string::npos);
    EXPECT_NE(gguf_code.find("router_norm_claim_refusal(op)"), std::string::npos);

    const std::string ops = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp");
    ASSERT_FALSE(ops.empty());
    const std::string ops_code = strip_cc_comments(ops);
    EXPECT_NE(ops_code.find("case GGML_OP_SUM_ROWS:"), std::string::npos);
    EXPECT_NE(ops_code.find("case GGML_OP_CLAMP:"), std::string::npos);
    EXPECT_NE(ops_code.find("case GGML_OP_DIV:"), std::string::npos);
    EXPECT_NE(ops_code.find("\"ggml_sum_rows_f32_exact\""), std::string::npos);
    EXPECT_NE(ops_code.find("\"ggml_clamp_f32_exact\""), std::string::npos);
    EXPECT_NE(ops_code.find("\"ggml_div_f32_exact\""), std::string::npos);
    EXPECT_NE(ops_code.find("router_norm_claim_refusal(dst)"), std::string::npos);
    // the dispatch cases sit before the switch default
    const size_t div_case = ops_code.find("case GGML_OP_DIV:");
    ASSERT_NE(div_case, std::string::npos);
    const size_t dflt = ops_code.find("default:", div_case);
    ASSERT_NE(dflt, std::string::npos);
    EXPECT_LT(ops_code.find("case GGML_OP_SUM_ROWS:"), div_case);
    EXPECT_LT(ops_code.find("case GGML_OP_CLAMP:"), div_case);
    EXPECT_LT(div_case, dflt);

    // h1451 Stage B: the fused knob is read once in backend_knobs with the
    // not_zero parse (default ON); the chain header is the only reader of the
    // two getters, and no dispatch/pass-fold source names the env knobs or
    // reads getenv.
    EXPECT_NE(bknobs_code.find("not_zero(\"GGML_GAUDI_ROUTER_NORM_FUSED\")"), std::string::npos)
        << "the fused knob is read once in backend_knobs with the not_zero parse (default ON)";
    EXPECT_EQ(bknobs_code.find("knob_getenv(\"GGML_GAUDI_ROUTER_NORM_FUSED\")"),
              std::string::npos)
        << "backend_knobs reads its knobs through its own parse helpers";
    for (const char * file : { "gaudi-ops.cpp", "ggml-gaudi.cpp", "gaudi-router-claim.h",
                               "gaudi-router-chain.h", "gaudi-pass-fold.h" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("GGML_GAUDI_ROUTER_NORM_FUSED"), std::string::npos)
            << file << " must not name the fused knob (backend_knobs owns the one read)";
        EXPECT_EQ(code.find("GGML_GAUDI_ROUTER_NORM_EXACT"), std::string::npos)
            << file << " must not name the exact knob (backend_knobs owns the one read)";
    }
    const std::string chain =
        read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-router-chain.h");
    ASSERT_FALSE(chain.empty());
    const std::string chain_code = strip_cc_comments(chain);
    EXPECT_NE(chain_code.find("kb.router_norm_exact()"), std::string::npos);
    EXPECT_NE(chain_code.find("kb.router_norm_fused()"), std::string::npos);
    EXPECT_NE(chain_code.find("build_router_chain_plan"), std::string::npos);
    EXPECT_NE(ops_code.find("\"ggml_router_norm_f32_exact\""), std::string::npos);
    EXPECT_NE(ops_code.find("router_norm_fused_armed()"), std::string::npos);
    EXPECT_NE(gguf_code.find("router_norm_fused_armed()"), std::string::npos);
    EXPECT_NE(gguf_code.find("build_router_chain_plan"), std::string::npos);
    EXPECT_NE(gguf_code.find("router_plan.absorbed("), std::string::npos);
}

// h1452: the route-C merge knob is read once in backend_knobs and never from
// the environment on the dispatch path: the literal appears in
// backend_knobs.h alone, the slot dispatch calls the constructor-read getter,
// and no source names the knob through a raw getenv.
TEST(knobs, h1452_moe_slot_merge_knob_wiring_census) {
    const std::string bknobs = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-backend-knobs.h");
    ASSERT_FALSE(bknobs.empty());
    const std::string bknobs_code = strip_cc_comments(bknobs);
    EXPECT_NE(bknobs_code.find("not_zero(\"GGML_GAUDI_MOE_SLOT_MERGE\")"), std::string::npos)
        << "the knob is read once in backend_knobs with the not_zero form (default ON)";
    EXPECT_EQ(bknobs_code.find("knob_getenv(\"GGML_GAUDI_MOE_SLOT_MERGE\")"), std::string::npos)
        << "backend_knobs reads its knobs through its own parse helpers";
    EXPECT_NE(bknobs_code.find("moe_slot_merge() const"), std::string::npos);

    for (const char * file : { "gaudi-ops.cpp", "gaudi-launch-hlthunk.cpp", "gaudi-launch.h",
                               "ggml-gaudi.cpp", "gaudi-pass-fold.h", "gaudi-moe-slot-gate.h" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("GGML_GAUDI_MOE_SLOT_MERGE"), std::string::npos)
            << file << " must not name the knob literal (backend_knobs owns the one read)";
    }

    const std::string ops = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp");
    ASSERT_FALSE(ops.empty());
    const size_t d0 = ops.find("static int moe_slot_tpc_dispatch(");
    ASSERT_NE(d0, std::string::npos);
    const size_t      d1            = ops.find("static bool gaudi_compute_mul_mat_id(", d0);
    ASSERT_NE(d1, std::string::npos);
    const std::string slot_dispatch = strip_cc_comments(ops.substr(d0, d1 - d0));
    EXPECT_NE(slot_dispatch.find("backend_knobs::instance().moe_slot_merge()"), std::string::npos)
        << "the dispatch reads the knob through the constructor-read getter";
    EXPECT_EQ(slot_dispatch.find("getenv"), std::string::npos)
        << "no environment read on the route-C dispatch path";
    EXPECT_EQ(slot_dispatch.find("GGML_GAUDI_"), std::string::npos)
        << "the knob literal stays in backend_knobs";
    EXPECT_NE(slot_dispatch.find("ensure_batch_arena_lazy("), std::string::npos)
        << "the merge arm uses the lazy arena reservation";
    EXPECT_NE(slot_dispatch.find("exempt_graph_from_op_cut()"), std::string::npos)
        << "a merged route-C MoE dispatch exempts its graph from the op-count cut";
}

// h1452: GGML_GAUDI_BATCH_CUT_TAIL_MERGE is default ON (the not_zero form):
// unset, empty and any value but exactly "0" are ON; exactly "0" is the
// same-binary OFF arm (today's cut). Read once in backend_knobs.
TEST(knobs, h1452_batch_cut_tail_merge_knob_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char *      name  = "GGML_GAUDI_BATCH_CUT_TAIL_MERGE";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().batch_cut_tail_merge()) << "unset defaults ON";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().batch_cut_tail_merge()) << "empty is ON";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().batch_cut_tail_merge()) << "exactly \"0\" is OFF";
    for (const char * v : { "1", "on", "yes" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().batch_cut_tail_merge()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().batch_cut_tail_merge()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1452: the tail-merge knob is read once in backend_knobs, copied once in the
// launcher constructor, and never read from the environment on the launch path.
// The cut condition carries the graph exemption (cut_exempt_graph_) and the
// pure tail-merge decision; the graph loop supplies the lookahead.
TEST(knobs, h1452_batch_cut_tail_merge_knob_wiring_census) {
    const std::string bknobs = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-backend-knobs.h");
    ASSERT_FALSE(bknobs.empty());
    const std::string bknobs_code = strip_cc_comments(bknobs);
    EXPECT_NE(bknobs_code.find("not_zero(\"GGML_GAUDI_BATCH_CUT_TAIL_MERGE\")"), std::string::npos)
        << "the knob is read once in backend_knobs with the not_zero form (default ON)";
    EXPECT_NE(bknobs_code.find("batch_cut_tail_merge() const"), std::string::npos);

    for (const char * file : { "gaudi-ops.cpp", "gaudi-ops.h", "gaudi-launch-hlthunk.cpp", "gaudi-launch.h",
                               "ggml-gaudi.cpp", "gaudi-pass-fold.h" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("GGML_GAUDI_BATCH_CUT_TAIL_MERGE"), std::string::npos)
            << file << " must not name the knob literal (backend_knobs owns the one read)";
    }

    const std::string hl = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-launch-hlthunk.cpp");
    ASSERT_FALSE(hl.empty());
    const std::string hl_code = strip_cc_comments(hl);
    EXPECT_NE(hl_code.find("batch_cut_tail_merge_ = ggml::gaudi::backend_knobs::instance().batch_cut_tail_merge()"),
              std::string::npos)
        << "the launcher copies the knob once in its constructor";
    const size_t l0 = hl_code.find("int launch(const gaudi_launch_desc");
    ASSERT_NE(l0, std::string::npos);
    const size_t      l1          = hl_code.find("int synchronize() override", l0);
    ASSERT_NE(l1, std::string::npos);
    const std::string launch_body = hl_code.substr(l0, l1 - l0);
    EXPECT_EQ(launch_body.find("getenv"), std::string::npos)
        << "no environment read on the launch path";
    EXPECT_NE(launch_body.find("op_cut_fires("), std::string::npos)
        << "the op-count cut uses the pure decision helper";
    EXPECT_NE(launch_body.find("cut_exempt_graph_"), std::string::npos)
        << "the cut condition carries the merged-MoE graph exemption";
    EXPECT_NE(launch_body.find("cut_tail_merge_skip("), std::string::npos)
        << "the cut condition uses the pure tail-merge decision helper";

    const std::string gguf = read_file(std::string(GAUDI_SOURCE_DIR) + "/ggml-gaudi.cpp");
    ASSERT_FALSE(gguf.empty());
    const std::string gguf_code = strip_cc_comments(gguf);
    EXPECT_NE(gguf_code.find("gaudi_cut_tail_lookahead("), std::string::npos)
        << "the node loop supplies the tail-merge lookahead";
    EXPECT_NE(gguf_code.find("set_cut_tail_lookahead("), std::string::npos);

    const std::string launch_h = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-launch.h");
    ASSERT_FALSE(launch_h.empty());
    const std::string launch_h_code = strip_cc_comments(launch_h);
    EXPECT_NE(launch_h_code.find("cut_tail_merge_skip("), std::string::npos);
    EXPECT_NE(launch_h_code.find("burst_launch_lookahead("), std::string::npos);
    EXPECT_NE(launch_h_code.find("op_cut_fires("), std::string::npos);
}

// h1456 flagless flip: GGML_GAUDI_MOE_SLOT_WIDE is default ON (the not_zero
// form, like the shipped router knobs): unset, empty and any value but exactly
// "0" are ON; exactly "0" is the same-binary opt-out. Read once in
// backend_knobs.
TEST(knobs, h1456_moe_slot_wide_knob_default_on_not_zero) {
    using ggml::gaudi::backend_knobs;
    const char *      name  = "GGML_GAUDI_MOE_SLOT_WIDE";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_wide()) << "unset is ON (flagless default)";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_wide()) << "empty is ON";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().moe_slot_wide()) << "exactly \"0\" is OFF";
    for (const char * v : { "1", "on", "00", "0x0" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().moe_slot_wide()) << "\"" << v << "\" is ON";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_wide()) << "restored unset is ON";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1456: the wide selection is read through backend_knobs (no env read on the
// dispatch path), lives in the slot dispatch, and selects the wide kernel only
// for qualifying shapes (K >= 1024 and N >= 4); the base launch stays verbatim.
TEST(knobs, h1456_moe_slot_wide_dispatch_census) {
    const std::string bknobs = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-backend-knobs.h");
    ASSERT_FALSE(bknobs.empty());
    const std::string bknobs_code = strip_cc_comments(bknobs);
    EXPECT_NE(bknobs_code.find("not_zero(\"GGML_GAUDI_MOE_SLOT_WIDE\")"), std::string::npos)
        << "the knob is read once in backend_knobs with the default-ON not_zero form";
    EXPECT_EQ(bknobs_code.find("knob_getenv(\"GGML_GAUDI_MOE_SLOT_WIDE\")"), std::string::npos)
        << "backend_knobs reads its knobs through its own parse helpers";
    EXPECT_NE(bknobs_code.find("moe_slot_wide() const"), std::string::npos);

    for (const char * file : { "gaudi-ops.cpp", "ggml-gaudi.cpp", "gaudi-pass-fold.h", "gaudi-moe-slot-gate.h",
                               "gaudi-launch-hlthunk.cpp", "gaudi-launch.h" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("GGML_GAUDI_MOE_SLOT_WIDE"), std::string::npos)
            << file << " must not name the knob literal (backend_knobs owns the one read)";
    }

    const std::string ops = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp");
    ASSERT_FALSE(ops.empty());
    const size_t d0 = ops.find("static int moe_slot_tpc_dispatch(");
    ASSERT_NE(d0, std::string::npos);
    const size_t      d1            = ops.find("static bool gaudi_compute_mul_mat_id(", d0);
    ASSERT_NE(d1, std::string::npos);
    const std::string slot_dispatch = strip_cc_comments(ops.substr(d0, d1 - d0));
    EXPECT_EQ(slot_dispatch.find("getenv"), std::string::npos)
        << "no environment read on the route-C dispatch path";
    EXPECT_EQ(slot_dispatch.find("GGML_GAUDI_"), std::string::npos)
        << "the knob literal stays in backend_knobs";
    EXPECT_NE(slot_dispatch.find("backend_knobs::instance().moe_slot_wide()"), std::string::npos)
        << "the dispatch reads the constructor-read getter";
    EXPECT_NE(slot_dispatch.find("k_u >= 1024u && n_u >= 4u"), std::string::npos)
        << "wide only when K >= 1024 and N >= 4";
    EXPECT_NE(slot_dispatch.find("\"ggml_moe_f8_slot_gemv_kc_wide\""), std::string::npos)
        << "the wide kernel is dispatched by name";
    EXPECT_NE(slot_dispatch.find("d.index_space[0] = n_used_u * ((n_u + 3u) / 4u);"), std::string::npos)
        << "the wide launch uses n_used * ceil(N/4) items";
    EXPECT_NE(slot_dispatch.find("d.index_space[0]    = n_used_u * n_u;"), std::string::npos)
        << "the base launch keeps its original index space";
    EXPECT_NE(slot_dispatch.find("\"ggml_moe_f8_slot_gemv_kc\""), std::string::npos)
        << "the base kernel name stays in the dispatch";
}

// h1457 default flip: GGML_GAUDI_MME_LIST_CACHE is default ON (the backend's
// not-zero convention, as GGML_GAUDI_MME_CB_RESIDENT): unset, empty and any
// value other than exactly "0" are ON; exactly "0" opts out. The pure parse is
// scal_mme_list_cache_value_on; scal_pass_knobs reads it once via once<bool>.
TEST(knobs, h1457_mme_list_cache_knob_default_on_not_zero) {
    using ggml::gaudi::scal_mme_list_cache_value_on;
    using ggml::gaudi::scal_pass_knobs;
    const char *      name  = "GGML_GAUDI_MME_LIST_CACHE";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    EXPECT_TRUE(scal_mme_list_cache_value_on(nullptr)) << "unset is ON (flagless default)";
    EXPECT_TRUE(scal_mme_list_cache_value_on("")) << "empty is ON";
    EXPECT_FALSE(scal_mme_list_cache_value_on("0")) << "exactly \"0\" opts out";
    for (const char * v : { "1", "on", "00", "0x0", "false" }) {
        EXPECT_TRUE(scal_mme_list_cache_value_on(v)) << "\"" << v << "\" is ON";
    }

    env_writer::unsetenv(name);
    EXPECT_TRUE(scal_pass_knobs::instance().mme_list_cache()) << "unset is ON (flagless default)";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(scal_pass_knobs::instance().mme_list_cache()) << "empty is ON";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(scal_pass_knobs::instance().mme_list_cache()) << "exactly \"0\" opts out";
    for (const char * v : { "1", "on", "00", "0x0" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(scal_pass_knobs::instance().mme_list_cache()) << "\"" << v << "\" is ON";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(scal_pass_knobs::instance().mme_list_cache()) << "restored unset is ON";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// h1458: the Q4_0 slot lane's wiring census. The knob is default ON
// (not_zero form, parsed once in backend_knobs); the dispatch and the fold
// call the same shared predicate; the dispatch does no host ids handling and
// no synchronize; the arena invalidation is wired into both forget and clear.
TEST(knobs, h1458_moe_slot_quant_predicate_shared_and_arena_invalidation) {
    using ggml::gaudi::backend_knobs;
    const char *      name  = "GGML_GAUDI_MOE_SLOT_QUANT";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant()) << "unset defaults ON";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant()) << "empty is ON";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().moe_slot_quant()) << "\"0\" is OFF";
    for (const char * v : { "1", "on", "yes", "00" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().moe_slot_quant()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant()) << "restored unset is ON";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }

    const std::string bknobs = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-backend-knobs.h");
    ASSERT_FALSE(bknobs.empty());
    const std::string bknobs_code = strip_cc_comments(bknobs);
    EXPECT_NE(bknobs_code.find("not_zero(\"GGML_GAUDI_MOE_SLOT_QUANT\")"), std::string::npos)
        << "the knob is read once in backend_knobs with the not_zero form (default ON)";
    EXPECT_EQ(bknobs_code.find("knob_getenv(\"GGML_GAUDI_MOE_SLOT_QUANT\")"), std::string::npos);

    const std::string gate = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-moe-slot-gate.h");
    ASSERT_FALSE(gate.empty());
    EXPECT_NE(gate.find("inline bool moe_slot_quant_shape_ok(const ggml_tensor * node)"), std::string::npos);
    EXPECT_NE(gate.find("inline bool moe_slot_quant_node(const ggml_tensor * node)"), std::string::npos);
    EXPECT_NE(gate.find("backend_knobs::instance().moe_slot_quant()"), std::string::npos);
    EXPECT_NE(gate.find("inline bool moe_slot_quant_arena_present(const ggml_tensor * w)"), std::string::npos);
    EXPECT_NE(gate.find("inline bool moe_slot_quant_dispatch_ready("), std::string::npos);

    const std::string fold = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-pass-fold.h");
    ASSERT_FALSE(fold.empty());
    const size_t f0 = fold.find("inline bool gaudi_pass_node_content_dependent(");
    ASSERT_NE(f0, std::string::npos);
    const size_t      f1        = fold.find("gaudi_pass_graph_content_dependent", f0);
    ASSERT_NE(f1, std::string::npos);
    const std::string fold_body = fold.substr(f0, f1 - f0);
    EXPECT_NE(fold_body.find("moe_slot_quant_node(node)"), std::string::npos)
        << "the fold must call the shared Q4_0 slot predicate";

    const std::string ops = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp");
    ASSERT_FALSE(ops.empty());
    const size_t q0 = ops.find("static int moe_slot_quant_dispatch(");
    ASSERT_NE(q0, std::string::npos);
    const size_t      q1             = ops.find("static bool gaudi_compute_mul_mat_id(", q0);
    ASSERT_NE(q1, std::string::npos);
    const std::string quant_dispatch = strip_cc_comments(ops.substr(q0, q1 - q0));
    EXPECT_NE(quant_dispatch.find("moe_slot_quant_shape_ok(dst)"), std::string::npos)
        << "the dispatch must first check the shared shape conditions";
    EXPECT_NE(quant_dispatch.find("moe_slot_quant_dispatch_ready(dst"), std::string::npos)
        << "the dispatch must go through the on-demand arena gate";
    EXPECT_NE(quant_dispatch.find("gaudi_moe_slot_quant_arena_ensure("), std::string::npos)
        << "the dispatch must fill the arena on demand when it is absent";
    EXPECT_NE(quant_dispatch.find("ggml_backend_buffer_is_host(as->buffer)"), std::string::npos)
        << "the dispatch must require a device-resident weight before filling";
    EXPECT_NE(quant_dispatch.find("moe_slot_quant_node(dst)"), std::string::npos)
        << "the dispatch must call the shared quantized slot predicate after the fill";
    for (const char * forbidden :
         { "group_rows", "ids->data", "moe_read_bytes", "memcpy", "gaudi_session_copy_h2d",
           "set_rows_f32", "synchronize()" }) {
        EXPECT_EQ(quant_dispatch.find(forbidden), std::string::npos)
            << "the quantized slot dispatch must not use " << forbidden;
    }
    EXPECT_NE(quant_dispatch.find("\"ggml_quantize_q8_1\""), std::string::npos);
    EXPECT_NE(quant_dispatch.find("\"ggml_moe_q4_0_slot_gemv_kc\""), std::string::npos);
    EXPECT_NE(quant_dispatch.find("moe_slot_quant_wq_view("), std::string::npos);
    EXPECT_NE(quant_dispatch.find("moe_slot_quant_wd_view("), std::string::npos);
    EXPECT_NE(quant_dispatch.find("n_used_u * (spec.n_pad / 256u)"), std::string::npos);
    EXPECT_NE(quant_dispatch.find("kMoeSlotQuantScratchSlotBase"), std::string::npos);
    EXPECT_NE(quant_dispatch.find("l.exempt_graph_from_op_cut()"), std::string::npos);
    EXPECT_NE(quant_dispatch.find("d.items_are_streams = true;"), std::string::npos);
    EXPECT_NE(quant_dispatch.find("d.parts_hint        = 24u;"), std::string::npos);

    // no production source outside backend_knobs names the knob literal
    for (const char * file : { "gaudi-ops.cpp", "ggml-gaudi.cpp", "gaudi-pass-fold.h",
                               "gaudi-moe-slot-gate.h", "gaudi-repack.cpp" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("GGML_GAUDI_MOE_SLOT_QUANT"), std::string::npos)
            << file << " must not name the knob (backend_knobs owns the one read)";
    }

    // forget and clear both drop the arena entry and clear its geometry
    const std::string repack = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-repack.cpp");
    ASSERT_FALSE(repack.empty());
    const std::string repack_code = strip_cc_comments(repack);
    const size_t      fg0 = repack_code.find("void gaudi_gemv_repack_forget(");
    ASSERT_NE(fg0, std::string::npos);
    const size_t      fg1 = repack_code.find("\n}", fg0);
    ASSERT_NE(fg1, std::string::npos);
    const std::string forget_body = repack_code.substr(fg0, fg1 - fg0);
    EXPECT_NE(forget_body.find("entry_clear(ar, ex->moe_slot_arena.entry, ex->moe_slot_arena.has, -1)"),
              std::string::npos);
    EXPECT_NE(forget_body.find("ex->moe_slot_arena.clear()"), std::string::npos);
    const size_t      ec0 = repack_code.find("void gaudi_repack_extra_clear(");
    ASSERT_NE(ec0, std::string::npos);
    const size_t      ec1 = repack_code.find("\n}", ec0);
    ASSERT_NE(ec1, std::string::npos);
    const std::string clear_body = repack_code.substr(ec0, ec1 - ec0);
    EXPECT_NE(clear_body.find("entry_clear(ar, ex.moe_slot_arena.entry, ex.moe_slot_arena.has, -1)"),
              std::string::npos);
    EXPECT_NE(clear_body.find("ex.moe_slot_arena.clear()"), std::string::npos);
    EXPECT_NE(repack_code.find("bool gaudi_moe_slot_quant_arena_ensure(gaudi_arena & ar, int fd, const struct ggml_tensor * as)"),
              std::string::npos)
        << "the on-demand arena entry must exist in gaudi-repack.cpp";
}

// h1458: the Q8_0 sibling knob GGML_GAUDI_MOE_SLOT_QUANT_Q8 — default ON
// since the flagless flip (not_zero form: unset, empty and any value but
// exactly "0" are ON; "0" is the opt-out), read ONCE in backend_knobs. The
// dispatch and the fold call the same shared predicate
// (moe_slot_quant_node / moe_slot_quant_enabled), which admits Q8_0 only
// under this knob and Q4_0 only under GGML_GAUDI_MOE_SLOT_QUANT; the dispatch
// launches the Q8_0 slot ELF for a Q8_0 weight and the repack eager fill
// honours the Q8_0 knob.
TEST(knobs, h1458_moe_slot_quant_q8_knob_default_on_and_wiring) {
    using ggml::gaudi::backend_knobs;
    const char *      name  = "GGML_GAUDI_MOE_SLOT_QUANT_Q8";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    // not_zero form: unset, empty and any value but exactly "0" are ON;
    // exactly "0" is the same-binary opt-out.
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant_q8()) << "unset defaults ON";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant_q8()) << "empty is ON";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().moe_slot_quant_q8()) << "\"0\" is OFF";
    for (const char * v : { "1", "on", "yes", "00", "0x0" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().moe_slot_quant_q8()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant_q8()) << "restored unset is ON";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }

    const std::string bknobs = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-backend-knobs.h");
    ASSERT_FALSE(bknobs.empty());
    const std::string bknobs_code = strip_cc_comments(bknobs);
    EXPECT_NE(bknobs_code.find("not_zero(\"GGML_GAUDI_MOE_SLOT_QUANT_Q8\")"), std::string::npos)
        << "the knob is read once in backend_knobs with the not_zero form (default ON)";
    EXPECT_EQ(bknobs_code.find("strict_on(\"GGML_GAUDI_MOE_SLOT_QUANT_Q8\")"), std::string::npos)
        << "the Q8_0 knob no longer uses the strict opt-in parse";
    EXPECT_NE(bknobs_code.find("bool moe_slot_quant_q8() const"), std::string::npos)
        << "the Q8_0 knob getter exists";
    EXPECT_EQ(bknobs_code.find("knob_getenv(\"GGML_GAUDI_MOE_SLOT_QUANT_Q8\")"), std::string::npos);

    // The shared type switch is in the gate header and the shape predicate
    // uses it (so the fold and the dispatch cannot disagree).
    const std::string gate = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-moe-slot-gate.h");
    ASSERT_FALSE(gate.empty());
    const std::string gate_code = strip_cc_comments(gate);
    EXPECT_NE(gate_code.find("inline bool moe_slot_quant_enabled(ggml_type t)"), std::string::npos);
    EXPECT_NE(gate_code.find("backend_knobs::instance().moe_slot_quant_q8()"), std::string::npos);
    EXPECT_NE(gate_code.find("GGML_TYPE_Q8_0"), std::string::npos);
    EXPECT_NE(gate_code.find("moe_slot_quant_enabled(as->type)"), std::string::npos)
        << "moe_slot_quant_shape_ok must gate on the weight type's own knob";
    EXPECT_NE(gate_code.find("inline bool moe_slot_quant_node(const ggml_tensor * node)"), std::string::npos);
    EXPECT_NE(gate_code.find("st.type == w->type"), std::string::npos)
        << "the arena present check must match the weight type";

    const std::string fold = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-pass-fold.h");
    ASSERT_FALSE(fold.empty());
    const size_t f0 = fold.find("inline bool gaudi_pass_node_content_dependent(");
    ASSERT_NE(f0, std::string::npos);
    const size_t      f1        = fold.find("gaudi_pass_graph_content_dependent", f0);
    ASSERT_NE(f1, std::string::npos);
    const std::string fold_body = fold.substr(f0, f1 - f0);
    EXPECT_NE(fold_body.find("moe_slot_quant_node(node)"), std::string::npos)
        << "the fold must call the shared quantized slot predicate (Q4_0 and Q8_0)";

    // Dispatch census: same shared predicate, both ELF names, no host ids.
    const std::string ops = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp");
    ASSERT_FALSE(ops.empty());
    const size_t q0 = ops.find("static int moe_slot_quant_dispatch(");
    ASSERT_NE(q0, std::string::npos);
    const size_t      q1             = ops.find("static bool gaudi_compute_mul_mat_id(", q0);
    ASSERT_NE(q1, std::string::npos);
    const std::string quant_dispatch = strip_cc_comments(ops.substr(q0, q1 - q0));
    EXPECT_NE(quant_dispatch.find("moe_slot_quant_shape_ok(dst)"), std::string::npos);
    EXPECT_NE(quant_dispatch.find("moe_slot_quant_dispatch_ready(dst"), std::string::npos);
    EXPECT_NE(quant_dispatch.find("gaudi_moe_slot_quant_arena_ensure("), std::string::npos);
    EXPECT_NE(quant_dispatch.find("moe_slot_quant_node(dst)"), std::string::npos);
    EXPECT_NE(quant_dispatch.find("\"ggml_moe_q4_0_slot_gemv_kc\""), std::string::npos);
    EXPECT_NE(quant_dispatch.find("\"ggml_moe_q8_0_slot_gemv_kc\""), std::string::npos);
    EXPECT_NE(quant_dispatch.find("\"ggml_quantize_q8_1\""), std::string::npos);
    EXPECT_NE(quant_dispatch.find("as->type == GGML_TYPE_Q8_0"), std::string::npos)
        << "the dispatch must pick the Q8_0 ELF from the weight type";
    for (const char * forbidden :
         { "group_rows", "ids->data", "moe_read_bytes", "memcpy", "gaudi_session_copy_h2d", "set_rows_f32",
           "synchronize()" }) {
        EXPECT_EQ(quant_dispatch.find(forbidden), std::string::npos)
            << "the quantized slot dispatch must not use " << forbidden;
    }

    // No production source outside backend_knobs names the Q8_0 knob literal.
    for (const char * file : { "gaudi-ops.cpp", "ggml-gaudi.cpp", "gaudi-pass-fold.h", "gaudi-moe-slot-gate.h",
                               "gaudi-moe-slot-quant.h", "gaudi-repack.cpp", "gaudi-ops.h" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("GGML_GAUDI_MOE_SLOT_QUANT_Q8"), std::string::npos)
            << file << " must not name the knob (backend_knobs owns the one read)";
    }

    // Repack: the eager arena fill honours the Q8_0 knob for a Q8_0 weight and
    // the arena state records the weight type.
    const std::string repack = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-repack.cpp");
    ASSERT_FALSE(repack.empty());
    const std::string repack_code = strip_cc_comments(repack);
    const size_t      er0         = repack_code.find("bool gaudi_moe_expert_repack(");
    ASSERT_NE(er0, std::string::npos);
    const size_t      er1 = repack_code.find("\n}", er0);
    ASSERT_NE(er1, std::string::npos);
    const std::string repack_body = repack_code.substr(er0, er1 - er0);
    EXPECT_NE(repack_body.find("GGML_TYPE_Q8_0"), std::string::npos);
    EXPECT_NE(repack_body.find("moe_slot_quant_q8()"), std::string::npos)
        << "the eager arena fill must honour GGML_GAUDI_MOE_SLOT_QUANT_Q8";
    EXPECT_NE(repack_body.find("moe_slot_quant()"), std::string::npos)
        << "the Q4_0 eager fill path must remain";
    EXPECT_NE(repack_code.find("bool gaudi_moe_slot_quant_arena_ensure(gaudi_arena & ar, int fd, const struct ggml_tensor * as)"),
              std::string::npos);
    EXPECT_NE(repack_code.find("st.type = as->type"), std::string::npos)
        << "the arena state records the weight type";
    // Q4_0's arena log line text stays byte-identical for the existing scripts.
    EXPECT_NE(repack_code.find("ggml-gaudi: %s slot arena %s: %u experts, %.1f + %.1f MiB"), std::string::npos);
}

// h1466: GGML_GAUDI_ARC_DEBUG — the ARC debug-mode opt-in (strict opt-in,
// default OFF: unset / empty / exactly "0" are OFF; any other non-empty value
// is ON). Pins the pure parse, the session_knobs table read and the gated
// shipped enter points; the release paths keep their held-only flags.
TEST(knobs, h1466_arc_debug_knob_parse_and_table) {
    using ggml::gaudi::arc_debug_knob_on;
    using ggml::gaudi::session_knobs;
    const char *      name  = "GGML_GAUDI_ARC_DEBUG";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    EXPECT_FALSE(arc_debug_knob_on(nullptr));
    EXPECT_FALSE(arc_debug_knob_on(""));
    EXPECT_FALSE(arc_debug_knob_on("0"));
    EXPECT_TRUE(arc_debug_knob_on("1"));
    EXPECT_TRUE(arc_debug_knob_on("yes"));
    EXPECT_TRUE(arc_debug_knob_on("00"));
    EXPECT_TRUE(arc_debug_knob_on("on"));

    env_writer::unsetenv(name);
    EXPECT_FALSE(session_knobs::instance().arc_debug()) << "unset defaults OFF";
    env_writer::setenv(name, "", 1);
    EXPECT_FALSE(session_knobs::instance().arc_debug()) << "empty is OFF";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(session_knobs::instance().arc_debug()) << "\"0\" is OFF";
    for (const char * v : { "1", "on", "yes", "00", "0x0" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(session_knobs::instance().arc_debug()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_FALSE(session_knobs::instance().arc_debug()) << "restored unset is OFF";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }

    const std::string sk = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-session-knobs.h");
    ASSERT_FALSE(sk.empty());
    const std::string sk_code = strip_cc_comments(sk);
    EXPECT_NE(sk_code.find("arc_debug_knob_on(str(\"GGML_GAUDI_ARC_DEBUG\"))"), std::string::npos)
        << "the knob is read once in session_knobs";
    EXPECT_NE(sk_code.find("bool arc_debug() const"), std::string::npos) << "the knob getter exists";
    EXPECT_EQ(sk_code.find("knob_getenv(\"GGML_GAUDI_ARC_DEBUG\")"), std::string::npos)
        << "only the table's str() helper reads the knob";

    for (const char * file : { "gaudi-scal-operands.cpp", "gaudi-scal-stream.cpp", "gaudi-sched-arc.cpp",
                               "gaudi-hlthunk-session.cpp", "gaudi-launch-hlthunk.cpp", "gaudi-ops.cpp",
                               "gaudi-scal-tpc-pass.cpp" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_NE(code.find("arc_debug()"), std::string::npos)
            << file << " must gate its ARC debug-mode enter on session_knobs::arc_debug()";
        EXPECT_EQ(code.find("knob_getenv(\"GGML_GAUDI_ARC_DEBUG\")"), std::string::npos)
            << file << " must not read the knob directly";
    }
    // mme-desc.h has no knob dependency (it is also linked into the card-free
    // descriptor tests): its SOB read takes the flag from the production callers.
    const std::string mme = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-mme-desc.h");
    ASSERT_FALSE(mme.empty());
    const std::string mme_code = strip_cc_comments(mme);
    EXPECT_NE(mme_code.find("enter_arc_debug"), std::string::npos)
        << "mme_sob_read must take the ARC debug-mode enter flag";
    EXPECT_EQ(mme_code.find("GGML_GAUDI_ARC_DEBUG"), std::string::npos)
        << "mme-desc.h must stay knob-table free";

    // A handle releases only a hold it took.
    const std::string operands =
        read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-scal-operands.cpp");
    ASSERT_FALSE(operands.empty());
    const std::string operands_code = strip_cc_comments(operands);
    EXPECT_NE(operands_code.find("debug_held_"), std::string::npos)
        << "scal_operands destroys only a debug hold open() took";
    const std::string stream = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-scal-stream.cpp");
    ASSERT_FALSE(stream.empty());
    const std::string stream_code = strip_cc_comments(stream);
    EXPECT_NE(stream_code.find("debug_held_"), std::string::npos)
        << "scal_stream tears down only a debug hold init() took";
    const std::string sched = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-sched-arc.cpp");
    ASSERT_FALSE(sched.empty());
    const std::string sched_code = strip_cc_comments(sched);
    EXPECT_NE(sched_code.find("GGML_GAUDI_ARC_DEBUG is off"), std::string::npos)
        << "sched-arc dispatch refuses by name when the knob is off";
}

// h1479 L2: GGML_GAUDI_TPC_CODE_SRAM — the on-chip SRAM kernel-text default
// (default ON via not_zero: unset / empty are ON, only exactly "0" is OFF, so
// compose's empty forward for an unset knob engages the default). Pins the
// session_knobs table read and the census:
// the knob is read once in session_knobs; the loader, the operands shim and
// the launcher read the cached member, never the environment.
TEST(knobs, h1479_tpc_code_sram_knob_default_on_and_table) {
    using ggml::gaudi::session_knobs;
    const char *      name  = "GGML_GAUDI_TPC_CODE_SRAM";
    const char *      orig  = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_TRUE(session_knobs::instance().tpc_code_sram()) << "unset defaults ON";
    env_writer::setenv(name, "", 1);
    EXPECT_TRUE(session_knobs::instance().tpc_code_sram()) << "empty (compose forward) is ON";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(session_knobs::instance().tpc_code_sram()) << "\"0\" is OFF";
    for (const char * v : { "1", "on", "yes", "00", "0x0" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(session_knobs::instance().tpc_code_sram()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_TRUE(session_knobs::instance().tpc_code_sram()) << "restored unset is ON";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }

    const std::string sk = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-session-knobs.h");
    ASSERT_FALSE(sk.empty());
    const std::string sk_code = strip_cc_comments(sk);
    EXPECT_NE(sk_code.find("tpc_code_sram_     = not_zero(\"GGML_GAUDI_TPC_CODE_SRAM\")"), std::string::npos)
        << "the knob is read once in session_knobs";
    EXPECT_NE(sk_code.find("bool tpc_code_sram() const"), std::string::npos) << "the knob getter exists";
    EXPECT_EQ(sk_code.find("knob_getenv(\"GGML_GAUDI_TPC_CODE_SRAM\")"), std::string::npos)
        << "only the table's not_zero helper reads the knob";

    for (const char * file : { "gaudi-kernel-loader.cpp", "gaudi-scal-operands.cpp", "gaudi-launch-hlthunk.cpp" }) {
        const std::string text = read_file(std::string(GAUDI_SOURCE_DIR) + "/" + file);
        ASSERT_FALSE(text.empty()) << file;
        const std::string code = strip_cc_comments(text);
        EXPECT_EQ(code.find("knob_getenv(\"GGML_GAUDI_TPC_CODE_SRAM\")"), std::string::npos)
            << file << " must not read the knob directly";
    }
    const std::string loader = strip_cc_comments(
        read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-kernel-loader.cpp"));
    EXPECT_NE(loader.find("session_knobs::instance().tpc_code_sram()"), std::string::npos);
    const std::string ops = strip_cc_comments(
        read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-scal-operands.cpp"));
    EXPECT_NE(ops.find("session_knobs::instance().tpc_code_sram()"), std::string::npos);
}

// h1479 L3: GGML_GAUDI_CONV_UPDATE is a strict opt-in (default OFF): OFF for
// unset, empty and exactly "0"; ON for any other non-empty value.
TEST(knobs, h1479_conv_update_knob_strict_opt_in_default_off) {
    using ggml::gaudi::backend_knobs;
    const char * name = "GGML_GAUDI_CONV_UPDATE";
    const char * orig = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_FALSE(backend_knobs::instance().conv_update()) << "unset defaults OFF";
    env_writer::setenv(name, "", 1);
    EXPECT_FALSE(backend_knobs::instance().conv_update()) << "empty is OFF";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().conv_update()) << "exactly \"0\" is OFF";
    for (const char * v : { "1", "on", "yes", "00" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().conv_update()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_FALSE(backend_knobs::instance().conv_update()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }
}

// GGML_GAUDI_CONV_FUSED defaults ON via not_zero (unset/empty/non-"0" ON, "0"
// OFF), and the CPY-absorbing hold yields to explicit legacy L1 opt-ins.
TEST(knobs, conv_fused_default_on_not_zero_and_l1_precedence) {
    using ggml::gaudi::backend_knobs;
    const char * names[3] = { "GGML_GAUDI_CONV_FUSED", "GGML_GAUDI_CONV_UPDATE", "GGML_GAUDI_CONV_SILU" };
    std::string saved[3];
    bool had[3];
    for (int i = 0; i < 3; ++i) {
        const char * v = std::getenv(names[i]);
        had[i] = v != nullptr;
        saved[i] = had[i] ? v : "";
        env_writer::unsetenv(names[i]);
    }
    auto & kb = backend_knobs::instance();
    EXPECT_TRUE(kb.conv_fused()) << "unset defaults ON";
    EXPECT_TRUE(kb.csu_fused_active()) << "hold active by default";

    env_writer::setenv(names[0], "", 1);
    EXPECT_TRUE(kb.conv_fused()) << "empty is ON (not_zero)";
    EXPECT_TRUE(kb.csu_fused_active());
    env_writer::setenv(names[0], "0", 1);
    EXPECT_FALSE(kb.conv_fused()) << "exactly \"0\" is OFF";
    EXPECT_FALSE(kb.csu_fused_active());
    for (const char * v : { "1", "on", "00" }) {
        env_writer::setenv(names[0], v, 1);
        EXPECT_TRUE(kb.conv_fused()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(names[0]);

    env_writer::setenv(names[1], "1", 1);
    EXPECT_TRUE(kb.conv_fused()) << "getter reflects its own env";
    EXPECT_FALSE(kb.csu_fused_active()) << "explicit CONV_UPDATE=1 takes precedence over fused hold";
    env_writer::unsetenv(names[1]);
    env_writer::setenv(names[2], "1", 1);
    EXPECT_FALSE(kb.csu_fused_active()) << "explicit CONV_SILU=1 takes precedence over fused hold";
    env_writer::unsetenv(names[2]);
    EXPECT_TRUE(kb.csu_fused_active());

    for (int i = 0; i < 3; ++i) {
        if (had[i]) env_writer::setenv(names[i], saved[i].c_str(), 1);
        else        env_writer::unsetenv(names[i]);
    }
}

// h1479 L3: the decode conv-update form predicates (gaudi-conv-update-claims.h)
// against the delta tower decode graph shapes: the conv-state prepend CONCAT,
// the SSM_CONV over it and the conv-state store CPY are admitted at decode and
// refused at prefill / for the wrong tap count / wrong state extent.
TEST(knobs, h1479_conv_update_form_predicates_model_decode_shapes) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::conv_update_concat_form;
    using ggml::gaudi::conv_update_ssm_conv_form;
    using ggml::gaudi::conv_update_state_cpy_form;

    const int64_t ch = 16;
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * dst   = ggml_ssm_conv(ctx, cat, w);

    EXPECT_TRUE(conv_update_concat_form(cat));
    EXPECT_TRUE(conv_update_ssm_conv_form(dst));
    EXPECT_FALSE(conv_update_ssm_conv_form(cat));

    // the conv-state store CPY: rows 1..3 of the concat window -> the dense row
    ggml_tensor * last = ggml_view_3d(ctx, cat, 3, ch, 1, cat->nb[1], cat->nb[2], ggml_row_size(cat->type, 1));
    ggml_tensor * cell = ggml_view_2d(ctx, cache, 3 * ch, 1, cache->nb[1], 0);
    ggml_tensor * cpy  = ggml_cpy(ctx, last, cell);
    EXPECT_TRUE(conv_update_state_cpy_form(cpy));

    // prefill: two tokens along dim0 -> the concat is {5, ch}, refused
    ggml_tensor * x2   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 2);
    ggml_tensor * tr2  = ggml_transpose(ctx, x2);
    ggml_tensor * cat2 = ggml_concat(ctx, st, tr2, 0);
    ggml_tensor * dst2 = ggml_ssm_conv(ctx, cat2, w);
    EXPECT_FALSE(conv_update_concat_form(cat2));
    EXPECT_FALSE(conv_update_ssm_conv_form(dst2));
    ggml_tensor * last2 = ggml_view_3d(ctx, cat2, 3, ch, 1, cat2->nb[1], cat2->nb[2], ggml_row_size(cat2->type, 2));
    ggml_tensor * cpy2  = ggml_cpy(ctx, last2, cell);
    EXPECT_FALSE(conv_update_state_cpy_form(cpy2));

    // wrong tap count: the weight {3, ch} is not the d_conv == 4 contract
    ggml_tensor * w3   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, ch);
    ggml_tensor * dst3 = ggml_ssm_conv(ctx, cat, w3);
    EXPECT_FALSE(conv_update_ssm_conv_form(dst3));

    // a different state window ({9, ch} PLE-style) is not this form
    ggml_tensor * cache9 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 9 * ch, 1);
    ggml_tensor * st9    = ggml_reshape_3d(ctx, cache9, 9, ch, 1);
    ggml_tensor * cat9   = ggml_concat(ctx, st9, tr, 0);
    EXPECT_FALSE(conv_update_concat_form(cat9));

    // two sequences (n_seqs = 2 on the state) are refused: one slot only
    ggml_tensor * cache_s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 2);
    ggml_tensor * st_s    = ggml_reshape_3d(ctx, cache_s, 3, ch, 2);
    ggml_tensor * x_s     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ch, 1, 2);
    ggml_tensor * tr_s    = ggml_transpose(ctx, x_s);
    ggml_tensor * cat_s   = ggml_concat(ctx, st_s, tr_s, 0);
    EXPECT_FALSE(conv_update_concat_form(cat_s));

    ggml_free(ctx);
}

namespace {

// h1479 L3 / D1: the CONCAT and conv-state store CPY dispatches must never
// elide their launch under GGML_GAUDI_CONV_UPDATE (nothing is folded), and the
// SSM_CONV dispatch is the only node the knob switches. Returns an empty string
// on success, a message on violation.
std::string h1479_dispatch_fold_violation() {
    const std::string ops = read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp");
    if (ops.empty()) {
        return "gaudi-ops.cpp not found";
    }
    const size_t cat0 = ops.find("case GGML_OP_CONCAT:");
    const size_t cat1 = ops.find("case GGML_OP_FILL:", cat0);
    if (cat0 == std::string::npos || cat1 == std::string::npos) {
        return "CONCAT dispatch block not found";
    }
    if (ops.substr(cat0, cat1 - cat0).find("conv_update") != std::string::npos) {
        return "the CONCAT dispatch folds under GGML_GAUDI_CONV_UPDATE";
    }
    const size_t cpy_anchor = ops.find("// h21: flat f32 copy");
    if (cpy_anchor == std::string::npos) {
        return "CPY dispatch body not found";
    }
    const size_t cpy0 = ops.rfind("case GGML_OP_CPY:", cpy_anchor);
    const size_t cpy1 = ops.find("case GGML_OP_CONT:", cpy_anchor);
    if (cpy0 == std::string::npos || cpy1 == std::string::npos) {
        return "CPY dispatch block bounds not found";
    }
    const std::string cpy_body = ops.substr(cpy0, cpy1 - cpy0);
    // CPY must never fold under conv_update() (h1479 D1). It may fold under the
    // separate GGML_GAUDI_CONV_FUSED knob, which holds CPY and writes cpy_dst
    // from the fused kernel (predicate name conv_update_state_cpy_form is a
    // shape helper, not a knob read).
    if (cpy_body.find(".conv_update()") != std::string::npos) {
        return "the conv-state store CPY dispatch folds under GGML_GAUDI_CONV_UPDATE";
    }
    if (cpy_body.find("csu_hold") == std::string::npos && cpy_body.find(".conv_fused()") != std::string::npos) {
        return "conv_fused CPY block missing state helpers";
    }
    const size_t ssm0 = ops.find("case GGML_OP_SSM_CONV:");
    if (ssm0 == std::string::npos || ssm0 > cat0) {
        return "SSM_CONV dispatch block not found";
    }
    if (ops.substr(ssm0, cat0 - ssm0).find("conv_update_ssm_conv_form(dst)") == std::string::npos) {
        return "the SSM_CONV update dispatch seam is missing";
    }
    return {};
}

}  // namespace

// h1479 L3 / D1: a conv weight that is not dense f32 {4, ch} must not take the
// update kernel; and the CONCAT and conv-state store CPY are never folded, so
// their normal device bodies always run and keep conv_input materialised and
// the state shifted for the ordinary path.
TEST(knobs, h1479_conv_update_nonqualifying_weight_keeps_normal_bodies) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 96 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::conv_update_concat_form;
    using ggml::gaudi::conv_update_ssm_conv_form;
    using ggml::gaudi::conv_update_state_cpy_form;

    const int64_t ch    = 16;
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * dst   = ggml_ssm_conv(ctx, cat, w);
    ggml_tensor * last  = ggml_view_3d(ctx, cat, 3, ch, 1, cat->nb[1], cat->nb[2], ggml_row_size(cat->type, 1));
    ggml_tensor * cell  = ggml_view_2d(ctx, cache, 3 * ch, 1, cache->nb[1], 0);
    ggml_tensor * cpy   = ggml_cpy(ctx, last, cell);

    ASSERT_TRUE(conv_update_concat_form(cat));
    ASSERT_TRUE(conv_update_ssm_conv_form(dst));
    ASSERT_TRUE(conv_update_state_cpy_form(cpy));

    // non-f32 weight: the update kernel is not dispatched
    ggml_tensor w_f16 = *w;
    w_f16.type        = GGML_TYPE_F16;
    ggml_tensor op_f16 = *dst;
    op_f16.src[1]      = &w_f16;
    EXPECT_FALSE(conv_update_ssm_conv_form(&op_f16))
        << "a non-f32 conv weight must not take the update kernel";

    // non-contiguous weight (padded row): refused too
    ggml_tensor w_nc = *w;
    w_nc.nb[0]       = 2 * sizeof(float);
    ggml_tensor op_nc = *dst;
    op_nc.src[1]      = &w_nc;
    EXPECT_FALSE(conv_update_ssm_conv_form(&op_nc))
        << "a non-contiguous conv weight must not take the update kernel";

    // the CONCAT and CPY run their normal bodies in every case (never folded)
    EXPECT_EQ(h1479_dispatch_fold_violation(), std::string());

    ggml_free(ctx);
}

// h1479 L3 / D1: a conv-state CONCAT with no qualifying SSM_CONV consumer must
// not be folded — its normal CONCAT and store bodies stay on the path. Since
// nothing is folded in dispatch, the concat's output is always produced for
// whatever consumer it has.
TEST(knobs, h1479_conv_update_concat_without_qualifying_consumer_not_folded) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 96 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::conv_update_concat_form;
    using ggml::gaudi::conv_update_ssm_conv_form;
    using ggml::gaudi::conv_update_state_cpy_form;

    const int64_t ch    = 16;
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);

    // consumer 1: not an SSM_CONV at all
    ggml_tensor * other = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, ch, 1);
    ggml_tensor * add   = ggml_add(ctx, cat, other);
    // consumer 2: an SSM_CONV over the same concat with a non-qualifying (d_conv 3) weight
    ggml_tensor * w3    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, ch);
    ggml_tensor * conv3 = ggml_ssm_conv(ctx, cat, w3);
    // consumer 3: the loader's 512-token placement probe (leaf conv_x, 3 seqs)
    ggml_tensor * probe_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3 + 512, ch, 3);
    ggml_tensor * probe_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * probe   = ggml_ssm_conv(ctx, probe_x, probe_w);

    EXPECT_TRUE(conv_update_concat_form(cat));
    EXPECT_FALSE(conv_update_ssm_conv_form(add)) << "a non-SSM_CONV consumer does not arm the update";
    EXPECT_FALSE(conv_update_ssm_conv_form(conv3)) << "a d_conv 3 SSM_CONV does not arm the update";
    EXPECT_FALSE(conv_update_ssm_conv_form(probe)) << "the placement probe does not arm the update";

    // no fold anywhere in dispatch: the CONCAT and its store always execute
    EXPECT_EQ(h1479_dispatch_fold_violation(), std::string());

    // the CPY predicate still matches the simple store so it is claimed on the
    // device and runs its normal body (never elided)
    ggml_tensor * last = ggml_view_3d(ctx, cat, 3, ch, 1, cat->nb[1], cat->nb[2], ggml_row_size(cat->type, 1));
    ggml_tensor * cell = ggml_view_2d(ctx, cache, 3 * ch, 1, cache->nb[1], 0);
    ggml_tensor * cpy  = ggml_cpy(ctx, last, cell);
    EXPECT_TRUE(conv_update_state_cpy_form(cpy));

    ggml_free(ctx);
}

// h1479 L3 / D1: the rollback-split store (cparams.n_rs_seq > 0, a SET_ROWS
// over views of the concat window and the cache slots — llama-graph.cpp
// build_conv_state_store) is not the simple store CPY and is never folded, and
// the CONCAT is not folded either, so the rollback split always executes. At
// one decode token the update kernel's slot-0 write is the same [h1, h2, x]
// the rollback store writes, so the two agree.
TEST(knobs, h1479_conv_update_rollback_split_store_not_folded) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::conv_update_concat_form;
    using ggml::gaudi::conv_update_ssm_conv_form;
    using ggml::gaudi::conv_update_state_cpy_form;

    const int64_t ch = 16;
    const int64_t K  = 2;
    ggml_tensor * s   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, K);
    ggml_tensor * row = ggml_view_2d(ctx, s, 3 * ch, 1, s->nb[1], 0);
    ggml_tensor * st  = ggml_reshape_3d(ctx, row, 3, ch, 1);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr  = ggml_transpose(ctx, x);
    ggml_tensor * cat = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * dst = ggml_ssm_conv(ctx, cat, w);

    // the rollback-split store: windows over the last three window columns of
    // the concat, slots over the cache rows, slot_order (Kw = 1) reversed
    ggml_tensor * windows    = ggml_view_4d(ctx, cat, 3, 1, ch, 1, ggml_element_size(cat), cat->nb[1],
                                            cat->nb[2], ggml_row_size(cat->type, 1));
    ggml_tensor * slots      = ggml_view_4d(ctx, s, 3, K, ch, 1, s->nb[1], ggml_row_size(s->type, 3),
                                            s->nb[1], 0);
    ggml_tensor * slot_order = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * store      = ggml_set_rows(ctx, slots, windows, slot_order);

    ASSERT_EQ(store->op, GGML_OP_SET_ROWS);
    EXPECT_FALSE(conv_update_state_cpy_form(store))
        << "the rollback-split store is not the simple store CPY";
    EXPECT_TRUE(conv_update_concat_form(cat));
    EXPECT_TRUE(conv_update_ssm_conv_form(dst));

    // neither the CONCAT nor any store is folded: the rollback split runs
    EXPECT_EQ(h1479_dispatch_fold_violation(), std::string());

    ggml_free(ctx);
}

// h1479 L3 hardening: in snapshot mode (cparams.n_rs_seq > 0 on an
// architecture that supports rollback but is not in the rs_replay list, e.g.
// NEMOTRON_H/H_MOE or LFM2/LFM3 with d_conv 4) build_rs returns a view of the
// GET_ROWS gather temp (llama-graph.cpp:4284-4286, :4382). That temp is dense
// and device-resident but dead after the CONCAT node and reused by the
// allocator, so the update kernel's state write must not be admitted there:
// the state view's root must be the persistent leaf cache tensor
// (GGML_OP_NONE). The same graph on the leaf cache row is still admitted. The
// old CONCAT/store/conv bodies always run (nothing is folded).
TEST(knobs, h1479_conv_update_snapshot_gather_state_refused) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 160 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::conv_update_concat_form;
    using ggml::gaudi::conv_update_root;
    using ggml::gaudi::conv_update_ssm_conv_form;
    using ggml::gaudi::conv_update_state_cpy_form;

    const int64_t ch    = 16;
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);

    // --- snapshot mode: the state view is a view of the GET_ROWS gather temp
    ggml_tensor * idx      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * gathered = ggml_get_rows(ctx, cache, idx);  // {3*ch, 1} f32
    ggml_tensor * row_tmp  = ggml_view_2d(ctx, gathered, 3 * ch, 1, gathered->nb[1], 0);
    ggml_tensor * st_tmp   = ggml_reshape_3d(ctx, row_tmp, 3, ch, 1);
    ASSERT_EQ(conv_update_root(st_tmp), gathered);
    ASSERT_EQ(conv_update_root(st_tmp)->op, GGML_OP_GET_ROWS);
    ggml_tensor * x1    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr1   = ggml_transpose(ctx, x1);
    ggml_tensor * cat1  = ggml_concat(ctx, st_tmp, tr1, 0);
    ggml_tensor * w1    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * dst1  = ggml_ssm_conv(ctx, cat1, w1);
    ggml_tensor * last1 = ggml_view_3d(ctx, cat1, 3, ch, 1, cat1->nb[1], cat1->nb[2],
                                       ggml_row_size(cat1->type, 1));
    ggml_tensor * cell1 = ggml_view_2d(ctx, cache, 3 * ch, 1, cache->nb[1], 0);
    ggml_tensor * cpy1  = ggml_cpy(ctx, last1, cell1);

    EXPECT_FALSE(conv_update_concat_form(cat1))
        << "a GET_ROWS gather temp state view (snapshot mode) must not be admitted";
    EXPECT_FALSE(conv_update_ssm_conv_form(dst1))
        << "the update kernel must not write its state into the gather temp";
    EXPECT_FALSE(conv_update_state_cpy_form(cpy1));

    // --- control: the same decode graph on the leaf cache row is admitted
    ggml_tensor * st_leaf = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ASSERT_EQ(conv_update_root(st_leaf)->op, GGML_OP_NONE);
    ggml_tensor * x2    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr2   = ggml_transpose(ctx, x2);
    ggml_tensor * cat2  = ggml_concat(ctx, st_leaf, tr2, 0);
    ggml_tensor * w2    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * dst2  = ggml_ssm_conv(ctx, cat2, w2);
    ggml_tensor * last2 = ggml_view_3d(ctx, cat2, 3, ch, 1, cat2->nb[1], cat2->nb[2],
                                       ggml_row_size(cat2->type, 1));
    ggml_tensor * cell2 = ggml_view_2d(ctx, cache, 3 * ch, 1, cache->nb[1], 0);
    ggml_tensor * cpy2  = ggml_cpy(ctx, last2, cell2);

    EXPECT_TRUE(conv_update_concat_form(cat2)) << "the leaf cache row is the admitted state";
    EXPECT_TRUE(conv_update_ssm_conv_form(dst2));
    EXPECT_TRUE(conv_update_state_cpy_form(cpy2));

    // the old bodies still run in both graphs (nothing is folded in dispatch)
    EXPECT_EQ(h1479_dispatch_fold_violation(), std::string());

    ggml_free(ctx);
}

// h1485: GGML_GAUDI_CONV_SILU is a strict opt-in (default OFF): OFF for unset,
// empty and exactly "0"; ON for any other non-empty value. Read once in
// backend_knobs; the claim and the UNARY SILU dispatch read the cached getter.
TEST(knobs, h1485_conv_silu_knob_strict_opt_in_default_off) {
    using ggml::gaudi::backend_knobs;
    const char * name = "GGML_GAUDI_CONV_SILU";
    const char * orig = std::getenv(name);
    const std::string saved = orig != nullptr ? orig : "";

    env_writer::unsetenv(name);
    EXPECT_FALSE(backend_knobs::instance().conv_silu()) << "unset defaults OFF";
    env_writer::setenv(name, "", 1);
    EXPECT_FALSE(backend_knobs::instance().conv_silu()) << "empty is OFF";
    env_writer::setenv(name, "0", 1);
    EXPECT_FALSE(backend_knobs::instance().conv_silu()) << "exactly \"0\" is OFF";
    for (const char * v : { "1", "on", "yes", "00" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_TRUE(backend_knobs::instance().conv_silu()) << "\"" << v << "\"";
    }
    env_writer::unsetenv(name);
    EXPECT_FALSE(backend_knobs::instance().conv_silu()) << "restored unset";
    if (orig != nullptr) {
        env_writer::setenv(name, saved.c_str(), 1);
    }

    // the knob table reads it once (strict_on) and the claim/dispatch call
    // sites read the cached getter, never the environment
    const std::string knobs_code = strip_cc_comments(
        read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-backend-knobs.h"));
    EXPECT_NE(knobs_code.find("conv_silu_           = strict_on(\"GGML_GAUDI_CONV_SILU\")"), std::string::npos)
        << "the knob is read once in backend_knobs";
    EXPECT_NE(knobs_code.find("bool conv_silu() const"), std::string::npos) << "the knob getter exists";
    const std::string backend = strip_cc_comments(
        read_file(std::string(GAUDI_SOURCE_DIR) + "/ggml-gaudi.cpp"));
    EXPECT_NE(backend.find("kb.conv_silu()"), std::string::npos) << "the claim reads the cached getter";
    EXPECT_NE(backend.find("conv_update_silu_form(op)"), std::string::npos) << "the claim predicate is wired";
    EXPECT_EQ(backend.find("knob_getenv(\"GGML_GAUDI_CONV_SILU\")"), std::string::npos)
        << "ggml-gaudi.cpp must not read the knob directly";
    const std::string ops = strip_cc_comments(read_file(std::string(GAUDI_SOURCE_DIR) + "/gaudi-ops.cpp"));
    EXPECT_NE(ops.find("backend_knobs::instance().conv_silu()"), std::string::npos)
        << "the UNARY SILU dispatch reads the cached getter";
    EXPECT_NE(ops.find("\"ggml_silu_exact_f32\""), std::string::npos) << "the exact body is dispatched by name";
    EXPECT_EQ(ops.find("knob_getenv(\"GGML_GAUDI_CONV_SILU\")"), std::string::npos)
        << "gaudi-ops.cpp must not read the knob directly";
}

// h1485: the narrow conv-output SILU claim predicate
// (gaudi-conv-update-claims.h conv_update_silu_form) against the delta tower
// decode graph metadata: admitted ONLY for the f32 SILU over the 27B
// conv-update decode SSM_CONV output row {10240,1,1,1}; refused for prefill,
// other channel counts, leaf/non-conv SILU, the other unaries, and a
// non-conv-update SSM_CONV form. Never a blanket SILU.
TEST(knobs, h1485_conv_silu_form_predicate_narrow_decode_conv_only) {
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 128 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    using ggml::gaudi::conv_update_silu_form;

    const int64_t ch    = 10240;  // 27B conv_channels: 6144 + 2*16*128
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * conv  = ggml_ssm_conv(ctx, cat, w);
    ggml_tensor * silu  = ggml_silu(ctx, conv);

    // unallocated planning pass: admitted on the decode form
    EXPECT_TRUE(conv_update_silu_form(silu)) << "27B decode conv-output SILU admitted";
    EXPECT_FALSE(conv_update_silu_form(conv)) << "not a UNARY";
    EXPECT_FALSE(conv_update_silu_form(nullptr));

    // the other unaries on the same conv output are not this claim
    EXPECT_FALSE(conv_update_silu_form(ggml_sigmoid(ctx, conv)));
    EXPECT_FALSE(conv_update_silu_form(ggml_softplus(ctx, conv)));

    // prefill conv: two tokens -> the SSM_CONV form is refused
    ggml_tensor * x2    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 2);
    ggml_tensor * tr2   = ggml_transpose(ctx, x2);
    ggml_tensor * cat2  = ggml_concat(ctx, st, tr2, 0);
    ggml_tensor * conv2 = ggml_ssm_conv(ctx, cat2, w);
    ggml_tensor * silu2 = ggml_silu(ctx, conv2);
    EXPECT_FALSE(conv_update_silu_form(silu2)) << "prefill conv-output SILU refused";

    // wrong channel count (164 ch) is not the 27B conv-output row
    const int64_t ch16   = 16;
    ggml_tensor * cache16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch16, 1);
    ggml_tensor * st16    = ggml_reshape_3d(ctx, cache16, 3, ch16, 1);
    ggml_tensor * x16     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch16, 1);
    ggml_tensor * cat16   = ggml_concat(ctx, st16, ggml_transpose(ctx, x16), 0);
    ggml_tensor * conv16  = ggml_ssm_conv(ctx, cat16, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch16));
    EXPECT_FALSE(conv_update_silu_form(ggml_silu(ctx, conv16))) << "channel count != 10240 refused";

    // wrong tap count: the conv output is not the conv-update SSM_CONV form
    ggml_tensor * w3    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, ch);
    ggml_tensor * conv3 = ggml_ssm_conv(ctx, cat, w3);
    EXPECT_FALSE(conv_update_silu_form(ggml_silu(ctx, conv3))) << "d_conv != 4 refused";

    // the same {10240} SILU shape over a LEAF / non-conv producer is refused:
    // the 1B / FFN silu shapes are never caught by this claim
    ggml_tensor * leaf     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ch);
    ggml_tensor * leaf_silu = ggml_silu(ctx, leaf);
    EXPECT_FALSE(conv_update_silu_form(leaf_silu)) << "leaf {10240} SILU refused";
    ggml_tensor * sum_silu = ggml_silu(ctx, ggml_add(ctx, leaf, leaf));
    EXPECT_FALSE(conv_update_silu_form(sum_silu)) << "ADD {10240} SILU refused";
    ggml_tensor * ffn_silu = ggml_silu(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096));
    EXPECT_FALSE(conv_update_silu_form(ffn_silu)) << "FFN-width SILU refused";

    // non-f32 SILU refused
    ggml_tensor * f16_silu = ggml_silu(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ch, 1));
    EXPECT_FALSE(conv_update_silu_form(f16_silu)) << "non-f32 SILU refused";

    ggml_free(ctx);
}
