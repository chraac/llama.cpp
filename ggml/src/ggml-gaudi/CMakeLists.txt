set(TARGET_NAME ggml-gaudi)

# gaudi-cb.cpp / gaudi-hlthunk-session.cpp include the vendored gaudi2 uapi
# packet header, whose zero-length trailing arrays GCC accepts but MSVC
# rejects — build them only on GNU-ish toolchains (the backend otherwise
# compiles anywhere; MSVC falls back to the stub-only copy helpers)
set(GAUDI_CB_SRC)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    list(APPEND GAUDI_CB_SRC gaudi-cb.cpp gaudi-hlthunk-session.cpp gaudi-sched-arc.cpp gaudi-completion.cpp
        gaudi-scal-stream.cpp gaudi-scal-init.cpp gaudi-scal-sync.cpp gaudi-kernel-loader.cpp gaudi-launch-hlthunk.cpp
        gaudi-scal-tpc-pass.cpp)
endif()

ggml_add_backend_library(${TARGET_NAME}
    ggml-gaudi.cpp
    gaudi-ops.cpp
    gaudi-repack.cpp
    gaudi-ops.h
    gaudi-kxn-strip.h  # h1392: KxN strip decomposition + guard order
    gaudi-repack.h
    gaudi-f16-copy.cpp
    gaudi-f16-copy.h
    gaudi-fp8.cpp
    gaudi-fp8.h
    gaudi-q8-kernel-name.h
    gaudi-launch.h
    gaudi-shared-launcher.h  # Design S: per-device shared launcher slot
    gaudi-quant-cache.h
    gaudi-host-map.h
    gaudi-host-map.cpp
    # h700: the per-fd scal operand shim. Compiled on every toolchain; the
    # non-GNU branch is a link-only stub (seam always off) so ggml-gaudi.cpp's
    # call sites resolve on the CI stub build too.
    gaudi-scal-iface.h
    gaudi-scal-operands.h
    gaudi-scal-operands.cpp
    gaudi-launch-mock.cpp
    gaudi-kernel-loader.h
    ${GAUDI_CB_SRC}
    gaudi-tpc-elf.h
    gaudi-tpc-elf.cpp
    gaudi-ecb-list.h
    gaudi-ecb-list.cpp
    gaudi-env.h  # h1327: the environment as a std::unordered_map (knob_getenv)
    gaudi-hlthunk-shim.cpp
    gaudi-hlthunk-shim.h
    gaudi-hlthunk-session.h
    gaudi-sched-arc.h
    gaudi-scal-stream.h
    gaudi-scal-tpc-pass.h
    gaudi-scal-pass-knobs.h
    gaudi-pass-queue.h  # the pending-pass bookkeeping (GGML_GAUDI_SCAL_PASS_QUEUE)
    gaudi-ops-knobs.h  # h1327: the dispatch knobs, read in the constructor
    gaudi-backend-knobs.h  # h1327: the backend's claim and route knobs
    gaudi-session-knobs.h  # h1327: the session, stream and launcher knobs
    gaudi-scal-init.h
    gaudi-scal-sync.h
    gaudi-completion.h
    gaudi-arc-cmds.h
    gaudi-qids.h
    ../../include/ggml-gaudi.h)

# h576: the vendored SynapseAI MME descriptor generator (vendor/mme/), from
# Intel_Gaudi3_Software (MIT). This is not one file: the h565 static archive
# links 55 object files out of 60 for a Gaudi2 `ab` descriptor. `ar t` shows
# 60 members / 58 basenames; the three `mme_descriptor_generator.cpp.o`
# members are the gaudi/, gaudi2/ and gaudi3/ generators, and all three
# namespaces are present in the h565 test binary, so all three are listed
# here (52 unique basenames = 55 objects — h565's "52 of 60" counted names).
#
# Compiled WITHOUT SWTOOLS_DEP, the tree's own logging-free configuration:
# mme/include/defs.h then makes every LOG_* macro a no-op, which removes the
# hl_logger/hl_gcfg link dependency entirely and touches nothing on the emit
# path. test-gaudi-mme-desc pins that claim: 24/24 h556 goldens, diff_bytes 0,
# both engines. (The oracle's SWTOOLS_DEP=1 build was checked against this
# one first: 24/24 byte-identical.)
#
# GNU/Clang only: the sources are Linux host code (the logger header pulls
# <unistd.h>/<execinfo.h>); an MSVC build simply does not carry the emitter.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(GAUDI_MME_VENDOR   ${CMAKE_CURRENT_SOURCE_DIR}/vendor/mme)
    set(GAUDI_MME_SRC_DIR  ${GAUDI_MME_VENDOR}/mme/src)
    set(GAUDI_MME_SRCS
        ${GAUDI_MME_SRC_DIR}/gaudi/gaudi_geo_attr.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/gaudi_linear_ranges.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/gaudi_mme_hal_reader.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/mme_agu_stat.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/mme_descriptor_generator_conv.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/new_descriptor_generator/agu_config_bgemm.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/new_descriptor_generator/agu_config_conv.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/new_descriptor_generator/dedw_unroll.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/new_descriptor_generator/mme_descriptor_generator.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi/new_descriptor_generator/mme_descriptor_generator_common.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/agu_iterator.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/gaudi2_agu_config.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/gaudi2_geo_attr.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/gaudi2_linear_ranges.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/gaudi2_mme_hal_reader.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/gaudi2_mme_signal_info.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/gaudi2_sbreuse.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/gaudi2_utils.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/mme_agu_simulator.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi2/mme_descriptor_generator.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi3/gaudi3_agu_config.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi3/gaudi3_geo_attr.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi3/gaudi3_mme_hal_reader.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi3/gaudi3_mme_signal_info.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi3/gaudi3_sbreuse.cpp
        ${GAUDI_MME_SRC_DIR}/gaudi3/mme_descriptor_generator.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/access_pattern_factory.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/access_pattern_parallelism.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/aspect_factory.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/common_agu_config.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/common_geo_attr.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/common_linear_ranges.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/common_sbreuse.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/conv_sub_problems.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/descriptor_cache.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/memory_config.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/mme_assert.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/mme_brain.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/mme_common_utils.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/mme_descriptor_generator_base.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/mme_params_dumper.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/mme_signal_info.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/multipliers_generator.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/operand_access.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/print_utils.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/recipe.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/recipe_generator.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/recurring_misalignment_opt.cpp
        ${GAUDI_MME_SRC_DIR}/mme_common/spatial_dims_mapping.cpp
        ${GAUDI_MME_SRC_DIR}/utils/descriptor_dumper.cpp
        ${GAUDI_MME_SRC_DIR}/utils/gaudi2_desc_dumper.cpp
        ${GAUDI_MME_SRC_DIR}/utils/gaudi3_desc_dumper.cpp
        ${GAUDI_MME_SRC_DIR}/utils/gaudi_desc_dumper.cpp
        ${GAUDI_MME_SRC_DIR}/utils/iterators.cpp
        ${GAUDI_MME_SRC_DIR}/utils/logger.cpp)

    add_library(ggml-gaudi-mme-obj OBJECT ${GAUDI_MME_SRCS} gaudi-mme-desc.cpp)
    target_include_directories(ggml-gaudi-mme-obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR})
    # h596: the vendored closure is third-party source we do not edit. Marking
    # its include roots SYSTEM makes GCC/Clang suppress diagnostics that
    # originate IN those headers (~600 across the closure under
    # -Wall -Wextra -Wpedantic: anonymous structs, extra ';' after an in-class
    # definition, fallthrough, sign-compare, missing field initializers) while
    # gaudi-mme-desc.cpp above still keeps its own warnings.
    target_include_directories(ggml-gaudi-mme-obj SYSTEM PRIVATE
        ${GAUDI_MME_VENDOR}/mme
        ${GAUDI_MME_SRC_DIR}
        ${GAUDI_MME_VENDOR}/mme/include
        ${GAUDI_MME_SRC_DIR}/mme_common
        ${GAUDI_MME_VENDOR}/specs
        ${GAUDI_MME_VENDOR}/specs_external
        ${GAUDI_MME_VENDOR}/specs_h9
        ${GAUDI_MME_VENDOR}/3rd-parties
        ${GAUDI_MME_VENDOR}/3rd-parties/llvm
        ${GAUDI_MME_VENDOR}/3rd-parties/spdlog-1.10.0/include
        ${GAUDI_MME_VENDOR}/habanalabs/include/uapi)
    target_compile_features(ggml-gaudi-mme-obj PRIVATE cxx_std_17)
    # the vendor tree force-includes these on every TU (h565 flags.make); the
    # specs headers use uint32_t without including <cstdint> themselves
    target_compile_options(ggml-gaudi-mme-obj PRIVATE
        "SHELL:-include cstdint"
        "SHELL:-include ${GAUDI_MME_VENDOR}/mme/include/general_utils.h"
        # h596: general_utils.h is FORCE-included, so it is parsed before any
        # #pragma in gaudi-mme-desc.cpp and its 4 sign-compare warnings reach
        # this target. Target-level because the -include is target-level.
        "-Wno-sign-compare")
    # h596: the vendor .cpp bodies carry their own -Wall -Wextra noise (reorder,
    # unused variables, missing declarations, extra ';'). Silence those classes
    # for the VENDOR sources only -- gaudi-mme-desc.cpp is in this target too and
    # keeps its own warnings.
    set_source_files_properties(${GAUDI_MME_SRCS} PROPERTIES COMPILE_OPTIONS
        "-Wno-extra-semi;-Wno-reorder;-Wno-unused-variable;-Wno-unused-parameter;-Wno-missing-declarations;-Wno-missing-field-initializers;-Wno-implicit-fallthrough;-Wno-strict-aliasing;-Wno-cast-qual;-Wno-overflow;-Wno-type-limits;-Wno-deprecated-copy;-Wno-ignored-qualifiers;-Wno-sign-compare;-Wno-pedantic")
    set_target_properties(ggml-gaudi-mme-obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_sources(ggml-gaudi PRIVATE $<TARGET_OBJECTS:ggml-gaudi-mme-obj>)
endif()

if (GGML_GAUDI_PROFILING)
    target_compile_definitions(ggml-gaudi PRIVATE GGML_GAUDI_PROFILING=1)
endif()

# dl access goes through ggml-backend-dl (ggml target), so no dl link here.

# CI stand-in for libhlthunk (design-notes §6): one fake device over an mmap
# pool, loaded at runtime via GGML_GAUDI_FAKE. Placed next to the backend
# library so deployment globs (libggml*.so*) pick it up. GNU/Clang only since
# H3: it parses CBs with the vendored gaudi2 uapi packet header.
option(GGML_GAUDI_STUB "ggml-gaudi: build the hlthunk test stub library" ON)
if (GGML_GAUDI_STUB AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_library(ggml-gaudi-stub MODULE test_stubs/hlthunk_stub.cpp)
    target_compile_definitions(ggml-gaudi-stub PRIVATE GAUDI_HLTHUNK_STUB_BUILD)  # export the C ABI (consumers hide it)
    set_target_properties(ggml-gaudi-stub PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})  # beside libggml-gaudi, staged by the same globs
endif()

# Whole-model profiler (gaudi-prof.h). Compile-time on purpose: the spans sit
# on every op and every hlthunk call, and a profiling build should be a
# deliberate artifact rather than something a stray env var switches on in a
# production binary. A profiling build still selects at runtime
# (GGML_GAUDI_PROFILE / GGML_GAUDI_PERF_LOGGER); a plain build compiles every
# span to nothing.
option(GGML_GAUDI_PROFILING "ggml-gaudi: build the execution profiler (GGML_GAUDI_PROFILE/PERF_LOGGER)" OFF)

# Host-side gtests (H2): golden-byte tests for the gaudi-cb packet builder.
# Off by default so plain GGML_GAUDI builds and non-Linux hosts are untouched;
# enabled inside the builder container (-DGGML_GAUDI_TESTS=on).
option(GGML_GAUDI_TESTS "ggml-gaudi: host-side gtests (requires GTest)" OFF)
if (GGML_GAUDI_TESTS)
    find_package(GTest REQUIRED)
    add_executable(test-gaudi-cb tests/test-gaudi-cb.cpp gaudi-cb.cpp)
    target_include_directories(test-gaudi-cb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(test-gaudi-cb PRIVATE
        GAUDI_CB_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/cb_golden")
    target_link_libraries(test-gaudi-cb PRIVATE GTest::gtest_main)
    # run directly by the builder scripts (tests/ ctest wiring is for LLAMA_BUILD_TESTS)

    # H4 §27: golden bytes for the Gaudi2TpcDesc the launcher builds — the
    # diff target for GGML_GAUDI_DUMP_DESC / make_tensor changes. Header-only.
    add_executable(test-gaudi-tpc-desc tests/test-gaudi-tpc-desc.cpp)
    target_include_directories(test-gaudi-tpc-desc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test-gaudi-tpc-desc PRIVATE GTest::gtest_main)

    # Q1: the Q8_0 weight-layout contract, host-side only — links just the
    # permutation half of gaudi-repack.cpp (GAUDI_REPACK_HOST_ONLY compiles the
    # device cache out; no hlthunk, no session), so it needs no device.
    # h157: also hosts the pure q8 kernel-name seam guard (test-gaudi-q8-seam.cpp)
    # so the prefill-tile override rule fails the build if it regresses.
    # h440: and the D4 pair / packed-copy seam guards (test-gaudi-d4-seam.cpp).
    # h1253: and the Q4 blk128 knob retirement / gate-token guards
    # (test-gaudi-q4-knobs.cpp).
    # D6 soundness: the quant-cache snapshot/invalidation state machine
    # (test-gaudi-quant-cache.cpp).
    # h1369: the L10 pass-cache key fold, reference vs fast (test-gaudi-pass-fold.cpp).
    # h1372 C1: the fused closer's chunk/plan composition (test-gaudi-closer-plan.cpp).
    add_executable(test-gaudi-q8-repack tests/test-gaudi-q8-repack.cpp
        tests/test-gaudi-q8-seam.cpp tests/test-gaudi-d4-seam.cpp
        tests/test-gaudi-q4-knobs.cpp tests/test-gaudi-quant-cache.cpp
        tests/test-gaudi-pass-fold.cpp tests/test-gaudi-closer-plan.cpp gaudi-repack.cpp)
    target_include_directories(test-gaudi-q8-repack PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(test-gaudi-q8-repack PRIVATE GAUDI_REPACK_HOST_ONLY=1)
    target_link_libraries(test-gaudi-q8-repack PRIVATE GTest::gtest_main ggml)
    # The `ggml` target PUBLIC-links every backend, so this test also pulls in
    # libggml-gaudi.so, whose dl_load_library/dl_get_sym/dl_error stay undefined
    # by design (ggml-backend-dl.h: "exported so backend libraries ... can use
    # them instead of carrying private dlopen shims"). They are supposed to come
    # from libggml, and every other gaudi test reaches libggml through a real
    # symbol. This one is device-free and header-only against ggml, so
    # --as-needed drops the library that resolves them and the DSO references go
    # unresolved:
    #   /usr/bin/ld: bin/libggml-gaudi.so: undefined reference to `dl_error()'
    # Keep libggml on the link line instead of relying on symbol order.
    target_link_options(test-gaudi-q8-repack PRIVATE "LINKER:--no-as-needed")

    # H3: shim + stub integration for the CS/CB API — dlopens the staged stub
    # module through the shim's own load path ($GGML_GAUDI_FAKE), checks pfn
    # resolution, pinned struct layout, the submission journal, Tier-2 LIN_DMA
    # and malformed-CB rejection. Linux-only (procfs + mmap pool).
    if (UNIX)
        add_executable(test-gaudi-shim-cs tests/test-gaudi-shim-cs.cpp gaudi-hlthunk-shim.cpp)
        # shim.cpp pulls ggml-backend-dl.h / ggml-impl.h from ggml/src (private
        # headers the backend library target gets via ggml_add_backend_library)
        target_include_directories(test-gaudi-shim-cs PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-shim-cs PRIVATE GTest::gtest_main ggml ${CMAKE_DL_LIBS})
        add_dependencies(test-gaudi-shim-cs ggml-gaudi-stub)  # the test dlopens it

        # P1a: the host-VA registry (one mapping per buffer, views translate by
        # offset, unmap by base) against the stub's identity host map
        add_executable(test-gaudi-host-map tests/test-gaudi-host-map.cpp
            gaudi-host-map.cpp gaudi-hlthunk-shim.cpp)
        target_include_directories(test-gaudi-host-map PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-host-map PRIVATE GTest::gtest_main ggml ${CMAKE_DL_LIBS})
        add_dependencies(test-gaudi-host-map ggml-gaudi-stub)  # the test dlopens it

        # h1266: the GGML_GAUDI_* knob registry, host-side. Links the backend
        # (knob_getenv/knob_emit live in gaudi-ops.cpp) and scans the nine
        # routed sources for raw GGML_GAUDI_* getenv sites; a planted raw
        # getter must be flagged (the census bites). Card-free.
        add_executable(test-gaudi-knobs tests/test-gaudi-knobs.cpp
            tests/test-gaudi-kxn-strip.cpp tests/test-gaudi-fp8.cpp tests/test-gaudi-moe-id.cpp
            tests/test-gaudi-q8-xp-knobs.cpp)
        target_include_directories(test-gaudi-knobs PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_CURRENT_SOURCE_DIR}/../../include)  # h1392: ggml-backend-impl.h for the fake buffer types
        target_compile_definitions(test-gaudi-knobs PRIVATE
            GAUDI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(test-gaudi-knobs PRIVATE GTest::gtest_main ggml)
        # Same trap as test-gaudi-q8-repack above: libggml-gaudi.so's dl_*
        # references must stay resolved, so keep every library on the link line.
        target_link_options(test-gaudi-knobs PRIVATE "LINKER:--no-as-needed")
        add_test(NAME test-gaudi-knobs COMMAND test-gaudi-knobs)

        # h1443 (port of the h1431 candidate): the GGML_GAUDI_CLAIM_CONT claim
        # — supports_op knob gate and the bit-exact strided 2-D f32 copy on the
        # Qwen4 stream-mean shape. Runs on the CI stub + mock launcher
        # (GGML_GAUDI_FAKE + GGML_GAUDI_STUB_COMPUTE) card-free; skips when
        # neither a card nor the stub module is present.
        add_executable(test-gaudi-cont-claim tests/test-gaudi-cont-claim.cpp)
        target_include_directories(test-gaudi-cont-claim PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-cont-claim PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-cont-claim PRIVATE "LINKER:--no-as-needed")
        add_dependencies(test-gaudi-cont-claim ggml-gaudi-stub)
        add_test(NAME test-gaudi-cont-claim COMMAND test-gaudi-cont-claim)

        # GDN replay guard: GGML_OP_GATED_DELTA_NET supports_op must refuse
        # replay nodes (non-null src[6..9] = pend_k/pend_v/pend_gb/n_rep) and
        # keep claiming the non-replay decode form. Runs on the CI stub
        # (GGML_GAUDI_FAKE) card-free; skips when neither a card nor the stub
        # module is present.
        add_executable(test-gaudi-gdn-replay-guard tests/test-gaudi-gdn-replay-guard.cpp)
        target_include_directories(test-gaudi-gdn-replay-guard PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-gdn-replay-guard PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-gdn-replay-guard PRIVATE "LINKER:--no-as-needed")
        add_dependencies(test-gaudi-gdn-replay-guard ggml-gaudi-stub)
        add_test(NAME test-gaudi-gdn-replay-guard COMMAND test-gaudi-gdn-replay-guard)

        # Design S: one shared launcher per device. Host test for the slot
        # factory/mutex plus a two-context stub integration test (same launcher
        # pointer, one registered launcher, context A free leaves it alive and
        # registered). Custom main arms the CI stub env before the first
        # ggml_backend_gaudi_init; the exported accessors are resolved by dlsym
        # so the same binary FAILs cleanly against an unpatched libggml-gaudi.so.
        add_executable(test-gaudi-shared-launcher tests/test-gaudi-shared-launcher.cpp)
        target_include_directories(test-gaudi-shared-launcher PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-shared-launcher PRIVATE GTest::gtest ggml ${CMAKE_DL_LIBS} Threads::Threads)
        target_link_options(test-gaudi-shared-launcher PRIVATE "LINKER:--no-as-needed")
        add_dependencies(test-gaudi-shared-launcher ggml-gaudi-stub)
        add_test(NAME test-gaudi-shared-launcher COMMAND test-gaudi-shared-launcher)

        # h1265: the stage-probe body selector, host-side. The retired stage/
        # half arms must be refused and the live arms (shuf/bias/xdrow) must
        # still select; the predicate is the shared stage-probe-selector.h that
        # gaudi-bringup.cpp's rung_stage_probe() uses, so the test pins the REAL
        # selector. A planted selector that accepts the retired stage arm must
        # fail the case table. Header-only + card-free.
        add_executable(test-gaudi-stage-selector tests/test-gaudi-stage-selector.cpp)
        target_include_directories(test-gaudi-stage-selector PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_link_libraries(test-gaudi-stage-selector PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-stage-selector COMMAND test-gaudi-stage-selector)

        # H3 A5: the per-fd session (user-CB alloc/map, submit+wait, LIN_DMA
        # copies) exercised end-to-end against the stub journal; links the
        # shim too (the session calls the hlthunk_* wrappers)
        add_executable(test-gaudi-session tests/test-gaudi-session.cpp
            gaudi-hlthunk-session.cpp gaudi-cb.cpp gaudi-sched-arc.cpp gaudi-completion.cpp
            gaudi-scal-sync.cpp gaudi-scal-init.cpp gaudi-hlthunk-shim.cpp)
        target_include_directories(test-gaudi-session PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-session PRIVATE GTest::gtest_main ggml ${CMAKE_DL_LIBS})
        add_dependencies(test-gaudi-session ggml-gaudi-stub)

        # H3 rung-1 v2: the sched-ARC dispatch envelope — golden bytes (qid 20
        # and qid 0 vectors), queue→cpu/group tables; header + qids only
        add_executable(test-gaudi-arc-cmds tests/test-gaudi-arc-cmds.cpp)
        target_include_directories(test-gaudi-arc-cmds PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(test-gaudi-arc-cmds PRIVATE GTest::gtest_main)

        # H3 rung-1 v3: scal-ccb ECB lists + dispatch program — golden bytes
        # for LIST_SIZE/STATIC_DESC_V2/NOP, the minimal list pair and the
        # UPDATE_RECIPE_BASE_V2 + DISPATCH_COMPUTE_ECB_LIST_V3 ring program
        add_executable(test-gaudi-ecb-list tests/test-gaudi-ecb-list.cpp gaudi-ecb-list.cpp)
        target_include_directories(test-gaudi-ecb-list PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(test-gaudi-ecb-list PRIVATE GTest::gtest_main)

        # h576: the vendored emitter behind gaudi-mme-desc.{h,cpp} vs the 24
        # h556 goldens (both engines). Links the same object files the backend
        # carries, so a TU missing from the list fails here, not at h577.
        if (TARGET ggml-gaudi-mme-obj)
            add_executable(test-gaudi-mme-desc tests/test-gaudi-mme-desc.cpp
                $<TARGET_OBJECTS:ggml-gaudi-mme-obj>)
            target_include_directories(test-gaudi-mme-desc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
            target_link_libraries(test-gaudi-mme-desc PRIVATE GTest::gtest_main)
        endif()

        # h1455: the dense MME claim's command-block residency core, device-free.
        # Drives the real table with a fake allocate/upload sink and the real
        # plan/bind/build path: asserts upload counts and exact bytes, the cap
        # and failure fallbacks, token validation and the L10 replay rules.
        if (TARGET ggml-gaudi-mme-obj)
            add_executable(test-gaudi-mme-resident tests/test-gaudi-mme-resident.cpp
                $<TARGET_OBJECTS:ggml-gaudi-mme-obj>)
            target_include_directories(test-gaudi-mme-resident PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${CMAKE_CURRENT_SOURCE_DIR}/..)
            target_link_libraries(test-gaudi-mme-resident PRIVATE GTest::gtest_main)
            add_test(NAME test-gaudi-mme-resident COMMAND test-gaudi-mme-resident)
        endif()

        # h1363: the host half of the resident f16 copy. Compiles
        # gaudi-f16-copy.cpp with GAUDI_F16_COPY_HOST_ONLY (no device upload /
        # repack deps) and checks every element of the [N][K] K-contiguous plane
        # bit-exact against ggml's CPU dequant + ggml_fp32_to_fp16.
        add_executable(test-gaudi-f16-copy tests/test-gaudi-f16-copy.cpp
            gaudi-f16-copy.cpp)
        target_include_directories(test-gaudi-f16-copy PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_definitions(test-gaudi-f16-copy PRIVATE
            GAUDI_F16_COPY_HOST_ONLY=1)
        target_link_libraries(test-gaudi-f16-copy PRIVATE GTest::gtest_main ggml-base)
        add_test(NAME test-gaudi-f16-copy COMMAND test-gaudi-f16-copy)

        # h741: the SHIPPED MUL_MAT seam (mme_mul_mat_claim) on a model-free
        # carrier at the two MME axes (512x17408x5120 N, 512x5120x17408 K).
        # Drives ggml_backend_graph_compute directly to bypass supports_op,
        # which rejects F16-weight prefill MUL_MAT at these axes. Links the
        # shipped backend like test-gaudi-q8-repack (PUBLIC-linked through
        # ggml); --no-as-needed keeps libggml-gaudi.so on the link line.
        add_executable(test-gaudi-mulmat-shipped tests/test-gaudi-mulmat-shipped.cpp)
        target_include_directories(test-gaudi-mulmat-shipped PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-mulmat-shipped PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-mulmat-shipped PRIVATE "LINKER:--no-as-needed")

        # h1417: model-free exercise of the hoisted F8 MoE MUL_MAT_ID path
        # (GGML_GAUDI_FP8_MOE_HOIST): the shipped backend on an F8_E4M3
        # MUL_MAT_ID fixture, 40-iteration bit-exact check; skips without a card.
        # Links the shipped backend only (a gaudi-bringup rung cannot drive it:
        # bringup's own launcher/shim copies crash ggml_backend_gaudi_init).
        add_executable(test-gaudi-fp8-moe-hoist tests/test-gaudi-fp8-moe-hoist.cpp)
        target_include_directories(test-gaudi-fp8-moe-hoist PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-fp8-moe-hoist PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-fp8-moe-hoist PRIVATE "LINKER:--no-as-needed")

        # h1418: model-free exercise of the padded-destination SET_ROWS
        # (GGML_GAUDI_SET_ROWS_STRIDED): the shipped backend writes the second
        # half of a 256-element f16 row and the whole cache is compared with the
        # CPU reference; skips without a card. Links the shipped backend only.
        add_executable(test-gaudi-set-rows-strided tests/test-gaudi-set-rows-strided.cpp)
        target_include_directories(test-gaudi-set-rows-strided PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-set-rows-strided PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-set-rows-strided PRIVATE "LINKER:--no-as-needed")

        # h1422: model-free card cells for the BF16 decode GEMV body family
        # (GGML_GAUDI_BF16_GEMV_BODY + GGML_GAUDI_TPC_PARTS read once per
        # process; one arm per invocation, 7 shapes x 20 timed reps + CPU
        # reference exactness + the kernel-load line proof). Skips without a
        # card. Links the shipped backend only.
        add_executable(test-gaudi-bf16-gemv-bodies tests/test-gaudi-bf16-gemv-bodies.cpp)
        target_include_directories(test-gaudi-bf16-gemv-bodies PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-bf16-gemv-bodies PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-bf16-gemv-bodies PRIVATE "LINKER:--no-as-needed")

        # Step 2: model-free cells for the rows-per-item f32 / f16 / f16a
        # decode GEMV bodies (GGML_GAUDI_CELL_FAMILY + the family's body knob).
        add_executable(test-gaudi-gemv-rows tests/test-gaudi-gemv-rows.cpp)
        target_include_directories(test-gaudi-gemv-rows PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-gemv-rows PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-gemv-rows PRIVATE "LINKER:--no-as-needed")

        # h1423: model-free card cells for the Flash Attention accumulator pair
        # (GGML_GAUDI_FA_KERNEL selects chains2 vs chains2_accx2; one binary
        # times both; skips without a card). Links the shipped backend only.
        add_executable(test-gaudi-fa-accx2 tests/test-gaudi-fa-accx2.cpp)
        target_include_directories(test-gaudi-fa-accx2 PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-fa-accx2 PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-fa-accx2 PRIVATE "LINKER:--no-as-needed")

        # h1441: host twins for the three new bodies. Compiles the KERNEL
        # sources themselves with the TPC intrinsics swapped for scalar
        # 64-lane loops (tests/h1441-host-twin-shim.h) under -ffp-contract=off
        # (IEEE RNE, one rounding per op) and compares bitwise with the
        # ggml-cpu arithmetic over random and special inputs at the deployed
        # shapes. Host-only: no card, no backend, no ggml.
        add_executable(test-gaudi-h1441-twin tests/test-gaudi-h1441-twin.cpp)
        target_include_directories(test-gaudi-h1441-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-h1441-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-h1441-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-h1441-twin COMMAND test-gaudi-h1441-twin)

        # h1451 Stage A: host twins for the three exact router bodies
        # (clamp/div/sum_rows_f32_exact_gaudi2.c), compiled from the kernel
        # sources under the h1441 scalar shim with -ffp-contract=off and
        # swept bitwise against the transcribed ggml-cpu references.
        # Host-only: no card, no backend, no ggml. H1451_FULL_SWEEP=1 runs the
        # exhaustive 2^32 CLAMP and DIV sweeps; the default is a quick smoke.
        add_executable(test-gaudi-router-exact-twin tests/test-gaudi-router-exact-twin.cpp)
        target_include_directories(test-gaudi-router-exact-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-router-exact-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-router-exact-twin PRIVATE GTest::gtest_main Threads::Threads)
        add_test(NAME test-gaudi-router-exact-twin COMMAND test-gaudi-router-exact-twin)

        # h1451 Stage B: host twin for the fused router body
        # (kernels/router_norm_f32_exact_gaudi2.c), compiled from the kernel
        # source under the h1441 scalar shim with -ffp-contract=off and
        # compared bitwise against the composition of the three CPU contracts
        # (sequential binary64 sum -> clamp -> divide). Host-only: no card, no
        # backend, no ggml. H1451_FULL_SWEEP=1 widens the adversarial sweeps.
        add_executable(test-gaudi-router-fused-twin tests/test-gaudi-router-fused-twin.cpp)
        target_include_directories(test-gaudi-router-fused-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-router-fused-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-router-fused-twin PRIVATE GTest::gtest_main Threads::Threads)
        add_test(NAME test-gaudi-router-fused-twin COMMAND test-gaudi-router-fused-twin)

        # h1451 Stage B: chain-recognition tests on synthetic ggml graphs,
        # through the SHIPPED backend on the CI stub + mock launcher
        # (GGML_GAUDI_FAKE; same harness as test-gaudi-cont-claim): the chain
        # is one fused launch with SUM_ROWS / CLAMP skipped, a second consumer
        # on an intermediate falls back to the three exact kernels, isolated
        # ops keep their own kernels, and the pass fold's node selection agrees
        # with the dispatch. Skips when neither a card nor the stub module is
        # present.
        add_executable(test-gaudi-router-chain tests/test-gaudi-router-chain.cpp)
        target_include_directories(test-gaudi-router-chain PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-router-chain PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-router-chain PRIVATE "LINKER:--no-as-needed")
        add_dependencies(test-gaudi-router-chain ggml-gaudi-stub)
        add_test(NAME test-gaudi-router-chain COMMAND test-gaudi-router-chain)

        # h1443: host twin for the MoE dim0-broadcast MUL body. Reuses the h1441
        # host shim (tests/h1441-host-twin-shim.h); host-only, no card.
        add_executable(test-gaudi-h1443-twin tests/test-gaudi-h1443-twin.cpp)
        target_include_directories(test-gaudi-h1443-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-h1443-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-h1443-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-h1443-twin COMMAND test-gaudi-h1443-twin)

        # h1443: card cell for the dim0-broadcast MUL (GGML_GAUDI_CLAIM_MUL_DIM0;
        # kernels/mul_f32_dim0_bcast_gaudi2.c). Links the shipped backend only,
        # asserts exactness + a determinism 8/8 loop, SKIPs without a card.
        add_executable(test-gaudi-mul-dim0 tests/test-gaudi-mul-dim0.cpp)
        target_include_directories(test-gaudi-mul-dim0 PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_options(test-gaudi-mul-dim0 PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-mul-dim0 PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-mul-dim0 PRIVATE "LINKER:--no-as-needed")

        # h1443: host twin for the SHIPPED CONCAT body (the copy kernel the
        # narrow GGML_GAUDI_CLAIM_CONCAT_DECODE dispatch reuses). Compiles
        # kernels/concat_f32_gaudi2.c with the h1441 scalar shim and checks the
        # bitwise copy at the Qwen4 decode forms (conv-state/PLE prepend with
        # the transposed single-token view; indexer packed row). Host-only.
        add_executable(test-gaudi-concat-twin tests/test-gaudi-concat-twin.cpp)
        target_include_directories(test-gaudi-concat-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-concat-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-concat-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-concat-twin COMMAND test-gaudi-concat-twin)

        # h1479 L3: host twin for the decode conv-update body
        # (kernels/ssm_conv_update_f32_gaudi2.c, derived from GaudiRT's
        # causal_conv1d_update). Compiles the kernel source under the h1441
        # scalar shim with -ffp-contract=off and checks the device form against
        # the host conv + state shift on the 27B's conv shapes (channels 10240,
        # d_conv 4, state 3) and tail shapes, within the shipped conv body's
        # twin tolerance (1e-6*|want| + 1e-5). Host-only: no card, no backend.
        add_executable(test-gaudi-ssm-conv-update-twin tests/test-gaudi-ssm-conv-update-twin.cpp)
        target_include_directories(test-gaudi-ssm-conv-update-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-ssm-conv-update-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-ssm-conv-update-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-ssm-conv-update-twin COMMAND test-gaudi-ssm-conv-update-twin)

        # h1484 Lane C: host twin for the default GDN recurrence body
        # (kernels/gated_delta_net_f32_gaudi2.c) after its per-row v scalar
        # loads became one 64-lane tensor load + v_broadcast_element_f32.
        # Compiles the new body and the pre-h1484 snapshot
        # tests/h1484-gdn-scalar-ref.inc under the h1441 shim with
        # -ffp-contract=off; every attn / state float must be bitwise equal on
        # the 27B head shapes, 64-wide, padded rows and multi-token, and the
        # new arm must match an independent double reference. Host-only.
        add_executable(test-gaudi-gdn-vplane-twin tests/test-gaudi-gdn-vplane-twin.cpp)
        target_include_directories(test-gaudi-gdn-vplane-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-gdn-vplane-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-gdn-vplane-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-gdn-vplane-twin COMMAND test-gaudi-gdn-vplane-twin)

        # h1450 item 3: host twin for the MoE slot gather — the index-builder
        # contract + the shipped GET_ROWS body (kernels/get_rows_f32_gaudi2.c)
        # and kernels/moe_slot_gather_gaudi2.c over a synthetic expert plane
        # viewed as f32 {K/4, n_expert*N}. Host-only.
        add_executable(test-gaudi-moe-slot-twin tests/test-gaudi-moe-slot-twin.cpp)
        target_include_directories(test-gaudi-moe-slot-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-moe-slot-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-moe-slot-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-moe-slot-twin COMMAND test-gaudi-moe-slot-twin)

        # h1450 route C: host twin for the fused device-routed MoE decode GEMV
        # (kernels/moe_f8_slot_gemv_gaudi2.c) against the shipped dense F8 GEMV
        # body per slice, at the real MoE shapes with 8 slots. Host-only.
        add_executable(test-gaudi-moe-f8-slot-twin tests/test-gaudi-moe-f8-slot-twin.cpp)
        target_include_directories(test-gaudi-moe-f8-slot-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-moe-f8-slot-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-moe-f8-slot-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-moe-f8-slot-twin COMMAND test-gaudi-moe-f8-slot-twin)

        # h1450 route C K-contiguous alternative: host twin for the body that
        # reads the existing MME expert plane [n_as][N][K] (K contiguous) with
        # one item per (slot, row) (kernels/moe_f8_slot_gemv_kc_gaudi2.c).
        # Correctness against the plain f32 reference in the kernel's own
        # operation order at both real shapes, plus the numeric difference
        # against the N-fastest body. Host-only.
        add_executable(test-gaudi-moe-f8-slot-twin-kc tests/test-gaudi-moe-f8-slot-twin-kc.cpp)
        target_include_directories(test-gaudi-moe-f8-slot-twin-kc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-moe-f8-slot-twin-kc PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-moe-f8-slot-twin-kc PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-moe-f8-slot-twin-kc COMMAND test-gaudi-moe-f8-slot-twin-kc)

        # h1462: host twin for the Q8_0 packed-activation-plane pair
        # (GGML_GAUDI_Q8_XP): the pack producer + xp GEMV against the shipped
        # quantizer + `_c` GEMV, compiling all four real kernel sources under
        # the h1441 scalar shim, bitwise at two accepted shapes and one shape
        # the dispatch predicate refuses. Host-only.
        add_executable(test-gaudi-q8-xp-twin tests/test-gaudi-q8-xp-twin.cpp)
        target_include_directories(test-gaudi-q8-xp-twin PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_options(test-gaudi-q8-xp-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-q8-xp-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-q8-xp-twin COMMAND test-gaudi-q8-xp-twin)

        # h1458 Q4_0 device-routed MoE slot body: host twin compiling the new
        # slot kernel AND the shipped dense Q4_0 zp body under the h1441 scalar
        # shim, comparing them bit for bit at both MoE shapes with adjacent,
        # spread, duplicate, -1 and out-of-range ids. Host-only.
        add_executable(test-gaudi-moe-q4-slot-twin tests/test-gaudi-moe-q4-slot-twin.cpp)
        target_include_directories(test-gaudi-moe-q4-slot-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-moe-q4-slot-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-moe-q4-slot-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-moe-q4-slot-twin COMMAND test-gaudi-moe-q4-slot-twin)

        # h1458 Q8_0 sibling of the device-routed MoE slot body: host twin
        # compiling the new Q8_0 slot kernel AND the shipped dense Q8_0 C body
        # (gemv_q8_0_lanes_c) under the h1441 scalar shim, comparing them bit
        # for bit at both MoE shapes with adjacent, spread, duplicate, -1 and
        # out-of-range ids. Host-only.
        add_executable(test-gaudi-moe-q8-slot-twin tests/test-gaudi-moe-q8-slot-twin.cpp)
        target_include_directories(test-gaudi-moe-q8-slot-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-moe-q8-slot-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-moe-q8-slot-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-moe-q8-slot-twin COMMAND test-gaudi-moe-q8-slot-twin)

        # h1450 route C K-contiguous alternative: the model-free card cell at
        # the MoE decode slice shapes (8 slices in one launch, one token).
        # Direct launcher dispatch; skips/fails without a card. Staged for the
        # card host by the builder wrapper (test-gaudi-moe-f8-slot-kc-card).
        add_executable(test-gaudi-moe-f8-slot-kc-card tests/test-gaudi-moe-f8-slot-kc-card.cpp)
        target_include_directories(test-gaudi-moe-f8-slot-kc-card PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-moe-f8-slot-kc-card PRIVATE ggml ${CMAKE_DL_LIBS})
        target_link_options(test-gaudi-moe-f8-slot-kc-card PRIVATE "LINKER:--no-as-needed")

        # h1458 Q4_0 device-routed MoE slot path: model-free card cell comparing
        # the slot body against the shipped dense gemv_q4_0_zp body on the same
        # packed arena at both MoE decode shapes with adjacent/spread/duplicate/
        # -1/out-of-range ids; skips cleanly with no device. Staged by the
        # builder wrapper's conditional-copy block.
        add_executable(test-gaudi-moe-q4-slot-card tests/test-gaudi-moe-q4-slot-card.cpp)
        target_include_directories(test-gaudi-moe-q4-slot-card PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-moe-q4-slot-card PRIVATE ggml ${CMAKE_DL_LIBS})
        target_link_options(test-gaudi-moe-q4-slot-card PRIVATE "LINKER:--no-as-needed")

        # h1458 Q8_0 sibling of the model-free card cell: compares the Q8_0
        # slot body (ggml_moe_q8_0_slot_gemv_kc) against the shipped dense
        # gemv_q8_0_lanes_c on the same packed arena at both MoE decode shapes
        # with adjacent/spread/duplicate/-1/out-of-range ids; names the loaded
        # kernels and skips cleanly with no device.
        add_executable(test-gaudi-moe-q8-slot-card tests/test-gaudi-moe-q8-slot-card.cpp)
        target_include_directories(test-gaudi-moe-q8-slot-card PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-moe-q8-slot-card PRIVATE ggml ${CMAKE_DL_LIBS})
        target_link_options(test-gaudi-moe-q8-slot-card PRIVATE "LINKER:--no-as-needed")

        # h1462 Item 2: model-free card cell for the Q8_0 packed-activation-
        # plane pair (GGML_GAUDI_Q8_XP): shipped quantize_q8_1 + lanes_c
        # against pack_xp + lanes_xp on the production descriptors at the 1B
        # and 27B covered shapes (and the 2048x8192 cross-check), bitwise
        # outputs + x_q/x_d bytes, median chain wall per chain and the
        # falsifier inputs; names the loaded kernels and skips cleanly with
        # no device.
        add_executable(test-gaudi-q8-xp-card tests/test-gaudi-q8-xp-card.cpp)
        target_include_directories(test-gaudi-q8-xp-card PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-q8-xp-card PRIVATE ggml ${CMAKE_DL_LIBS})
        target_link_options(test-gaudi-q8-xp-card PRIVATE "LINKER:--no-as-needed")

        # h1450 route C: host twin for the per-column dynamic FP8 scale pair
        # (kernels/fp8_amax_cols_f32_gaudi2.c and fp8_quant_dyn_cols_f32_gaudi2.c),
        # the MoE down projection at n_tok == 1 (b_rows == 8 columns). Compiles
        # both real kernel sources under the h1441 shim and compares partials,
        # per-column scales and fp8 codes against the gaudi-fp8.h codec.
        # Host-only.
        add_executable(test-gaudi-fp8-col-twin tests/test-gaudi-fp8-col-twin.cpp)
        target_include_directories(test-gaudi-fp8-col-twin PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_CURRENT_SOURCE_DIR}/../..
            ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
        target_compile_options(test-gaudi-fp8-col-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-fp8-col-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-fp8-col-twin COMMAND test-gaudi-fp8-col-twin)

        # h1441: card cells for the fused hyper-connection combine
        # (GGML_GAUDI_HC_POST + its {4,1} x2.0 SCALE; test-gaudi-hc-post), the
        # scalar-broadcast MUL (GGML_GAUDI_CLAIM_MUL_SCALAR;
        # test-gaudi-mul-scalar) and the attention gate's strided CONT
        # (GGML_GAUDI_CLAIM_CONT_ATTN; test-gaudi-cont-attn). Each links the
        # shipped backend only, asserts exactness + a determinism 8/8 loop,
        # and SKIPs without a card (the new ELFs are registered at merge).
        foreach(t hc-post mul-scalar cont-attn)
            add_executable(test-gaudi-${t} tests/test-gaudi-${t}.cpp)
            target_include_directories(test-gaudi-${t} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${CMAKE_CURRENT_SOURCE_DIR}/..)
            target_compile_options(test-gaudi-${t} PRIVATE -ffp-contract=off)
            target_link_libraries(test-gaudi-${t} PRIVATE GTest::gtest_main ggml)
            target_link_options(test-gaudi-${t} PRIVATE "LINKER:--no-as-needed")
        endforeach()

        # h1443: card cell for the narrow decode-only CONCAT claim
        # (GGML_GAUDI_CLAIM_CONCAT_DECODE). Links the shipped backend only;
        # asserts the knob/shape gate admits the indexer packed-row decode form
        # and refuses the conv-state/PLE form (A; card run 2026-12-23 wrote
        # past dst on it), that the narrow knob does NOT claim SSM_CONV (the
        # broad GGML_GAUDI_CONCAT_DECODE still does), bitwise exactness + a
        # determinism 8/8 loop on the indexer form, and that the loader names
        # ggml_concat_f32 and not ggml_ssm_conv_f32. SKIPs without a card.
        add_executable(test-gaudi-concat-decode tests/test-gaudi-concat-decode.cpp)
        target_include_directories(test-gaudi-concat-decode PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_options(test-gaudi-concat-decode PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-concat-decode PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-concat-decode PRIVATE "LINKER:--no-as-needed")

        # h1479 L3: card cell for the decode conv-update claim
        # (GGML_GAUDI_CONV_UPDATE, default OFF). Links the shipped backend;
        # asserts the knob/form gate (decode conv-state CONCAT + SSM_CONV +
        # store CPY claimed only with the knob, prefill and the loader probe
        # refused), runs the real concat -> cpy -> ssm_conv graph for 3
        # sequential tokens on a device-resident conv-state row against the
        # host reference (1e-6*|want| + 1e-5, state shift bit-exact), prints a
        # per-token dump line, and checks the loader names
        # ggml_ssm_conv_update_f32 and not the old concat/conv/packed-copy
        # bodies. SKIPs without a card.
        add_executable(test-gaudi-conv-update tests/test-gaudi-conv-update.cpp)
        target_include_directories(test-gaudi-conv-update PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_options(test-gaudi-conv-update PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-conv-update PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-conv-update PRIVATE "LINKER:--no-as-needed")

        add_executable(test-gaudi-conv-fused tests/test-gaudi-conv-fused.cpp)
        target_include_directories(test-gaudi-conv-fused PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_options(test-gaudi-conv-fused PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-conv-fused PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-conv-fused PRIVATE "LINKER:--no-as-needed")

        # h1484 Lane C: model-free card cell for the default GDN recurrence body
        # (ggml_gated_delta_net_f32) against the pre-h1484 scalar body staged as
        # kernels/gdn_oldbody_gaudi2.o (a copy of the baseline ELF; no new ELF is
        # built). Direct launcher launches on the production 27B geometry; every
        # attn / s_out float must be bitwise equal, then submit-to-wait launch
        # timings are interleaved for a median gate (new < old). SKIPs without
        # a card.
        add_executable(test-gaudi-gdn-vplane-card tests/test-gaudi-gdn-vplane-card.cpp)
        target_include_directories(test-gaudi-gdn-vplane-card PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-gdn-vplane-card PRIVATE ggml ${CMAKE_DL_LIBS})
        target_link_options(test-gaudi-gdn-vplane-card PRIVATE "LINKER:--no-as-needed")

        # h1440 Item 3: card cells for the exact SIGMOID claim
        # (GGML_GAUDI_SIGMOID_EXACT + kernels/sigmoid_exact_f32_gaudi2.c).
        # Links the shipped backend only; asserts the knob/shape gate on the
        # three decode model forms, bitwise exactness against the CPU
        # 1/(1+expf(-x)) at dense 8192 / the z-gate view / dense 256 / the
        # beta-gate view, a determinism 8/8 loop, and that the loader's line
        # names ggml_sigmoid_exact_f32. SKIPs without a card.
        add_executable(test-gaudi-sigmoid-exact tests/test-gaudi-sigmoid-exact.cpp)
        target_include_directories(test-gaudi-sigmoid-exact PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_options(test-gaudi-sigmoid-exact PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-sigmoid-exact PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-sigmoid-exact PRIVATE "LINKER:--no-as-needed")

        # h1485: host twin for the bit-exact SiLU body
        # (kernels/silu_exact_f32_gaudi2.c + silu_exact.h), compiled with the
        # TPC intrinsics swapped for scalar 64-lane loops
        # (tests/h1441-host-twin-shim.h) under -ffp-contract=off and compared
        # bitwise with the scalar ggml-cpu vec.h AVX2+FMA ggml_v_silu replica
        # on the production 10240 row, a 256-exponent + specials sweep
        # (subnormals, +-0, NaN payloads, +-inf, 88.7 / 103.97 edges, +-80),
        # dense regime bands and tail widths. Host-only: no card, no backend.
        add_executable(test-gaudi-silu-exact-twin tests/test-gaudi-silu-exact-twin.cpp)
        target_include_directories(test-gaudi-silu-exact-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-silu-exact-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-silu-exact-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-silu-exact-twin COMMAND test-gaudi-silu-exact-twin)

        # h1485: card cell for the bit-exact device SiLU of the delta-net conv
        # output (GGML_GAUDI_CONV_SILU, strict opt-in default OFF +
        # kernels/silu_exact_f32_gaudi2.c). Links the shipped backend; asserts
        # the narrow claim gate (27B conv-output SILU only, never a blanket
        # SILU), bitwise equality against ggml-cpu's own GGML_OP_UNARY SILU on
        # the production row / edge sweep / exponent sweep and on the claimed
        # conv chain's device conv output (CONV_UPDATE=1 + CONV_SILU=1),
        # determinism, and that the loader names ggml_silu_exact_f32 (not
        # ggml_unary_silu). SKIPs without a card.
        add_executable(test-gaudi-silu-exact tests/test-gaudi-silu-exact.cpp)
        target_include_directories(test-gaudi-silu-exact PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_options(test-gaudi-silu-exact PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-silu-exact PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-silu-exact PRIVATE "LINKER:--no-as-needed")

        # h1443: host twin for the exact SCALE body
        # (kernels/scale_f32_exact_gaudi2.c), compiled with the TPC intrinsics
        # swapped for scalar 64-lane loops (tests/h1441-host-twin-shim.h) under
        # -ffp-contract=off and compared bitwise with C `a[i] * s` at {2048,1},
        # {128,1} and tail widths. Host-only: no card, no backend, no ggml.
        add_executable(test-gaudi-scale-exact-twin tests/test-gaudi-scale-exact-twin.cpp)
        target_include_directories(test-gaudi-scale-exact-twin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_options(test-gaudi-scale-exact-twin PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-scale-exact-twin PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-scale-exact-twin COMMAND test-gaudi-scale-exact-twin)

        # h1443: card cells for the exact SCALE decode claim
        # (GGML_GAUDI_CLAIM_SCALE_DECODE + kernels/scale_f32_exact_gaudi2.c).
        # Links the shipped backend only; asserts the knob/shape gate on the two
        # decode model forms, bitwise exactness against x * 0.25f at {2048,1}
        # and {128,1}, a determinism 8/8 loop, and that the loader's line names
        # ggml_scale_f32_exact. SKIPs without a card.
        add_executable(test-gaudi-scale-decode tests/test-gaudi-scale-decode.cpp)
        target_include_directories(test-gaudi-scale-decode PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_options(test-gaudi-scale-decode PRIVATE -ffp-contract=off)
        target_link_libraries(test-gaudi-scale-decode PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-scale-decode PRIVATE "LINKER:--no-as-needed")

        # h890/h879 item 0: the numeric exactness comparator and its plants.
        # Pure host code -- no card, no backend, no ggml -- so it is the cheapest
        # gate in the tree: a plant that PASSES means the rung is blind before it
        # ever reaches the device.
        add_executable(test-gaudi-exact tests/test-gaudi-exact.cpp)
        target_include_directories(test-gaudi-exact PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_link_libraries(test-gaudi-exact PRIVATE GTest::gtest_main)
        add_test(NAME test-gaudi-exact COMMAND test-gaudi-exact)

        # h890 items 1-2: the same comparator against the DEVICE, one process per
        # arm (the knob predicates are process-lifetime statics). Skips without a
        # card, so the build container can run it.
        add_executable(test-gaudi-exact-device tests/test-gaudi-exact-device.cpp)
        target_include_directories(test-gaudi-exact-device PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_link_libraries(test-gaudi-exact-device PRIVATE GTest::gtest_main ggml)
        target_link_options(test-gaudi-exact-device PRIVATE "LINKER:--no-as-needed")

        # h1370: the model-free pass-row ladder probe. One graph of N fused
        # rms_norm_scale_f32 launches; the profiling CSV's `pass` rows carry
        # the one batch pass per graph (a=ops, b=chunks). Links the shipped
        # backend like test-gaudi-exact-device; it is only run on the card.
        add_executable(gaudi-pass21-probe tests/gaudi-pass21-probe.cpp)
        target_include_directories(gaudi-pass21-probe PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(gaudi-pass21-probe PRIVATE ggml)
        target_link_options(gaudi-pass21-probe PRIVATE "LINKER:--no-as-needed")

        # H3 rung-1 v3: the scal-ccb transport against the stub's Tier-3
        # scheduler emulator (ARC block maps, ccb registration, PI doorbell,
        # window padding, a full update_recipe_base + dispatch launch)
        add_executable(test-gaudi-scal-stream tests/test-gaudi-scal-stream.cpp
            gaudi-scal-stream.cpp gaudi-scal-tpc-pass.cpp gaudi-sched-arc.cpp gaudi-hlthunk-session.cpp
            gaudi-completion.cpp gaudi-scal-sync.cpp gaudi-scal-init.cpp gaudi-cb.cpp gaudi-ecb-list.cpp
            gaudi-hlthunk-shim.cpp)
        target_include_directories(test-gaudi-scal-stream PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-scal-stream PRIVATE GTest::gtest_main ggml ${CMAKE_DL_LIBS})
        add_dependencies(test-gaudi-scal-stream ggml-gaudi-stub)  # the test dlopens it

        # H4 M3b: the per-core FW config program, packet-pinned against scal's
        # own captured program (h3-oracle-notes.md §16)
        add_executable(test-gaudi-scal-init tests/test-gaudi-scal-init.cpp
            gaudi-scal-init.cpp gaudi-scal-stream.cpp gaudi-sched-arc.cpp gaudi-hlthunk-session.cpp
            gaudi-completion.cpp gaudi-scal-sync.cpp gaudi-cb.cpp gaudi-ecb-list.cpp gaudi-hlthunk-shim.cpp)
        target_include_directories(test-gaudi-scal-init PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-scal-init PRIVATE GTest::gtest_main ggml ${CMAKE_DL_LIBS})

        # H4 M4: the sync-manager environment (id allocator, CQ + monitor
        # programming, scheduler config + program) pinned against the capture
        add_executable(test-gaudi-scal-sync tests/test-gaudi-scal-sync.cpp
            gaudi-scal-sync.cpp gaudi-scal-init.cpp gaudi-scal-stream.cpp gaudi-sched-arc.cpp
            gaudi-hlthunk-session.cpp gaudi-completion.cpp gaudi-cb.cpp gaudi-ecb-list.cpp
            gaudi-hlthunk-shim.cpp)
        target_include_directories(test-gaudi-scal-sync PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_link_libraries(test-gaudi-scal-sync PRIVATE GTest::gtest_main ggml ${CMAKE_DL_LIBS})

        # h1479 L2: the SRAM TPC code pool host test. Pure planner/allocator
        # arms plus child probes against a mock libscal.so (tests/mock_scal.cpp,
        # built as mock_scal/libscal.so) and the CI hlthunk stub: the operands
        # shim's pool plan/alloc/exhaustion and the never-query knob-off path,
        # and the kernel loader's hbm_shared/global_hbm fallback for the stub's
        # 1 MiB SRAM aperture (knob on and off).
        add_library(ggml-gaudi-mock-scal SHARED tests/mock_scal.cpp)
        set_target_properties(ggml-gaudi-mock-scal PROPERTIES
            OUTPUT_NAME "scal" PREFIX "lib" SKIP_BUILD_RPATH TRUE
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mock_scal")
        add_executable(test-gaudi-sram-code-pool tests/test-gaudi-sram-code-pool.cpp)
        target_include_directories(test-gaudi-sram-code-pool PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        target_compile_definitions(test-gaudi-sram-code-pool PRIVATE
            GAUDI_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
            GAUDI_MOCK_SCAL_DIR="${CMAKE_CURRENT_BINARY_DIR}/mock_scal")
        target_link_libraries(test-gaudi-sram-code-pool PRIVATE GTest::gtest_main ggml ${CMAKE_DL_LIBS})
        target_link_options(test-gaudi-sram-code-pool PRIVATE "LINKER:--no-as-needed")
        add_dependencies(test-gaudi-sram-code-pool ggml-gaudi-mock-scal ggml-gaudi-stub)
        add_test(NAME test-gaudi-sram-code-pool COMMAND test-gaudi-sram-code-pool)
    endif()
endif()

# TPC kernels + simulator gtests (H2): tpc-clang cross-compile, glue .so
# (sim-harness only) and sim golden-value tests. Requires habanatools —
# enabled only inside the builder container (-DGGML_GAUDI_KERNELS=on).
option(GGML_GAUDI_KERNELS "ggml-gaudi: TPC kernels + simulator tests (requires habanatools)" OFF)
if (GGML_GAUDI_KERNELS)
    find_program(TPC_CLANG tpc-clang)
    find_library(TPCSIM_LIB NAMES tpcsim_shared PATHS /usr/lib/habanatools)
    find_library(TPCTESTS_CORE_LIB NAMES tpc_tests_core_ext PATHS /usr/lib/habanatools)
    find_package(GTest REQUIRED)
    if (NOT TPC_CLANG OR NOT TPCSIM_LIB OR NOT TPCTESTS_CORE_LIB)
        message(FATAL_ERROR "GGML_GAUDI_KERNELS=ON requires habanatools (tpc-clang, libtpcsim_shared.so, libtpc_tests_core_ext.so)")
    endif()
    add_subdirectory(kernels)
endif()
