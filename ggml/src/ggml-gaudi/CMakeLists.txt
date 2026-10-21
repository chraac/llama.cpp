set(TARGET_NAME ggml-gaudi)

ggml_add_backend_library(${TARGET_NAME}
    ggml-gaudi.cpp
    gaudi-ops.cpp
    gaudi-ops.h
    gaudi-launch.h
    gaudi-launch-mock.cpp
    gaudi-hlthunk-shim.cpp
    gaudi-hlthunk-shim.h
    ../../include/ggml-gaudi.h)

# dl access goes through ggml-backend-dl (ggml target), so no dl link here.

# CI stand-in for libhlthunk (design-notes §6): one fake device over an mmap
# pool, loaded at runtime via GGML_GAUDI_FAKE. Placed next to the backend
# library so deployment globs (libggml*.so*) pick it up.
option(GGML_GAUDI_STUB "ggml-gaudi: build the hlthunk test stub library" ON)
if (GGML_GAUDI_STUB)
    add_library(ggml-gaudi-stub MODULE test_stubs/hlthunk_stub.cpp)
    set_target_properties(ggml-gaudi-stub PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})  # beside libggml-gaudi, staged by the same globs
endif()
