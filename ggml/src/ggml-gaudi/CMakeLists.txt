set(TARGET_NAME ggml-gaudi)

ggml_add_backend_library(${TARGET_NAME}
    ggml-gaudi.cpp
    ../../include/ggml-gaudi.h)
