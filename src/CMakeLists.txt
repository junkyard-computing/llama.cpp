llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

# frontier-model: flash-streamed MoE experts (runtime/estore)
set(LLAMA_FM_ESTORE_DIR "" CACHE PATH "frontier-model runtime/ directory; enables expert streaming")
if (LLAMA_FM_ESTORE_DIR)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FM_URING REQUIRED IMPORTED_TARGET liburing)
    target_sources(llama PRIVATE llama-estore.cpp ${LLAMA_FM_ESTORE_DIR}/estore.c)
    target_include_directories(llama PRIVATE ${LLAMA_FM_ESTORE_DIR})
    target_compile_definitions(llama PRIVATE LLAMA_FM_ESTORE)
    target_link_libraries(llama PRIVATE PkgConfig::FM_URING)
    set(LLAMA_FM_FINCH_DIR "" CACHE PATH "finch C API (include/finch.h, lib/libfinch_ffi.a); enables FM_ESTORE_PRED_TPU")
    if (LLAMA_FM_FINCH_DIR)
        target_compile_definitions(llama PRIVATE LLAMA_FM_FINCH)
        target_include_directories(llama PRIVATE ${LLAMA_FM_FINCH_DIR}/include)
        target_link_libraries(llama PRIVATE ${LLAMA_FM_FINCH_DIR}/lib/libfinch_ffi.a pthread dl m)
    endif()
    if (GGML_VULKAN)
        # FM_ESTORE_VK: import the expert pools into Vulkan (dma-buf)
        target_compile_definitions(llama PRIVATE LLAMA_FM_ESTORE_VK)
        target_link_libraries(llama PRIVATE ggml-vulkan)
    endif()
endif()
