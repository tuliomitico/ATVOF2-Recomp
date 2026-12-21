cmake_minimum_required(VERSION 3.24)
project(atv2_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(ATV2_ROOT ".." ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED libavformat libavcodec libswresample libswscale libavutil)

# Vendored PS2Recomp IOP and EE runtime libraries (version-controlled under native/)
add_subdirectory(ps2_iop)
add_subdirectory(ps2_runtime)

set(ATV2_STRICT_FLAGS
    -fno-strict-aliasing
    -fno-fast-math
    -ffp-contract=off
    -frounding-math
    -fno-associative-math
    -fno-reciprocal-math
    -mfpmath=sse
    -msse4.1
)

set(ATV2_COMMON_INCLUDES
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime"
    "${ATV2_ROOT}/generated/ps2recomp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ps2_runtime/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/ps2_runtime/src/lib/Kernel"
    "${CMAKE_CURRENT_SOURCE_DIR}/ps2_iop/include"
)

# Compile GS Vulkan shaders to SPIR-V
find_program(GLSLC_BIN glslc REQUIRED)
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/shaders")

add_custom_command(
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/gs_prim.vert.spv"
    COMMAND ${GLSLC_BIN} "${CMAKE_CURRENT_SOURCE_DIR}/gpu/shaders/gs_prim.vert" -o "${CMAKE_BINARY_DIR}/shaders/gs_prim.vert.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gpu/shaders/gs_prim.vert"
    COMMENT "Compiling gs_prim.vert to SPIR-V"
)
add_custom_command(
    OUTPUT "${CMAKE_BINARY_DIR}/shaders/gs_prim.frag.spv"
    COMMAND ${GLSLC_BIN} "${CMAKE_CURRENT_SOURCE_DIR}/gpu/shaders/gs_prim.frag" -o "${CMAKE_BINARY_DIR}/shaders/gs_prim.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gpu/shaders/gs_prim.frag"
    COMMENT "Compiling gs_prim.frag to SPIR-V"
)
add_custom_target(atv2_shaders ALL
    DEPENDS
        "${CMAKE_BINARY_DIR}/shaders/gs_prim.vert.spv"
        "${CMAKE_BINARY_DIR}/shaders/gs_prim.frag.spv"
)

# Host OS HLE, GS/Vulkan GPU, SPU2 DSP, A/B hooks, R5900 ISA ops
add_library(atv2_subsystems STATIC
    hle/ee_kernel.cpp
    hle/ee_timers.cpp
    hle/sif_iop_hle.cpp
    gpu/gs_gif_decoder.cpp
    gpu/vulkan_renderer.cpp
    audio/spu2_dsp.cpp
    audio/audio_sink.cpp
    runtime/enhancement_hooks.cpp
    runtime/r5900_isa_ops.cpp
)
target_include_directories(atv2_subsystems PUBLIC ${ATV2_COMMON_INCLUDES})
target_link_libraries(atv2_subsystems PUBLIC Vulkan::Vulkan Threads::Threads)
target_compile_options(atv2_subsystems PRIVATE ${ATV2_STRICT_FLAGS})

# Lifted PS2Recomp guest functions (never hand-edited)
file(GLOB ATV2_GENERATED_SOURCES CONFIGURE_DEPENDS
    "${ATV2_ROOT}/generated/ps2recomp/*.cpp"
)

if(ATV2_GENERATED_SOURCES)
    add_library(atv2_generated STATIC ${ATV2_GENERATED_SOURCES})
    set_target_properties(atv2_generated PROPERTIES
        UNITY_BUILD ON
        UNITY_BUILD_BATCH_SIZE 64
    )
    target_include_directories(atv2_generated PRIVATE ${ATV2_COMMON_INCLUDES})
    target_compile_options(atv2_generated PRIVATE -O1 ${ATV2_STRICT_FLAGS})
    target_precompile_headers(atv2_generated PRIVATE
        <stdexcept>
        <ps2_runtime_macros.h>
        <ps2_runtime.h>
        <ps2_syscalls.h>
        <ps2_stubs.h>
    )

    # Main headless lockstep + runtime executable
    add_executable(atv2_recomp
        game_main.cpp
        runtime/gs_menu_opt.cpp
        runtime/lockstep_verify.cpp
        runtime/mpeg_audio_demux.cpp
        runtime/iso_lbn_map.cpp
        runtime/ps2sound_overrides.cpp
        runtime/r5900_interpreter.cpp
        runtime/vu1_fast.cpp
        runtime/vu1_jit.cpp
    )
    set_source_files_properties(
        runtime/vu1_fast.cpp
        runtime/vu1_jit.cpp
        runtime/gs_menu_opt.cpp
        PROPERTIES COMPILE_OPTIONS "-O3"
    )
    add_dependencies(atv2_recomp atv2_shaders)
    target_include_directories(atv2_recomp PRIVATE ${ATV2_COMMON_INCLUDES} ${FFMPEG_INCLUDE_DIRS})
    target_compile_options(atv2_recomp PRIVATE -O2 ${ATV2_STRICT_FLAGS})
    target_link_options(atv2_recomp PRIVATE -flto=auto)
    target_link_libraries(atv2_recomp PRIVATE
        $<LINK_GROUP:RESCAN,atv2_generated,ps2_runtime>
        atv2_subsystems
        Vulkan::Vulkan
        ${FFMPEG_LIBRARIES}
        OpenGL
        GLX
        GLU
        rt
        dl
        Threads::Threads
        m
    )
else()
    message(STATUS
        "generated/ps2recomp/*.cpp not found; skipping atv2_generated and atv2_recomp. "
        "Build ps2_recomp first, then lift SCUS_972.11 with "
        "./build/ps2_recomp recomp/atv2_scus_972_11.toml and reconfigure.")
endif()

# Subsystem unit test fixture
add_executable(atv2_subsystem_tests
    subsystem_fixture.cpp
)
add_dependencies(atv2_subsystem_tests atv2_shaders)
target_include_directories(atv2_subsystem_tests PRIVATE ${ATV2_COMMON_INCLUDES})
target_compile_definitions(atv2_subsystem_tests PRIVATE
    ATV2_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders"
)
target_compile_options(atv2_subsystem_tests PRIVATE -O2 ${ATV2_STRICT_FLAGS})
target_link_libraries(atv2_subsystem_tests PRIVATE
    atv2_subsystems
    Vulkan::Vulkan
    Threads::Threads
)

# Deterministic VU1 interpreter + JIT conformance test fixture
add_executable(atv2_vu1_tests
    vu1_fixture.cpp
    test_function_table.cpp
    runtime/vu1_fast.cpp
    runtime/vu1_jit.cpp
)
target_include_directories(atv2_vu1_tests PRIVATE ${ATV2_COMMON_INCLUDES})
target_compile_options(atv2_vu1_tests PRIVATE -O2 ${ATV2_STRICT_FLAGS})
target_link_libraries(atv2_vu1_tests PRIVATE
    ps2_runtime
    ${FFMPEG_LIBRARIES}
    OpenGL
    GLX
    GLU
    rt
    dl
    Threads::Threads
    m
)

# Vendored PS2Runtime regression test fixture
add_executable(atv2_runtime_tests
    runtime_fixture.cpp
    test_function_table.cpp
)
target_include_directories(atv2_runtime_tests PRIVATE ${ATV2_COMMON_INCLUDES})
target_compile_options(atv2_runtime_tests PRIVATE -O2 ${ATV2_STRICT_FLAGS})
target_link_libraries(atv2_runtime_tests PRIVATE
    ps2_runtime
    ${FFMPEG_LIBRARIES}
    OpenGL
    GLX
    GLU
    rt
    dl
    Threads::Threads
    m
)
