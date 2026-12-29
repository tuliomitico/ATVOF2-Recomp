cmake_minimum_required(VERSION 3.24)
project(ps2_runtime VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(PS2X_ENABLE_RUNTIME_LOGS "Enable PS2 runtime logs" ON)
option(PS2X_ENABLE_AGRESSIVE_LOGS "Enable verbose PS2 runtime logs" OFF)
option(PS2X_ENABLE_IOP_RPC_TRACE "Log unhandled IOP/SIF RPC trace suggestions" ON)
option(PS2X_STRICT_RETURN_DIAGNOSTICS "Route generated JR $ra returns through runtime branch diagnostics" OFF)
option(PS2X_ENABLE_FFMPEG "Enable FFmpeg-backed MPEG video decoding" ON)
option(PS2X_ENABLE_VULKAN_GS "Enable Vulkan GPU GSRasterBackend" ON)
option(PS2X_ENABLE_OPENGL_GS "Enable OpenGL 4.3 Core GPU GSRasterBackend fallback" ON)

include(FetchContent)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_GAMES OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    raylib
    GIT_REPOSITORY https://github.com/raysan5/raylib.git
    GIT_TAG 5.5
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(raylib)

add_library(ps2_host_backend INTERFACE)
target_link_libraries(ps2_host_backend INTERFACE raylib)

if(NOT PS2X_ENABLE_FFMPEG)
    message(STATUS "FFmpeg disabled; MPEG video decode falls back to stub frames")
    add_library(ffmpeg INTERFACE)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(PS2X_FFMPEG REQUIRED IMPORTED_TARGET GLOBAL
        libavcodec
        libavformat
        libavutil
        libswresample
        libswscale
    )
    add_library(ffmpeg INTERFACE)
    target_link_libraries(ffmpeg INTERFACE PkgConfig::PS2X_FFMPEG)
endif()

file(GLOB_RECURSE KERNEL_SRC_FILES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/lib/Kernel/*.cpp"
)

add_library(ps2_runtime STATIC
    src/lib/game_overrides.cpp
    src/lib/iso_lbn_map.cpp
    src/lib/gs/ps2_gif_arbiter.cpp
    src/lib/ps2_audio.cpp
    src/lib/ps2_audio_vag.cpp
    src/lib/ps2_audio_stream.cpp
    src/lib/gs/ps2_gs_memory.cpp
    src/lib/gs/gs_frontend.cpp
    src/lib/gs/gs_cpu_backend.cpp
    src/lib/gs/gs_fast_async_backend.cpp
    src/lib/ps2_iop_host.cpp
    src/lib/ps2_memory.cpp
    src/lib/ps2_ipu.cpp
    src/lib/ps2_pad.cpp
    src/lib/ps2_rom_device.cpp
    src/lib/ps2_vfs.cpp
    src/lib/ps2_runtime.cpp
    src/lib/ps2_vif1_interpreter.cpp
    src/lib/vu/ps2_vu1_core.cpp
    src/lib/vu/ps2_vu1_upper.cpp
    src/lib/vu/ps2_vu1_lower.cpp
    src/lib/vu/vu1_fast.cpp
    src/lib/vu/vu1_jit.cpp
    src/lib/games_database.cpp
    ${KERNEL_SRC_FILES}
)

if(PS2X_ENABLE_RUNTIME_LOGS)
    target_compile_definitions(ps2_runtime PUBLIC PS2_RUNTIME_LOGS=1)
endif()

if(PS2X_ENABLE_AGRESSIVE_LOGS)
    target_compile_definitions(ps2_runtime PUBLIC
        AGRESSIVE_LOGS=1
        PS2_FUNCTION_LOG_TRACKER=1
    )
endif()

if(PS2X_ENABLE_IOP_RPC_TRACE)
    target_compile_definitions(ps2_runtime PUBLIC PS2X_ENABLE_IOP_RPC_TRACE=1)
else()
    target_compile_definitions(ps2_runtime PUBLIC PS2X_ENABLE_IOP_RPC_TRACE=0)
endif()

if(PS2X_STRICT_RETURN_DIAGNOSTICS)
    target_compile_definitions(ps2_runtime PUBLIC PS2X_STRICT_RETURN_DIAGNOSTICS=1)
endif()

target_compile_definitions(ps2_runtime PRIVATE
    PS2X_HAS_FFMPEG=$<BOOL:${PS2X_ENABLE_FFMPEG}>
)

if(PS2X_ENABLE_VULKAN_GS)
    find_package(Vulkan QUIET)
    find_program(PS2X_GLSLC_BIN glslc)
    if(Vulkan_FOUND AND PS2X_GLSLC_BIN)
        set(PS2X_GS_SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/lib/gs/vulkan/shaders")
        set(PS2X_GS_SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_gs_shaders")
        file(MAKE_DIRECTORY "${PS2X_GS_SHADER_OUT_DIR}")

        set(PS2X_GS_SHADER_HEADERS "")
        function(ps2x_embed_gs_shader SHADER_FILE BASE_NAME ARRAY_NAME)
            set(SRC_PATH "${PS2X_GS_SHADER_SRC_DIR}/${SHADER_FILE}")
            set(SPV_PATH "${PS2X_GS_SHADER_OUT_DIR}/${BASE_NAME}.spv")
            set(HDR_PATH "${PS2X_GS_SHADER_OUT_DIR}/${BASE_NAME}.spv.h")
            add_custom_command(
                OUTPUT "${SPV_PATH}"
                COMMAND "${PS2X_GLSLC_BIN}" --target-env=vulkan1.3 -O
                        -I "${PS2X_GS_SHADER_SRC_DIR}"
                        "${SRC_PATH}" -o "${SPV_PATH}"
                DEPENDS "${SRC_PATH}" "${PS2X_GS_SHADER_SRC_DIR}/gs_vram_common.glsl"
                COMMENT "Compiling PS2 GS Vulkan shader ${SHADER_FILE}"
            )
            add_custom_command(
                OUTPUT "${HDR_PATH}"
                COMMAND "${CMAKE_COMMAND}"
                        "-DINPUT_SPV=${SPV_PATH}"
                        "-DOUTPUT_HEADER=${HDR_PATH}"
                        "-DARRAY_NAME=${ARRAY_NAME}"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SpirvToHeader.cmake"
                DEPENDS "${SPV_PATH}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SpirvToHeader.cmake"
                COMMENT "Embedding PS2 GS SPIR-V header ${BASE_NAME}.spv.h"
            )
            list(APPEND PS2X_GS_SHADER_HEADERS "${HDR_PATH}")
            set(PS2X_GS_SHADER_HEADERS "${PS2X_GS_SHADER_HEADERS}" PARENT_SCOPE)
        endfunction()

        ps2x_embed_gs_shader("gs_raster.vert" "gs_raster_vert" "kGsRasterVert")
        ps2x_embed_gs_shader("gs_raster.frag" "gs_raster_frag" "kGsRasterFrag")
        ps2x_embed_gs_shader("gs_upload.comp" "gs_upload_comp" "kGsUploadComp")
        ps2x_embed_gs_shader("gs_clut_load.comp" "gs_clut_load_comp" "kGsClutLoadComp")
        ps2x_embed_gs_shader("gs_blit_l2l.comp" "gs_blit_l2l_comp" "kGsBlitL2LComp")
        ps2x_embed_gs_shader("gs_clear.comp" "gs_clear_comp" "kGsClearComp")
        ps2x_embed_gs_shader("gs_present.comp" "gs_present_comp" "kGsPresentComp")
        ps2x_embed_gs_shader("gs_readback_l2h.comp" "gs_readback_l2h_comp" "kGsReadbackL2HComp")

        add_custom_target(ps2_gs_vk_shaders DEPENDS ${PS2X_GS_SHADER_HEADERS})
        add_dependencies(ps2_runtime ps2_gs_vk_shaders)
        target_sources(ps2_runtime PRIVATE
            src/lib/gs/gs_vulkan_backend.cpp
            src/lib/gs/vulkan/gs_vk_context.cpp
            src/lib/gs/vulkan/gs_vk_pipelines.cpp
        )
        target_include_directories(ps2_runtime PRIVATE "${PS2X_GS_SHADER_OUT_DIR}")
        target_link_libraries(ps2_runtime PUBLIC Vulkan::Vulkan)
        target_compile_definitions(ps2_runtime PUBLIC PS2X_HAS_VULKAN_GS=1)
    else()
        message(STATUS "Vulkan or glslc not found; building ps2_runtime without Vulkan GS backend")
        target_compile_definitions(ps2_runtime PUBLIC PS2X_HAS_VULKAN_GS=0)
    endif()
else()
    target_compile_definitions(ps2_runtime PUBLIC PS2X_HAS_VULKAN_GS=0)
endif()

if(PS2X_ENABLE_OPENGL_GS)
    find_package(OpenGL QUIET COMPONENTS OpenGL GLX)
    find_library(PS2X_EGL_LIBRARY NAMES EGL)
    find_package(X11 QUIET)
    if(OpenGL_FOUND AND PS2X_EGL_LIBRARY AND X11_FOUND)
        target_sources(ps2_runtime PRIVATE
            src/lib/gs/gs_opengl_backend.cpp
            src/lib/gs/opengl/gs_gl_context.cpp
            src/lib/gs/opengl/gs_gl_programs.cpp
        )
        target_link_libraries(ps2_runtime PUBLIC
            OpenGL::GL
            ${PS2X_EGL_LIBRARY}
            ${X11_LIBRARIES}
        )
        target_compile_definitions(ps2_runtime PUBLIC PS2X_HAS_OPENGL_GS=1)
    else()
        message(STATUS "OpenGL/EGL/X11 not found; building ps2_runtime without OpenGL 4.3 GS backend")
        target_compile_definitions(ps2_runtime PUBLIC PS2X_HAS_OPENGL_GS=0)
    endif()
else()
    target_compile_definitions(ps2_runtime PUBLIC PS2X_HAS_OPENGL_GS=0)
endif()

target_include_directories(ps2_runtime PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/lib/Kernel"
)

target_link_libraries(ps2_runtime PUBLIC ps2_host_backend ffmpeg ps2_iop)

if(NOT MSVC)
    target_compile_options(ps2_runtime PRIVATE -O3 -fno-strict-aliasing)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_compile_options(ps2_runtime PRIVATE -msse4.1)
    endif()
endif()
