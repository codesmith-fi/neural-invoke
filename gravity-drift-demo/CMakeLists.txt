cmake_minimum_required(VERSION 3.24)

project(gravity_drift_demo_suite
    VERSION 0.1.0
    DESCRIPTION "Unexpected Gravity Drift — standalone CMake build (Rust neural-invoke core + thengine C++20 View)"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(GRAVITY_DRIFT_BUILD_TESTS "Register Rust core tests with CTest" ON)
set(THENGINE_DIR "" CACHE PATH "Optional local checkout of codesmith-fi/thengine (empty = FetchContent from GitHub)")
set(THENGINE_GIT_REPOSITORY "https://github.com/codesmith-fi/thengine.git" CACHE STRING "Git URL for thengine FetchContent")
set(THENGINE_GIT_TAG "master" CACHE STRING "Git tag/branch/commit for thengine FetchContent")

include(CTest)

# ---------------------------------------------------------------------------
# 1. Fetch (or use local) `thengine`
# ---------------------------------------------------------------------------
if(NOT TARGET thengine::thengine)
    set(BUILD_ENGINE ON CACHE BOOL "" FORCE)
    set(BUILD_SANDBOX OFF CACHE BOOL "" FORCE)
    set(BUILD_VECTORBOX OFF CACHE BOOL "" FORCE)
    set(THENGINE_BUILD_TESTS OFF CACHE BOOL "" FORCE)

    # Prefer already-installed system SDL3 + SDL3_image when available (avoids rebuilding SDL3 from source).
    if(NOT DEFINED THENGINE_FETCH_SDL)
        find_package(SDL3 QUIET)
        find_package(SDL3_image QUIET)
        if(SDL3_FOUND AND SDL3_image_FOUND)
            message(STATUS "[gravity-drift-demo] Found system SDL3 + SDL3_image; setting THENGINE_FETCH_SDL=OFF")
            set(THENGINE_FETCH_SDL OFF CACHE BOOL "Fetch and build SDL3 + SDL3_image via FetchContent" FORCE)
        endif()
    endif()

    if(THENGINE_DIR AND EXISTS "${THENGINE_DIR}/CMakeLists.txt")
        message(STATUS "[gravity-drift-demo] Using local thengine at: ${THENGINE_DIR}")
        set(THENGINE_SOURCE_DIR "${THENGINE_DIR}" CACHE PATH "" FORCE)
        add_subdirectory("${THENGINE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/thengine-build" EXCLUDE_FROM_ALL)
    else()
        message(STATUS "[gravity-drift-demo] Fetching thengine via FetchContent (${THENGINE_GIT_REPOSITORY} @ ${THENGINE_GIT_TAG})")
        include(FetchContent)
        FetchContent_Declare(
            thengine
            GIT_REPOSITORY "${THENGINE_GIT_REPOSITORY}"
            GIT_TAG "${THENGINE_GIT_TAG}"
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(thengine)
        set(THENGINE_SOURCE_DIR "${thengine_SOURCE_DIR}" CACHE PATH "" FORCE)
    endif()
endif()

# ---------------------------------------------------------------------------
# 2. Build Rust C-ABI core (`libgravity_drift_core.so`) automatically via Cargo
# ---------------------------------------------------------------------------
find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(GRAVITY_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/core")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(_CARGO_PROFILE_ARGS "")
    set(_CARGO_PROFILE_DIR "debug")
else()
    set(_CARGO_PROFILE_ARGS "--release")
    set(_CARGO_PROFILE_DIR "release")
endif()

set(_CARGO_OFFLINE_ARGS "")
if(DEFINED ENV{CARGO_NET_OFFLINE} AND "$ENV{CARGO_NET_OFFLINE}" STREQUAL "true")
    set(_CARGO_OFFLINE_ARGS "--offline")
endif()

set(GRAVITY_CORE_SO_PATH
    "${GRAVITY_CORE_DIR}/target/${_CARGO_PROFILE_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}gravity_drift_core${CMAKE_SHARED_LIBRARY_SUFFIX}"
)

add_custom_target(gravity_drift_core_rust ALL
    COMMAND "${CARGO_EXECUTABLE}" build ${_CARGO_PROFILE_ARGS} ${_CARGO_OFFLINE_ARGS}
        --manifest-path "${GRAVITY_CORE_DIR}/Cargo.toml" --lib
    WORKING_DIRECTORY "${GRAVITY_CORE_DIR}"
    COMMENT "Building Rust C-ABI core (gravity_drift_core [${_CARGO_PROFILE_DIR}])"
    USES_TERMINAL
)

add_library(gravity_drift::core SHARED IMPORTED GLOBAL)
set_target_properties(gravity_drift::core PROPERTIES
    IMPORTED_LOCATION "${GRAVITY_CORE_SO_PATH}"
    INTERFACE_INCLUDE_DIRECTORIES "${GRAVITY_CORE_DIR}/include"
)
add_dependencies(gravity_drift::core gravity_drift_core_rust)

# ---------------------------------------------------------------------------
# 3. Build C++20 `thengine` View
# ---------------------------------------------------------------------------
add_subdirectory(view-thengine)

# ---------------------------------------------------------------------------
# 4. CTest integration for Rust core
# ---------------------------------------------------------------------------
if(BUILD_TESTING AND GRAVITY_DRIFT_BUILD_TESTS)
    add_test(
        NAME gravity_drift_core_tests
        COMMAND "${CARGO_EXECUTABLE}" test ${_CARGO_OFFLINE_ARGS}
            --manifest-path "${GRAVITY_CORE_DIR}/Cargo.toml"
        WORKING_DIRECTORY "${GRAVITY_CORE_DIR}"
    )
endif()
