cmake_minimum_required(VERSION 3.24)

project(gravity_drift_demo
    VERSION 0.1.0
    DESCRIPTION "Unexpected Gravity Drift — neural-invoke Meta-Cell demo rendered with thengine"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# 1. Locate or fetch `thengine` when not already provided by parent CMakeLists
# ---------------------------------------------------------------------------
if(NOT TARGET thengine::thengine)
    set(THENGINE_DIR "" CACHE PATH "Optional local checkout of codesmith-fi/thengine")
    set(BUILD_ENGINE ON CACHE BOOL "" FORCE)
    set(BUILD_SANDBOX OFF CACHE BOOL "" FORCE)
    set(BUILD_VECTORBOX OFF CACHE BOOL "" FORCE)
    set(THENGINE_BUILD_TESTS OFF CACHE BOOL "" FORCE)

    if(NOT DEFINED THENGINE_FETCH_SDL)
        find_package(SDL3 QUIET)
        find_package(SDL3_image QUIET)
        if(SDL3_FOUND AND SDL3_image_FOUND)
            message(STATUS "[gravity-drift-demo] Found system SDL3 + SDL3_image; setting THENGINE_FETCH_SDL=OFF")
            set(THENGINE_FETCH_SDL OFF CACHE BOOL "Fetch and build SDL3 + SDL3_image via FetchContent" FORCE)
        endif()
    endif()

    if(THENGINE_DIR AND EXISTS "${THENGINE_DIR}/CMakeLists.txt")
        message(STATUS "Using local thengine at: ${THENGINE_DIR}")
        set(THENGINE_SOURCE_DIR "${THENGINE_DIR}")
        add_subdirectory("${THENGINE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/thengine-build" EXCLUDE_FROM_ALL)
    else()
        message(STATUS "Fetching thengine from https://github.com/codesmith-fi/thengine.git")
        include(FetchContent)
        FetchContent_Declare(
            thengine
            GIT_REPOSITORY https://github.com/codesmith-fi/thengine.git
            GIT_TAG master
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(thengine)
        set(THENGINE_SOURCE_DIR "${thengine_SOURCE_DIR}")
    endif()
endif()

# ---------------------------------------------------------------------------
# 2. Locate Rust `gravity_drift::core` when not already defined by parent
# ---------------------------------------------------------------------------
set(GRAVITY_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../core")

if(TARGET gravity_drift::core)
    set(_GRAVITY_CORE_LINK_TARGET gravity_drift::core)
    get_target_property(_GRAVITY_CORE_SO_FILE gravity_drift::core IMPORTED_LOCATION)
else()
    set(GRAVITY_CORE_LIB_DIR "${GRAVITY_CORE_DIR}/target/release" CACHE PATH
        "Directory containing libgravity_drift_core.so")
    find_library(GRAVITY_CORE_LIB
        NAMES gravity_drift_core
        HINTS "${GRAVITY_CORE_LIB_DIR}" "${GRAVITY_CORE_DIR}/target/debug"
        REQUIRED
    )
    set(_GRAVITY_CORE_LINK_TARGET "${GRAVITY_CORE_LIB}")
    set(_GRAVITY_CORE_SO_FILE "${GRAVITY_CORE_LIB}")
endif()

get_filename_component(_GRAVITY_CORE_ACTUAL_DIR "${_GRAVITY_CORE_SO_FILE}" DIRECTORY)

# ---------------------------------------------------------------------------
# 3. Gravity Drift Demo Executable
# ---------------------------------------------------------------------------
add_executable(gravity-drift-demo
    src/main.cpp
    src/SimBridge.cpp
    src/GravityDriftGame.cpp
    src/states/GravityDemoState.cpp
    src/layers/Gravity2DLayer.cpp
    src/layers/GravityHudLayer.cpp
)

target_include_directories(gravity-drift-demo
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${GRAVITY_CORE_DIR}/include
)

target_link_libraries(gravity-drift-demo
    PRIVATE
        thengine::thengine
        ${_GRAVITY_CORE_LINK_TARGET}
)

target_compile_features(gravity-drift-demo PRIVATE cxx_std_20)

if(MSVC)
    target_compile_options(gravity-drift-demo PRIVATE /W4)
else()
    target_compile_options(gravity-drift-demo PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Self-contained runtime RPATH ($ORIGIN + build target dir).
set_target_properties(gravity-drift-demo PROPERTIES
    BUILD_RPATH "$ORIGIN;${_GRAVITY_CORE_ACTUAL_DIR}"
    INSTALL_RPATH "$ORIGIN"
)

# Copy libgravity_drift_core.so next to the executable so the build output is self-contained.
add_custom_command(TARGET gravity-drift-demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${_GRAVITY_CORE_SO_FILE}"
        "$<TARGET_FILE_DIR:gravity-drift-demo>/"
    COMMENT "Copying libgravity_drift_core.so next to gravity-drift-demo"
)

# Copy engine shaders + monospace font from thengine/vectorbox/assets next to the executable.
if(DEFINED THENGINE_SOURCE_DIR AND EXISTS "${THENGINE_SOURCE_DIR}/vectorbox/assets")
    add_custom_command(TARGET gravity-drift-demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${THENGINE_SOURCE_DIR}/vectorbox/assets"
            "$<TARGET_FILE_DIR:gravity-drift-demo>/assets"
        COMMENT "Copying thengine shaders and fonts next to gravity-drift-demo"
    )
endif()
