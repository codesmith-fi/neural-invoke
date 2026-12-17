cmake_minimum_required(VERSION 3.24)

project(neural_invoke_workspace
    VERSION 0.1.0
    DESCRIPTION "neural-invoke umbrella CMake build (Rust runtime, neural-api-demo, and gravity-drift-demo with thengine)"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEURAL_INVOKE_BUILD_CORE "Build neural-invoke Rust runtime & CLI" ON)
option(NEURAL_INVOKE_BUILD_API_DEMO "Build neural-api-demo" ON)
option(NEURAL_INVOKE_BUILD_GRAVITY_DEMO "Build Unexpected Gravity Drift demo (fetches thengine via FetchContent)" ON)

include(CTest)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(_ROOT_CARGO_PROFILE_ARGS "")
else()
    set(_ROOT_CARGO_PROFILE_ARGS "--release")
endif()

set(_ROOT_CARGO_OFFLINE_ARGS "")
if(DEFINED ENV{CARGO_NET_OFFLINE} AND "$ENV{CARGO_NET_OFFLINE}" STREQUAL "true")
    set(_ROOT_CARGO_OFFLINE_ARGS "--offline")
endif()

if(NEURAL_INVOKE_BUILD_CORE)
    add_custom_target(neural_invoke_rust ALL
        COMMAND "${CARGO_EXECUTABLE}" build ${_ROOT_CARGO_PROFILE_ARGS} ${_ROOT_CARGO_OFFLINE_ARGS}
            --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Building neural-invoke Rust runtime"
        USES_TERMINAL
    )
    if(BUILD_TESTING)
        add_test(
            NAME neural_invoke_tests
            COMMAND "${CARGO_EXECUTABLE}" test ${_ROOT_CARGO_OFFLINE_ARGS}
                --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
    endif()
endif()

if(NEURAL_INVOKE_BUILD_API_DEMO)
    add_custom_target(neural_api_demo_rust ALL
        COMMAND "${CARGO_EXECUTABLE}" build ${_ROOT_CARGO_PROFILE_ARGS} ${_ROOT_CARGO_OFFLINE_ARGS}
            --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/neural-api-demo/Cargo.toml"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/neural-api-demo"
        COMMENT "Building neural-api-demo"
        USES_TERMINAL
    )
endif()

if(NEURAL_INVOKE_BUILD_GRAVITY_DEMO)
    add_subdirectory(gravity-drift-demo)
endif()
