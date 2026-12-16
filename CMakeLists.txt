cmake_minimum_required(VERSION 3.24)
project(atv2_recomp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

enable_testing()
add_subdirectory(native)

if(EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python")
    set(_atv2_default_python "${CMAKE_SOURCE_DIR}/.venv/bin/python")
else()
    find_program(_atv2_default_python NAMES python3 python)
endif()
set(ATV2_PYTHON "${_atv2_default_python}" CACHE FILEPATH "Python executable for tests and audits")

add_test(NAME native_subsystems COMMAND $<TARGET_FILE:atv2_subsystem_tests>)
set_tests_properties(native_subsystems PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_test(NAME native_vu1_conformance COMMAND $<TARGET_FILE:atv2_vu1_tests>)
set_tests_properties(native_vu1_conformance PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

if(ATV2_PYTHON)
    add_test(NAME python_native_contracts
        COMMAND "${ATV2_PYTHON}" -m unittest discover -s "${CMAKE_SOURCE_DIR}/tests/python" -v)
    set_tests_properties(python_native_contracts PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME python_no_drift_audit
        COMMAND "${ATV2_PYTHON}" "${CMAKE_SOURCE_DIR}/scripts/check_no_drift.py")
    set_tests_properties(python_no_drift_audit PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()
