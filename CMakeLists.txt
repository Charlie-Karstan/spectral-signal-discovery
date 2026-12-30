cmake_minimum_required(VERSION 3.20)

project(SpectralSignalDiscovery LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Eigen3 REQUIRED NO_MODULE)

add_library(ssd
    src/linalg.cpp
    src/cca.cpp
    src/spectral.cpp
    src/statistics.cpp
    src/synthetics.cpp
    src/randomized.cpp
    src/finance.cpp
)

target_include_directories(ssd PUBLIC include)
target_link_libraries(ssd PUBLIC Eigen3::Eigen)

if(MSVC)
    target_compile_options(ssd PRIVATE /W4)
else()
    target_compile_options(ssd PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ssd_demo apps/main.cpp)
target_link_libraries(ssd_demo PRIVATE ssd)

enable_testing()

add_executable(ssd_tests tests/test_linalg.cpp)
target_link_libraries(ssd_tests PRIVATE ssd)

add_test(NAME linear_algebra_tests COMMAND ssd_tests)

add_executable(ssd_decomposition_tests tests/test_decompositions.cpp)
target_link_libraries(ssd_decomposition_tests PRIVATE ssd)
add_test(NAME decomposition_tests COMMAND ssd_decomposition_tests)

add_executable(ssd_cca_tests tests/test_cca.cpp)
target_link_libraries(ssd_cca_tests PRIVATE ssd)
add_test(NAME canonical_correlation_tests COMMAND ssd_cca_tests)

add_executable(ssd_statistics_tests tests/test_statistics.cpp)
target_link_libraries(ssd_statistics_tests PRIVATE ssd)
add_test(NAME statistical_model_tests COMMAND ssd_statistics_tests)

add_executable(ssd_randomized_tests tests/test_randomized.cpp)
target_link_libraries(ssd_randomized_tests PRIVATE ssd)
add_test(NAME randomized_decomposition_tests COMMAND ssd_randomized_tests)

add_executable(ssd_finance apps/finance.cpp)
target_link_libraries(ssd_finance PRIVATE ssd)

add_executable(ssd_finance_tests tests/test_finance.cpp)
target_link_libraries(ssd_finance_tests PRIVATE ssd)
add_test(NAME chronological_finance_tests COMMAND ssd_finance_tests)
