cmake_minimum_required(VERSION 3.20)
project(SpectralSignalDiscovery VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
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
    src/report.cpp
)
add_library(ssd::ssd ALIAS ssd)
target_include_directories(ssd PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(ssd PUBLIC cxx_std_20)
target_link_libraries(ssd PUBLIC Eigen3::Eigen)
if(MSVC)
    target_compile_options(ssd PRIVATE /W4)
else()
    target_compile_options(ssd PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ssd_demo apps/main.cpp)
target_link_libraries(ssd_demo PRIVATE ssd)
add_executable(ssd_analyze apps/analyze.cpp)
target_link_libraries(ssd_analyze PRIVATE ssd)
add_executable(ssd_finance apps/finance.cpp)
target_link_libraries(ssd_finance PRIVATE ssd)
add_executable(ssd_statistics apps/statistics.cpp)
target_link_libraries(ssd_statistics PRIVATE ssd)
add_executable(ssd_benchmark benchmarks/run.cpp)
target_link_libraries(ssd_benchmark PRIVATE ssd)
target_include_directories(ssd_benchmark PRIVATE apps)
target_compile_definitions(ssd_benchmark PRIVATE
    SSD_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    SSD_EIGEN_VERSION="${Eigen3_VERSION}"
    SSD_BUILD_TYPE="$<CONFIG>"
)

if(BUILD_TESTING)
    function(ssd_test target source test_name)
        add_executable(${target} ${source})
        target_link_libraries(${target} PRIVATE ssd)
        add_test(NAME ${test_name} COMMAND ${target})
    endfunction()
    ssd_test(ssd_tests tests/test_linalg.cpp linear_algebra_tests)
    ssd_test(ssd_decomposition_tests tests/test_decompositions.cpp decomposition_tests)
    ssd_test(ssd_cca_tests tests/test_cca.cpp canonical_correlation_tests)
    ssd_test(ssd_statistics_tests tests/test_statistics.cpp statistical_model_tests)
    ssd_test(ssd_randomized_tests tests/test_randomized.cpp randomized_decomposition_tests)
    ssd_test(ssd_finance_tests tests/test_finance.cpp chronological_finance_tests)
    ssd_test(ssd_report_tests tests/test_report.cpp report_tests)
    add_test(NAME analyze_cli_tests COMMAND ${CMAKE_COMMAND}
        -DANALYZE=$<TARGET_FILE:ssd_analyze> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_analyze.cmake)
endif()

set(ssd_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/ssd)
configure_package_config_file(cmake/ssdConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/ssdConfig.cmake"
    INSTALL_DESTINATION ${ssd_cmake_dir}
)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/ssdConfigVersion.cmake"
    COMPATIBILITY SameMajorVersion
)
install(TARGETS ssd EXPORT ssdTargets)
install(TARGETS ssd_analyze)
install(DIRECTORY include/ssd DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT ssdTargets NAMESPACE ssd:: DESTINATION ${ssd_cmake_dir})
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ssdConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/ssdConfigVersion.cmake"
        DESTINATION ${ssd_cmake_dir})
