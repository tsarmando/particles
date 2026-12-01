cmake_minimum_required(VERSION 3.16)
project(ferrofluid CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Use a system Eigen if present, otherwise fetch it (header-only).
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  include(FetchContent)
  FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_GetProperties(eigen)
  if(NOT eigen_POPULATED)
    FetchContent_Populate(eigen)
  endif()
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  target_include_directories(Eigen3::Eigen INTERFACE ${eigen_SOURCE_DIR})
endif()

add_library(ferro STATIC src/sim.cpp src/octree.cpp src/forces.cpp)
target_include_directories(ferro PUBLIC src)
target_link_libraries(ferro PUBLIC Eigen3::Eigen)
target_compile_options(ferro PRIVATE -Wall -Wextra)

add_executable(forces src/main.cpp)
target_link_libraries(forces PRIVATE ferro)
target_compile_options(forces PRIVATE -Wall -Wextra)

option(FERRO_TESTS "Build unit tests (downloads GoogleTest)" ON)
if(FERRO_TESTS)
  enable_testing()
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  add_executable(ferro_tests tests/test_forces.cpp tests/test_geometry.cpp tests/test_sim.cpp)
  target_link_libraries(ferro_tests PRIVATE ferro GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(ferro_tests)
endif()
