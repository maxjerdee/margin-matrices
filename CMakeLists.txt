cmake_minimum_required(VERSION 3.15...3.26)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

# Add the sample_symmetric Python module
pybind11_add_module(sample_symmetric MODULE src/sample_symmetric.cpp src/helpers.cpp src/estimates.cpp)
set_target_properties(
  sample_symmetric PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                ${CMAKE_SOURCE_DIR}/src/margin_matrices)
install(TARGETS sample_symmetric DESTINATION ${SKBUILD_PROJECT_NAME})

# Add the sample_symmetric_binary Python module
pybind11_add_module(sample_symmetric_binary MODULE src/sample_symmetric_binary.cpp src/helpers.cpp src/estimates.cpp)
set_target_properties(
  sample_symmetric_binary PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                         ${CMAKE_SOURCE_DIR}/src/margin_matrices)
install(TARGETS sample_symmetric_binary DESTINATION ${SKBUILD_PROJECT_NAME})

# Add the row-by-row sampler module
pybind11_add_module(sample_rowwise MODULE src/sample_rowwise.cpp)
target_compile_options(sample_rowwise PRIVATE -O3)
set_target_properties(
  sample_rowwise PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                         ${CMAKE_SOURCE_DIR}/src/margin_matrices)
install(TARGETS sample_rowwise DESTINATION ${SKBUILD_PROJECT_NAME})
