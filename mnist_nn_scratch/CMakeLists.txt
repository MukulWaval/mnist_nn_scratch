# Collect all source files in src/
file(GLOB_RECURSE SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")

# Collect all headers in include/ (optional, for IDE visibility)
file(GLOB_RECURSE HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp")

# Add executable
add_executable(mnist_nn_scratch ${SOURCES} ${HEADERS})

# Make sure the compiler sees the include/ directory
target_include_directories(mnist_nn_scratch PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Set C++ standard
if (CMAKE_VERSION VERSION_GREATER 3.12)
  set_property(TARGET mnist_nn_scratch PROPERTY CXX_STANDARD 23)
  set_property(TARGET mnist_nn_scratch PROPERTY CXX_STANDARD_REQUIRED ON)
  set_property(TARGET mnist_nn_scratch PROPERTY CXX_EXTENSIONS OFF)
endif()
