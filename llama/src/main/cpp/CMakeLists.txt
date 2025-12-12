# For more information about using CMake with Android Studio, read the
# documentation: https://d.android.com/studio/projects/add-native-code.html.

cmake_minimum_required(VERSION 3.22.1)

project("llama-android")

# ==============================================================================
# Setup
# ==============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# ==============================================================================
# Get Root Directory Path
# ==============================================================================
# From: examples/llama.android/llama/src/main/cpp/CMakeLists.txt
# To: llama.cpp-master root
# Path: ../../../../../../
get_filename_component(LLAMA_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../" ABSOLUTE)

message(STATUS "LLAMA_ROOT_DIR: ${LLAMA_ROOT_DIR}")
message(STATUS "CMAKE_CURRENT_SOURCE_DIR: ${CMAKE_CURRENT_SOURCE_DIR}")

# ==============================================================================
# Load llama.cpp subdirectories
# ==============================================================================
# Build the llama and common libraries from the main project
add_subdirectory("${LLAMA_ROOT_DIR}" build-llama)

# ==============================================================================
# Create JNI Library
# ==============================================================================
add_library(${CMAKE_PROJECT_NAME} SHARED
        llama-android.cpp
)

# ==============================================================================
# Include Directories - CRITICAL FOR FINDING clip.h
# ==============================================================================
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}                      # Current directory
        ${CMAKE_CURRENT_SOURCE_DIR}/common               # common directory
        "${LLAMA_ROOT_DIR}/src"                          # clip.h location
        "${LLAMA_ROOT_DIR}/include"                      # llama.h location
        "${LLAMA_ROOT_DIR}/ggml/include"                 # GGML headers
        "${LLAMA_ROOT_DIR}/common"                       # Common utilities
)

# ==============================================================================
# Link Libraries
# ==============================================================================
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE
        llama
        common
        android
        log
)

# ==============================================================================
# Compiler Flags
# ==============================================================================
target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE
        -Wall
        -Wextra
        -O3
        -fPIC
)
