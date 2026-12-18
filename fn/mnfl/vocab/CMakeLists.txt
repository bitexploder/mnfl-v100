cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(mnfl_vocab LANGUAGES CXX)
    set(MNFL_VOCAB_STANDALONE ON)
else()
    set(MNFL_VOCAB_STANDALONE OFF)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(MNFL_ENGINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

add_library(mnfl_vocab STATIC
    tekken.cpp
    mistral_chat.cpp
    mistral_stream_parser.cpp
)

target_include_directories(mnfl_vocab
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE
        "${MNFL_ENGINE_ROOT}/vendor"
)

target_compile_options(mnfl_vocab PRIVATE
    -Wall
    -Wextra
    -Werror
)

add_executable(mnfl-vocab-test
    vocab_test.cpp
)

target_link_libraries(mnfl-vocab-test PRIVATE mnfl_vocab)

target_include_directories(mnfl-vocab-test PRIVATE
    "${MNFL_ENGINE_ROOT}/vendor"
)

target_compile_options(mnfl-vocab-test PRIVATE
    -Wall
    -Wextra
    -Werror
)
