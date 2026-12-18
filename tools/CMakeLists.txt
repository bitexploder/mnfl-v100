# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# tools

# DSFL: the server and its web UI only
if (LLAMA_BUILD_SERVER)
    add_subdirectory(ui)
    add_subdirectory(server)
endif()
