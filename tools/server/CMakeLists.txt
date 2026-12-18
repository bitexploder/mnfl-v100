include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, linked into dsfl-server over dsfl-glue (fn/fnfl.h)

set(TARGET server-context-objs)

add_library(${TARGET} OBJECT
    server-chat.cpp
    server-chat.h
    server-mnfl-vocab.cpp
    server-mnfl-vocab.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-context.cpp
    server-context.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
    server-splice.cpp
    server-splice.h
)

set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/fn/mnfl/vocab)
target_link_libraries(${TARGET} PUBLIC llama-common ${CMAKE_THREAD_LIBS_INIT})

set(TARGET llama-server-impl-objs)

add_library(${TARGET} OBJECT
    server.cpp
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
)
set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/fn/mnfl/vocab)
target_link_libraries(${TARGET} PUBLIC server-context-objs llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

function(server_link_engine context impl exe glue)
    add_library(${context} STATIC $<TARGET_OBJECTS:server-context-objs>)
    set_target_properties(${context} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(${context} PUBLIC llama-common ${glue} ${CMAKE_THREAD_LIBS_INIT})

    add_library(${impl} $<TARGET_OBJECTS:llama-server-impl-objs>)
    set_target_properties(${impl} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_include_directories(${impl} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(${impl} PUBLIC ${context} llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

    add_executable(${exe} main.cpp)
    target_link_libraries(${exe} PRIVATE ${impl})
    target_compile_features(${exe} PRIVATE cxx_std_17)
endfunction()

# mnfl-server: MNFL's engine
server_link_engine(mnfl-server-context mnfl-server-impl mnfl-server mnfl-glue)
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS mnfl-server-impl LIBRARY)
endif()
install(TARGETS mnfl-server RUNTIME)

# CPU-only wire-protocol test for (Tekken v15 + OpenAI/Anthropic SSE & JSON)
add_executable(mnfl-server-wire-test mnfl_server_wire_test.cpp)
target_include_directories(mnfl-server-wire-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR})
target_link_libraries(mnfl-server-wire-test PRIVATE mnfl-server-context)
target_compile_features(mnfl-server-wire-test PRIVATE cxx_std_17)
