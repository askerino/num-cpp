add_library(num_stats INTERFACE)
add_library(num::stats ALIAS num_stats)
target_include_directories(num_stats INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(num_stats INTERFACE num::core)
