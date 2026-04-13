cmake_minimum_required(VERSION 3.22)
project(Task1_Vulkan LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

add_executable(task1_vulkan vulkan_task1.cpp)

target_include_directories(task1_vulkan PRIVATE 
    "${CMAKE_SOURCE_DIR}/3rd-party"
    ${Vulkan_INCLUDE_DIRS}
)

target_link_libraries(task1_vulkan ${Vulkan_LIBRARIES})

add_custom_command(TARGET task1_vulkan POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:task1_vulkan> "${CMAKE_SOURCE_DIR}")