cmake_minimum_required(VERSION 3.16)

project(yolov8Infer)
set(CMAKE_CXX_FLAGS "-std=c++11")
set(CMAKE_CXX_STANDARD 11)
add_definitions(-DENABLE_DVPP_INTERFACE)
 
include_directories(/usr/local/Ascend/cann-8.5.0/thirdpart/include/acllite/)
include_directories(/usr/local/Ascend/cann-8.5.0/x86_64-linux/include/)  
find_package(OpenCV REQUIRED)

include_directories(include)
include_directories(/usr/include/eigen3)
include_directories(${OpenCV_INCLUDE_DIRS})

add_library(libascendcl SHARED IMPORTED)
set_target_properties(libascendcl PROPERTIES IMPORTED_LOCATION /usr/local/Ascend/cann-8.5.0/x86_64-linux/lib64/libascendcl.so)  

add_library(libacllite SHARED IMPORTED)
set_target_properties(libacllite PROPERTIES IMPORTED_LOCATION /usr/local/Ascend/cann-8.5.0/thirdpart/lib/libacllite.so)

add_library(libacl_dvpp SHARED IMPORTED)
set_target_properties(libacl_dvpp PROPERTIES IMPORTED_LOCATION /usr/local/Ascend/cann-8.5.0/x86_64-linux/lib64/libacl_dvpp.so)  

add_library(yolov8Infer STATIC src/yolov8Infer.cpp)
target_link_libraries(yolov8Infer ${OpenCV_LIBS} libascendcl libacllite libacl_dvpp)

include_directories(${PROJECT_SOURCE_DIR}/bytetrack/include)
file(GLOB_RECURSE SRCS01 ${PROJECT_SOURCE_DIR}/bytetrack/src/*.cpp)
add_library(bytetrack STATIC ${SRCS01})
target_link_libraries(bytetrack ${OpenCV_LIBS})

add_executable(main src/main.cpp)
target_link_libraries(main yolov8Infer bytetrack)
