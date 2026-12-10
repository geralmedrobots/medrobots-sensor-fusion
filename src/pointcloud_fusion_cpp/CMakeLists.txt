cmake_minimum_required(VERSION 3.16)
project(pointcloud_fusion_cpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(message_filters REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters)

add_executable(fusion_node src/fusion_node.cpp)

target_include_directories(fusion_node PRIVATE
    ${PCL_INCLUDE_DIRS}
)

target_link_libraries(fusion_node
    ${PCL_LIBRARIES}
)

ament_target_dependencies(fusion_node
    rclcpp
    sensor_msgs
    tf2_ros
    tf2_eigen
    pcl_conversions
    message_filters
)

install(TARGETS fusion_node
    DESTINATION lib/${PROJECT_NAME}
)

ament_package()
