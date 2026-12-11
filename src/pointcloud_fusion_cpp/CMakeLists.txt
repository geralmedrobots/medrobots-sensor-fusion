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
    ${CMAKE_CURRENT_SOURCE_DIR}/include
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

if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)

    ament_add_gtest(
        test_fusion_validation
        test/test_fusion_validation.cpp
    )

    target_include_directories(
        test_fusion_validation PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    ament_add_gtest(
        test_fusion_statistics
        test/test_fusion_statistics.cpp
    )

    if(TARGET test_fusion_statistics)
        find_package(Threads REQUIRED)

        target_include_directories(
            test_fusion_statistics PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )

        target_link_libraries(
            test_fusion_statistics
            Threads::Threads
        )
    endif()

    ament_add_gtest(
        test_fusion_timestamp
        test/test_fusion_timestamp.cpp
    )

    if(TARGET test_fusion_timestamp)
        target_include_directories(
            test_fusion_timestamp PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        )

        ament_target_dependencies(
            test_fusion_timestamp
            rclcpp
        )
    endif()
endif()

ament_package()
