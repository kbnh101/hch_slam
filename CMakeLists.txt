cmake_minimum_required(VERSION 3.16)
project(hch_slam LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wno-unused-parameter)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Ceres 2.1 REQUIRED)
find_package(Threads REQUIRED)

# ROS-free core: frontend (LIO) + backend (pose graph, BTC, plane BA)
# include/hch_slam/interfaces : abstract interfaces (I*)
# include/hch_slam/factors    : Ceres residuals with hand-derived Jacobians (header-only)
# src/frontend, src/backend       : implementations
# src/core                        : factory (name -> implementation) and SlamSystem (wiring)
add_library(hch_core SHARED
  src/common/voxel_distribution.cpp
  src/frontend/spinning_lidar_preprocessor.cpp
  src/frontend/imu_preintegration.cpp
  src/frontend/voxel_map.cpp
  src/frontend/plane_distribution_residual.cpp
  src/frontend/lio_optimizer.cpp
  src/frontend/lio_estimator.cpp
  src/backend/btc.cpp
  src/backend/btc_plane_ba.cpp
  src/backend/pose_graph_backend.cpp
  src/backend/btc_loop_detector.cpp
  src/core/factory.cpp
  src/core/slam_system.cpp)
target_include_directories(hch_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(hch_core PUBLIC Eigen3::Eigen Ceres::ceres Threads::Threads)

add_executable(hch_node src/ros/hch_node.cpp src/ros/ros_params.cpp)
target_link_libraries(hch_node hch_core)
ament_target_dependencies(hch_node rclcpp sensor_msgs nav_msgs geometry_msgs std_msgs std_srvs
  visualization_msgs tf2_ros)

install(TARGETS hch_core LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS hch_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch rviz DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/eval_online.py scripts/result_viewer.py scripts/hch_eval.py
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_hch_core test/test_core.cpp test/test_factors.cpp)
  if(TARGET test_hch_core)
    target_link_libraries(test_hch_core hch_core)
  endif()
endif()

ament_package()
