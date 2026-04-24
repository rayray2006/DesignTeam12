cmake_minimum_required(VERSION 3.8)
project(lab3)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(orocos_kdl REQUIRED)
find_package(OpenCV REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

# Try to find Reflexxes library
set(REFLEXXES_ROOT "$ENV{HOME}/MRSD_APP/ReflexxesTypeII")
find_library(REFLEXXES_LIB 
  NAMES ReflexxesTypeII libReflexxesTypeII
  PATHS 
    ${REFLEXXES_ROOT}/Linux/x64/release/lib/static
    ${REFLEXXES_ROOT}/Linux/x64/release/lib/shared
)
find_path(REFLEXXES_INCLUDE_DIR ReflexxesAPI.h PATHS ${REFLEXXES_ROOT}/include)

# Include directories
include_directories(
  ${EIGEN3_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${REFLEXXES_INCLUDE_DIR}
)

# manual node
add_executable(manual src/manual.cpp)
ament_target_dependencies(manual 
  rclcpp 
  geometry_msgs
  std_msgs
  sensor_msgs
  trajectory_msgs
  cv_bridge
  image_transport
  Eigen3
  orocos_kdl
  OpenCV
  tf2
  tf2_ros
)
target_link_libraries(manual ${OpenCV_LIBRARIES})

add_executable(manual2 src/manual2.cpp)
ament_target_dependencies(manual2 
  rclcpp 
  geometry_msgs
  std_msgs
  sensor_msgs
  trajectory_msgs
  cv_bridge
  image_transport
  Eigen3
  orocos_kdl
  OpenCV
  tf2
  tf2_ros
)
target_link_libraries(manual2 ${OpenCV_LIBRARIES})


# ik node
add_executable(ik src/ik.cpp)
ament_target_dependencies(ik 
  rclcpp 
  geometry_msgs
  std_msgs
  sensor_msgs
  trajectory_msgs
  cv_bridge
  image_transport
  Eigen3
  orocos_kdl
  OpenCV
  tf2
  tf2_ros
)
target_link_libraries(ik ${OpenCV_LIBRARIES})

# reflexxes node
add_executable(reflexxes src/reflexxes.cpp)
ament_target_dependencies(reflexxes 
  rclcpp 
  geometry_msgs
  std_msgs
  sensor_msgs
  trajectory_msgs
  cv_bridge
  image_transport
  Eigen3
  orocos_kdl
  OpenCV
  tf2
  tf2_ros
)
target_link_libraries(reflexxes ${OpenCV_LIBRARIES})

# ur5_reflexx_traj node (links Reflexxes)
add_executable(ur5_reflexx_traj src/reflexx_traj.cpp)
ament_target_dependencies(ur5_reflexx_traj 
  rclcpp 
  geometry_msgs
  std_msgs
  sensor_msgs
  trajectory_msgs
  cv_bridge
  image_transport
  Eigen3
  orocos_kdl
  OpenCV
  tf2
  tf2_ros
)
target_link_libraries(ur5_reflexx_traj ${REFLEXXES_LIB} ${OpenCV_LIBRARIES})

# Install executables
install(TARGETS
  manual
  manual2
  ik
  reflexxes
  ur5_reflexx_traj
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
