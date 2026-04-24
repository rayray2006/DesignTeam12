cmake_minimum_required(VERSION 3.8)
project(lab4)

# Default to C++17
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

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
find_package(tf2_geometry_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)

# Reflexxes setup (referenced from lab1)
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

# Executables
add_executable(find_HSV src/find_HSV.cpp)
ament_target_dependencies(find_HSV rclcpp sensor_msgs cv_bridge image_transport OpenCV)

add_executable(ik src/ik.cpp)
ament_target_dependencies(ik rclcpp geometry_msgs sensor_msgs trajectory_msgs std_msgs Eigen3 orocos_kdl OpenCV cv_bridge tf2 tf2_ros)
target_link_libraries(ik orocos-kdl)

add_executable(move_with_homography src/move_with_homography.cpp)
ament_target_dependencies(move_with_homography rclcpp geometry_msgs OpenCV cv_bridge)

add_executable(planning src/planning.cpp)
ament_target_dependencies(planning rclcpp trajectory_msgs OpenCV)

add_executable(reflexx_traj src/reflexx_traj.cpp)
ament_target_dependencies(reflexx_traj rclcpp geometry_msgs trajectory_msgs std_msgs OpenCV)
target_link_libraries(reflexx_traj ${REFLEXXES_LIB})

add_executable(reflexxes src/reflexxes.cpp)
ament_target_dependencies(reflexxes rclcpp geometry_msgs sensor_msgs trajectory_msgs std_msgs Eigen3 orocos_kdl OpenCV cv_bridge tf2 tf2_ros)
target_link_libraries(reflexxes orocos-kdl)

add_executable(ur5_homography src/ur5_homography.cpp)
ament_target_dependencies(ur5_homography
  rclcpp sensor_msgs geometry_msgs cv_bridge image_transport
  OpenCV tf2 tf2_ros tf2_geometry_msgs ament_index_cpp
)
target_link_libraries(ur5_homography ${OpenCV_LIBRARIES})

# Install executables
install(TARGETS
  find_HSV
  ik
  move_with_homography
  planning
  reflexx_traj
  reflexxes
  ur5_homography
  DESTINATION lib/${PROJECT_NAME}
)

# Add this section for launch files
install(DIRECTORY
  launch/
  DESTINATION share/${PROJECT_NAME}/launch
)
install(DIRECTORY
  traj/
  DESTINATION share/${PROJECT_NAME}/traj
)
install(DIRECTORY
  models/
  DESTINATION share/${PROJECT_NAME}/models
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

install(PROGRAMS
  lab4/hand_pose_target.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME hand_pose_target
)

install(PROGRAMS
  lab4/print_hand_coords.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME print_hand_coords
)

ament_package()
