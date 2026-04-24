#include <rclcpp/rclcpp.hpp>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>  // ✅ ADD: For robot pose
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include "opencv2/imgcodecs.hpp"
#include <iostream>
#include "opencv2/opencv.hpp"
#include <geometry_msgs/msg/twist.hpp>
#include <cmath>  // ✅ ADD: For quaternion conversion

using namespace cv;
using namespace std;

// ✅ REPLACE: Dynamic initial pose variables instead of hardcoded values
double initial_Z, initial_roll, initial_pitch, initial_yaw;
bool initial_pose_received = false;
geometry_msgs::msg::PoseStamped robot_pose;

// ✅ ADD: Robot pose callback function
void get_robot_pose(const geometry_msgs::msg::PoseStamped::SharedPtr _data) {
    robot_pose = *_data;
    
    if (!initial_pose_received) {
        initial_Z = _data->pose.position.z;
        
        // Convert quaternion to RPY
        double qx = _data->pose.orientation.x;
        double qy = _data->pose.orientation.y;
        double qz = _data->pose.orientation.z;
        double qw = _data->pose.orientation.w;
        
        initial_roll = atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy));
        initial_pitch = asin(2.0 * (qw * qy - qz * qx));
        initial_yaw = atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
        
        initial_pose_received = true;
        RCLCPP_INFO(rclcpp::get_logger("move_with_homography"), "📍 Robot initial pose received:");
        RCLCPP_INFO(rclcpp::get_logger("move_with_homography"), "   Z=%.3f, Roll=%.3f, Pitch=%.3f, Yaw=%.3f", 
                   initial_Z, initial_roll, initial_pitch, initial_yaw);
    }
}

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("move_with_homography");

    // setting up the loop frequency
    int loop_freq = 1;
    float dt = (float) 1 / loop_freq;
    rclcpp::Rate loop_rate(loop_freq);

    // Publisher to publish the geometry_msgs::msg::Twist
    auto point_real_pub = node->create_publisher<geometry_msgs::msg::Twist>("/move_with_homography", 1);

    // ✅ ADD: Subscribe to robot pose
    auto robot_pose_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/tcp_pose_broadcaster/pose", 1, get_robot_pose);

    // ✅ ADD: Wait for initial pose before processing
    RCLCPP_INFO(node->get_logger(), "🔄 Waiting for robot initial pose...");
    while (!initial_pose_received && rclcpp::ok()) {
        loop_rate.sleep();
        rclcpp::spin_some(node);
    }
    RCLCPP_INFO(node->get_logger(), "✅ Robot pose received, starting homography calculation...");

    // Copy and paste your homography
    // Four corners in the real coordinates
    vector<Point2f> world_corner;
    world_corner.push_back(Point2f(-0.06236, -0.49599));
    world_corner.push_back(Point2f(-0.10983, -0.48766));
    world_corner.push_back(Point2f(-0.18894, -0.41821));
    world_corner.push_back(Point2f(-0.09054, -0.38382));

    // Four corners in image coordinates
    vector<Point2f> camera_corner;
    camera_corner.push_back(Point2f(623.0, 293.0));
    camera_corner.push_back(Point2f(681.0, 362.0));
    camera_corner.push_back(Point2f(678.0, 608.0));
    camera_corner.push_back(Point2f(447.0, 472.0));
  
    // Calculate Homography
    Mat h = findHomography(camera_corner, world_corner, cv::RANSAC);

    // Define pixel coordinates of the marked point
    vector<Point2f> point_camera;
    point_camera.push_back(Point2f(700.0, 426.0));

    vector<Point2f> point_real;    
    perspectiveTransform(point_camera, point_real, h);

    geometry_msgs::msg::Twist robot_coor;
    // ✅ IMPROVED: Use dynamic pose values
    robot_coor.linear.x = point_real[0].x;
    robot_coor.linear.y = point_real[0].y;
    robot_coor.linear.z = initial_Z;        // ✅ Dynamic Z
    robot_coor.angular.x = initial_roll;    // ✅ Dynamic roll
    robot_coor.angular.y = initial_pitch;   // ✅ Dynamic pitch
    robot_coor.angular.z = initial_yaw;     // ✅ Dynamic yaw
    
    // Print the calculated coordinates
    RCLCPP_INFO(node->get_logger(), "=== HOMOGRAPHY TRANSFORMATION RESULTS ===");
    RCLCPP_INFO(node->get_logger(), "Input pixel coordinates: (%.1f, %.1f)", 
                point_camera[0].x, point_camera[0].y);
    RCLCPP_INFO(node->get_logger(), "Transformed robot coordinates:");
    RCLCPP_INFO(node->get_logger(), "  Position: X=%.6f, Y=%.6f, Z=%.6f", 
                robot_coor.linear.x, robot_coor.linear.y, robot_coor.linear.z);
    RCLCPP_INFO(node->get_logger(), "  Orientation: Roll=%.6f, Pitch=%.6f, Yaw=%.6f", 
                robot_coor.angular.x, robot_coor.angular.y, robot_coor.angular.z);
    RCLCPP_INFO(node->get_logger(), "=========================================");
    
    while (rclcpp::ok()) {
        point_real_pub->publish(robot_coor);
        loop_rate.sleep();
        rclcpp::spin_some(node);
    }
    rclcpp::shutdown();
    return 0;
}