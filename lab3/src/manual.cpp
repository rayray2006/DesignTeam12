#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <kdl/chain.hpp>
#include "Eigen/Core"
#include <kdl/chainfksolver.hpp>
#include <kdl/chainiksolver.hpp>
#include <kdl/chainfksolverpos_recursive.hpp>
#include <kdl/chainiksolvervel_pinv.hpp>
#include <kdl/chainiksolverpos_nr.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <string>
#include <sstream>
#include <std_msgs/msg/string.hpp>
#include <iostream>
#include <vector>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_ros/transform_broadcaster.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include "opencv2/imgcodecs.hpp"

using namespace std;

/*  Initialize a joint command point. */
void initialize_points(trajectory_msgs::msg::JointTrajectoryPoint & _pt, int _nj, float _init) {
    for (int i = 0; i < _nj; ++i)
        _pt.positions.push_back(_init);
}

/*  Loads the joint space points (_jointpositions) to be sent as a command to the robot (_point).
    Make sure all joint values falling into UR5 robot joint limits, which is from -pi to pi. */
bool initialized = false;
bool eval_points(trajectory_msgs::msg::JointTrajectoryPoint & _point, KDL::JntArray & _jointpositions, int _nj) {
    // UR5 joint limits (radians)
    double joint_limit = M_PI;
    bool all_valid = true;
    
    RCLCPP_INFO(rclcpp::get_logger("manual"), "Validating joint values:");
    
    for (int i = 0; i < _nj; ++i){
        // Check original values before wrapping
        if (_jointpositions(i) > joint_limit || _jointpositions(i) < -joint_limit) {
            RCLCPP_WARN(rclcpp::get_logger("manual"), 
                "Joint %d: %.4f rad EXCEEDS LIMITS [%.4f, %.4f] - will be wrapped", 
                i, _jointpositions(i), -joint_limit, joint_limit);
        } else {
            RCLCPP_INFO(rclcpp::get_logger("manual"), 
                "Joint %d: %.4f rad - VALID", i, _jointpositions(i));
        }
        
        // Apply wrapping
        double original_value = _jointpositions(i);
        while(_jointpositions(i) >= M_PI)
            _jointpositions(i) -= 2*M_PI;
        while(_jointpositions(i) <= -M_PI)
            _jointpositions(i) += 2*M_PI;
            
        // Show wrapped value if different
        if (abs(original_value - _jointpositions(i)) > 0.001) {
            RCLCPP_INFO(rclcpp::get_logger("manual"), 
                "Joint %d: wrapped from %.4f to %.4f rad", 
                i, original_value, _jointpositions(i));
        }
        
        _point.positions[i] = _jointpositions(i);
    }
    
    if (all_valid) {
        RCLCPP_INFO(rclcpp::get_logger("manual"), "✓ All joint values are ACCEPTED");
    } else {
        RCLCPP_WARN(rclcpp::get_logger("manual"), "⚠ Some joint values were outside limits but have been wrapped");
    }
    
    initialized = true;
    return all_valid;
}

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("manual");
    int loop_freq = 1;
    rclcpp::Rate loop_rate(loop_freq);

    RCLCPP_INFO(node->get_logger(), "=== UR5 Manual Joint Control Node ===");

    auto cmd_pub = node->create_publisher<trajectory_msgs::msg::JointTrajectory>(
        "/scaled_joint_trajectory_controller/joint_trajectory", 10);

    // Define trajectory point.
    trajectory_msgs::msg::JointTrajectory joint_cmd;
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    unsigned int nj = 6;
    initialize_points(pt, nj, 0.0);

    // Define the ur5 joint names in joint_cmd variable.
    joint_cmd.joint_names.push_back("shoulder_pan_joint");
    joint_cmd.joint_names.push_back("shoulder_lift_joint");
    joint_cmd.joint_names.push_back("elbow_joint");
    joint_cmd.joint_names.push_back("wrist_1_joint");
    joint_cmd.joint_names.push_back("wrist_2_joint");
    joint_cmd.joint_names.push_back("wrist_3_joint");

    // Finish manual_joint_cmd by defining each joint value. Please make small changes to the current joint values (0.5 rad)
    KDL::JntArray manual_joint_cmd = KDL::JntArray(nj);
    manual_joint_cmd(0) = 2.5;                    // shoulder_pan_joint
    manual_joint_cmd(1) = -1.0002482573138636;    // shoulder_lift_joint  
    manual_joint_cmd(2) = -1.4130156675921839;    // elbow_joint
    manual_joint_cmd(3) = -2.2049501577960413;    // wrist_1_joint
    manual_joint_cmd(4) = 1.5603214502334595;     // wrist_2_joint
    manual_joint_cmd(5) = 0.5;                    // wrist_3_joint

    RCLCPP_INFO(node->get_logger(), "Checking joint limits (±π = ±%.4f rad):", M_PI);
    
    // Validate and process joint values
    bool joints_valid = eval_points(pt, manual_joint_cmd, nj);
    
    pt.time_from_start = rclcpp::Duration::from_seconds(5.0);
    joint_cmd.header.stamp = node->now();
    joint_cmd.points.push_back(pt);

    if (joints_valid) {
        RCLCPP_INFO(node->get_logger(), "✓ STARTING trajectory execution with valid joint values");
    } else {
        RCLCPP_WARN(node->get_logger(), "⚠ STARTING trajectory execution with wrapped joint values");
    }
    
    RCLCPP_INFO(node->get_logger(), "Final joint command being sent:");
    for (int i = 0; i < nj; ++i) {
        RCLCPP_INFO(node->get_logger(), "  %s: %.4f rad", 
            joint_cmd.joint_names[i].c_str(), pt.positions[i]);
    }

    int publish_count = 0;
    while (rclcpp::ok()) {
        if (initialized) {
            joint_cmd.header.stamp = node->now();
            cmd_pub->publish(joint_cmd);
            publish_count++;
            
            // Status update every 2 seconds
            if (publish_count % (loop_freq * 2) == 0) {
                RCLCPP_INFO(node->get_logger(), 
                    "Publishing trajectory commands... (%d messages sent)", publish_count);
            }
        }
        loop_rate.sleep();
        rclcpp::spin_some(node);
    }
    
    RCLCPP_INFO(node->get_logger(), "Node shutdown. Total messages sent: %d", publish_count);
    rclcpp::shutdown();
    return 0;
}