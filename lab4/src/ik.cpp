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
#include <algorithm>  // std::max, std::min

using namespace std;
using namespace KDL;
// TODO: set move_to_target to false for retrieving current xyzrpy without moving the robot; or set move_to_target to true for executing desired motion. Please compile after making changes 
bool move_to_target = true;

// KDL chain definition
KDL::Chain LWR() {
  KDL::Chain chain;
  
  // ✅ UPDATED: Using your actual UR5 kinematics data
  
  //base_link -> shoulder_link
  KDL::Frame frame_1 = KDL::Frame(
    KDL::Rotation::RPY(0, 0, 2.5727927459678796e-05), 
    KDL::Vector(0, 0, 0.089416234044950971));
  chain.addSegment(KDL::Segment(KDL::Joint(KDL::Joint::None), frame_1));
  
  //shoulder_link -> upper_arm_link
  KDL::Frame frame_2 = KDL::Frame(
    KDL::Rotation::RPY(1.5708838134465644, 0, -8.1294796598463406e-05), 
    KDL::Vector(8.0421798592641947e-05, 0, 0));
  chain.addSegment(KDL::Segment(KDL::Joint(KDL::Joint::RotZ), frame_2));
  
  //upper_arm_link -> forearm_link
  KDL::Frame frame_3 = KDL::Frame(
    KDL::Rotation::RPY(3.1391414601100855, 3.1409826756968231, -3.1415755592734849), 
    KDL::Vector(-0.42511945963957271, 0, 0));
  chain.addSegment(KDL::Segment(KDL::Joint(KDL::Joint::RotZ), frame_3));
  
  //forearm_link -> wrist_1_link
  KDL::Frame frame_4 = KDL::Frame(
    KDL::Rotation::RPY(0.013209684161203541, 0.00025889675471662594, -4.850088694572431e-05), 
    KDL::Vector(-0.3923179133968332, -0.0014599939584992302, 0.11051808800112695));
  chain.addSegment(KDL::Segment(KDL::Joint(KDL::Joint::RotZ), frame_4));
  
  //wrist_1_link -> wrist_2_link
  KDL::Frame frame_5 = KDL::Frame(
    KDL::Rotation::RPY(1.57016064226707, 0, -9.2589583166552663e-05), 
    KDL::Vector(-7.4854704516246142e-06, -0.094828458019149575, 6.0280991680177773e-05));
  chain.addSegment(KDL::Segment(KDL::Joint(KDL::Joint::RotZ), frame_5));
  
  //wrist_2_link -> wrist_3_link
  KDL::Frame frame_6 = KDL::Frame(
    KDL::Rotation::RPY(1.5711021393370046, 3.1415926535897931, -3.1415895986226663), 
    KDL::Vector(7.7972928769669332e-05, 0.082726855807926242, 2.5298910863894832e-05));
  chain.addSegment(KDL::Segment(KDL::Joint(KDL::Joint::RotZ), frame_6));
  
  //wrist_3_link -> tool0
  chain.addSegment(KDL::Segment(KDL::Joint(KDL::Joint::RotZ),
        KDL::Frame::DH_Craig1989(0,0,0,0)));
  
  return chain;
}

/*	Callback for reading joint_states values.
*/
bool initialized = false;
bool joint_received = false;
sensor_msgs::msg::JointState joints;
void get_joint_states(const sensor_msgs::msg::JointState::SharedPtr data) {
    if (initialized) {
        joints.position[0] = data->position[5]; // shoulder_pan_joint
        joints.position[1] = data->position[0]; // shoulder_lift_joint
        joints.position[2] = data->position[1]; // elbow_joint
        joints.position[3] = data->position[2]; // wrist_1_joint
        joints.position[4] = data->position[3]; // wrist_2_joint
        joints.position[5] = data->position[4]; // wrist_3_joint
        joint_received = true;
    } else {
    for (int i = 0; i < 6; i++) {
          joints.position.push_back(0.0);
    }
    }
    initialized = true;
}


/*	Initialize the joint positions with a non-zero value to be used in the solvers.
*/
void initialize_joints(KDL::JntArray & _jointpositions, int _nj, float _init) {
      for (int i = 0; i < _nj; ++i)
            _jointpositions(i) = _init;
}


/*	Initialize a joint command point.
*/
void initialize_points(trajectory_msgs::msg::JointTrajectoryPoint & _pt, int _nj, float _init) {
      for (int i = 0; i < _nj; ++i)
            _pt.positions.push_back(_init);
}


/* 	bound the joint values to be between -pi to pi 
*/
void eval_points(trajectory_msgs::msg::JointTrajectoryPoint & _point, KDL::JntArray & _jointpositions, int _nj) {
    for (int i = 0; i < _nj; ++i){
        // ✅ FIXED: Proper joint angle wrapping to [-π, π] (same as lab3)
        while(_jointpositions(i) > M_PI)
            _jointpositions(i) -= 2*M_PI;
        while(_jointpositions(i) < -M_PI)
            _jointpositions(i) += 2*M_PI;
        _point.positions[i] = _jointpositions(i);
    }
}

// ✅ STEP 1: Add variables to store current robot pose
double current_z = 0.6339;      // Will be updated from robot
double current_roll = -3.05884642965;   // Will be updated from robot
double current_pitch = 0.047404526993;  // Will be updated from robot
double current_yaw = -2.20335164461;    // Will be updated from robot
bool pose_initialized = false;   // Track if we got current pose

// for lab 4 callback function
double targ_x = 0.0;
double targ_y = 0.0;
double targ_z = 0.0;   // Z from ur5_homography (depth + 0.15 m above hand)
bool target_updated = false;

void get_point_real(const geometry_msgs::msg::Twist::SharedPtr _data){
    if(initialized){
        targ_x = _data->linear.x;
        targ_y = _data->linear.y;
        targ_z = _data->linear.z;
        target_updated = true;

        RCLCPP_INFO(rclcpp::get_logger("ik"),
                   "New target received: X=%.4f, Y=%.4f, Z=%.4f", targ_x, targ_y, targ_z);
    }
}

// ✅ ADD: Function to convert radians to degrees
double rad_to_deg(double rad) {
    return rad * 180.0 / M_PI;
}

int main(int argc, char * argv[]) {
    // Define the kinematic chain related.
    KDL::Chain chain = LWR();
    KDL::ChainFkSolverPos_recursive fksolver = KDL::ChainFkSolverPos_recursive(chain);
    KDL::ChainIkSolverVel_pinv iksolverv = KDL::ChainIkSolverVel_pinv(chain);
    KDL::ChainIkSolverPos_NR iksolver(chain, fksolver, iksolverv, 100, 1e-6);
    unsigned int nj = chain.getNrOfJoints();
    KDL::JntArray jointpositions = KDL::JntArray(nj);
    initialize_joints(jointpositions, nj, 0.2);
    geometry_msgs::msg::Twist xyz;
    KDL::Frame cartpos;

    // Define the ros2 node related.
      rclcpp::init(argc, argv);
      auto node = rclcpp::Node::make_shared("ik");
      int loop_freq = 10;
      float dt = (float) 1 / loop_freq;
      rclcpp::Rate loop_rate(loop_freq);
    auto tf_broadcaster = std::make_shared<tf2_ros::TransformBroadcaster>(node);

    auto cmd_pub = node->create_publisher<trajectory_msgs::msg::JointTrajectory>("/scaled_joint_trajectory_controller/joint_trajectory", 10);
    auto jointStates_sub = node->create_subscription<sensor_msgs::msg::JointState>("/joint_states", 10, get_joint_states);
    auto xyzrpy_pub = node->create_publisher<geometry_msgs::msg::Twist>("/robot/worldpos", 10);
    // 
    auto point_real_sub = node->create_subscription<geometry_msgs::msg::Twist>("/move_with_homography", 5, get_point_real);

      // Define trajectory point.
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      initialize_points(pt, nj, 0.0);

    trajectory_msgs::msg::JointTrajectory joint_cmd;
      joint_cmd.joint_names.push_back("shoulder_pan_joint");
      joint_cmd.joint_names.push_back("shoulder_lift_joint");
      joint_cmd.joint_names.push_back("elbow_joint");
      joint_cmd.joint_names.push_back("wrist_1_joint");
      joint_cmd.joint_names.push_back("wrist_2_joint");
      joint_cmd.joint_names.push_back("wrist_3_joint");

    while(!joint_received && rclcpp::ok()){
        rclcpp::spin_some(node);
        loop_rate.sleep();
    }

    // ✅ ADD: Get current robot pose for Z, roll, pitch, yaw
    jointpositions(0) = joints.position[0];
    jointpositions(1) = joints.position[1];
    jointpositions(2) = joints.position[2];
    jointpositions(3) = joints.position[3];
    jointpositions(4) = joints.position[4];
    jointpositions(5) = joints.position[5];

    // ✅ ADD: Calculate current pose using forward kinematics
    KDL::Frame current_pose;
    int fk_ret = fksolver.JntToCart(jointpositions, current_pose);
    if (fk_ret >= 0) {
        current_z = current_pose.p[2];
        targ_z = current_z;  // seed targ_z so first command doesn't jump
        current_pose.M.GetRPY(current_roll, current_pitch, current_yaw);
        pose_initialized = true;

        RCLCPP_INFO(node->get_logger(), "Current robot pose captured:");
        RCLCPP_INFO(node->get_logger(), "Z=%.6f, Roll=%.6f, Pitch=%.6f, Yaw=%.6f",
                   current_z, current_roll, current_pitch, current_yaw);
    } else {
        RCLCPP_ERROR(node->get_logger(), "Failed to get current robot pose!");
    }

    // ✅ ADD: Track if goal is reached
    bool goal_reached = false;
    double position_tolerance = 0.01;  // 1cm tolerance

    while (rclcpp::ok()) {
        if (initialized) {
            bool kinematics_status;
            double roll, pitch, yaw, x, y, z;
            
            // Update current joint positions
            for (int i = 0; i < 6; i++) {
                jointpositions(i) = joints.position[i];
            }
            
            // ✅ REPLACE: The IK solving section in main loop with enhanced logging and safety
            if (target_updated && pose_initialized) {
                RCLCPP_INFO(node->get_logger(), "Processing new target...");
                
                // ✅ ADD: Print current joint angles (like lab3)
                RCLCPP_INFO(node->get_logger(), "Current robot joint angles:");
                for (int i = 0; i < nj; ++i) {
                    RCLCPP_INFO(node->get_logger(), "Current Joint %d: %.4f rad (%.2f deg)", 
                               i, jointpositions(i), rad_to_deg(jointpositions(i)));
                }
                
                // ✅ ADD: Get current pose from forward kinematics (like lab3)
                KDL::Frame current_pose_fk;
                int fk_ret = fksolver.JntToCart(jointpositions, current_pose_fk);
                
                if (fk_ret >= 0) {
                    double current_roll_fk, current_pitch_fk, current_yaw_fk;
                    current_pose_fk.M.GetRPY(current_roll_fk, current_pitch_fk, current_yaw_fk);
                    
                    RCLCPP_INFO(node->get_logger(), "Current robot pose from FK:");
                    RCLCPP_INFO(node->get_logger(), "Position: X=%.6f, Y=%.6f, Z=%.6f", 
                               current_pose_fk.p[0], current_pose_fk.p[1], current_pose_fk.p[2]);
                    RCLCPP_INFO(node->get_logger(), "Orientation: R=%.6f, P=%.6f, Y=%.6f", 
                               current_roll_fk, current_pitch_fk, current_yaw_fk);
                }
                
                KDL::Frame target_pt;
                KDL::JntArray jointpositions_new = KDL::JntArray(nj);
                
                // Use X,Y,Z from ur5_homography (depth-derived Z = hand_z + 0.15 m)
                // Clamp Z to a safe range to prevent the robot from hitting the table or going too high
                double safe_z = std::max(0.20, std::min(0.80, targ_z));
                target_pt.p[0] = targ_x;
                target_pt.p[1] = targ_y;
                target_pt.p[2] = safe_z;
                target_pt.M = KDL::Rotation::RPY(current_roll, current_pitch, current_yaw);
                // Orientation from current robot pose
                
                RCLCPP_INFO(node->get_logger(), "Target position: X=%.6f, Y=%.6f, Z=%.6f", 
                           target_pt.p[0], target_pt.p[1], target_pt.p[2]);
                RCLCPP_INFO(node->get_logger(), "Target orientation: R=%.6f, P=%.6f, Y=%.6f", 
                           current_roll, current_pitch, current_yaw);
                
                // ✅ FIXED: Use current joint positions as initial guess (like lab3)
                int ret = iksolver.CartToJnt(jointpositions, target_pt, jointpositions_new);
                
                if (ret >= 0) {
                    RCLCPP_INFO(node->get_logger(), "✓ IK solution found!");
                    RCLCPP_INFO(node->get_logger(), "IK return code: %d", ret);
                    
                    // ✅ ADD: Print target joint angles (like lab3)
                    RCLCPP_INFO(node->get_logger(), "Target joint angles:");
                    for (int i = 0; i < nj; ++i) {
                        RCLCPP_INFO(node->get_logger(), "Target Joint %d: %.4f rad (%.2f deg)", 
                                   i, jointpositions_new(i), rad_to_deg(jointpositions_new(i)));
                    }
                    
                    // ✅ ADD: Check joint movements and safety (like lab3)
                    RCLCPP_INFO(node->get_logger(), "Joint movements (target - current):");
                    bool large_movement = false;
                    for (int i = 0; i < nj; ++i) {
                        double movement = jointpositions_new(i) - jointpositions(i);
                        
                        // Wrap movement to [-π, π] to get shortest path
                        while (movement > M_PI) movement -= 2*M_PI;
                        while (movement < -M_PI) movement += 2*M_PI;
                        
                        RCLCPP_INFO(node->get_logger(), "Joint %d movement: %.4f rad (%.2f deg)", 
                                   i, movement, rad_to_deg(movement));
                        
                        // ✅ SAFETY CHECK: Flag if any joint moves more than 90 degrees
                        if (abs(movement) > M_PI/2) {  // 90 degrees = π/2 radians
                            large_movement = true;
                            RCLCPP_WARN(node->get_logger(), "⚠️ Joint %d large movement: %.2f deg", 
                                       i, rad_to_deg(movement));
                        }
                    }
                    
                    if (large_movement) {
                        RCLCPP_WARN(node->get_logger(), "⚠️ Large joint movements detected - target may be unreachable!");
                        RCLCPP_WARN(node->get_logger(), "⚠️ Skipping movement for safety");
                        // Don't update trajectory for unsafe movements
                    } else {
                        RCLCPP_INFO(node->get_logger(), "✓ All joint movements within safe limits");
                        
                        // ✅ ADD: Apply joint bounds and print final values (like lab3)
                        eval_points(pt, jointpositions_new, nj);
                        
                        RCLCPP_INFO(node->get_logger(), "Final bounded joint values:");
                        for (int i = 0; i < nj; ++i) {
                            RCLCPP_INFO(node->get_logger(), "Final Joint %d: %.4f rad (%.2f deg)", 
                                       i, pt.positions[i], rad_to_deg(pt.positions[i]));
                        }
                        
                        pt.time_from_start = rclcpp::Duration::from_seconds(2.0);
                        
                        // Update trajectory
                        joint_cmd.points.clear();
                        joint_cmd.points.push_back(pt);
                        joint_cmd.header.stamp = node->now();
                        
                        RCLCPP_INFO(node->get_logger(), "✓ Trajectory updated - robot will move");
                    }
                    
                } else {
                    RCLCPP_ERROR(node->get_logger(), "❌ IK solution failed!");
                    RCLCPP_ERROR(node->get_logger(), "IK return code: %d", ret);
                }
                
                target_updated = false;  // Reset flag
                RCLCPP_INFO(node->get_logger(), "=== Target processing complete ===");
            }
            
            // ✅ EXISTING: Forward kinematics debugging code (unchanged)
            kinematics_status = fksolver.JntToCart(jointpositions, cartpos);
            if (kinematics_status >= 0) {
                xyz.linear.x = cartpos.p[0];
                xyz.linear.y = cartpos.p[1];
                xyz.linear.z = cartpos.p[2];
                cartpos.M.GetRPY(roll, pitch, yaw);
                xyz.angular.x = roll;
                xyz.angular.y = pitch;
                xyz.angular.z = yaw;

                geometry_msgs::msg::TransformStamped t;
                t.header.stamp = node->now();
                t.header.frame_id = "base_link";
                t.child_frame_id = "tool_from_kdl";
                t.transform.translation.x = cartpos.p[0];
                t.transform.translation.y = cartpos.p[1];
                t.transform.translation.z = cartpos.p[2];
                tf2::Quaternion tool_orientation;
                tool_orientation.setRPY(roll, pitch, yaw);
                t.transform.rotation.x = tool_orientation.x();
                t.transform.rotation.y = tool_orientation.y();
                t.transform.rotation.z = tool_orientation.z();
                t.transform.rotation.w = tool_orientation.w();
                tf_broadcaster->sendTransform(t);
            }
            
            // ✅ EXISTING: Publish trajectory (unchanged)
            if (move_to_target && !joint_cmd.points.empty()) {
                joint_cmd.header.stamp = node->now();
                cmd_pub->publish(joint_cmd);
            }
            xyzrpy_pub->publish(xyz);
        }
        
        // Check if robot reached target position
        if (!joint_cmd.points.empty() && !goal_reached) {
            // Check if all joints are close to target
            bool all_close = true;
            for (int i = 0; i < nj; ++i) {
                double diff = abs(joint_cmd.points[0].positions[i] - jointpositions(i));
                if (diff > 0.05) {  // 0.05 rad = ~3 degrees tolerance
                    all_close = false;
                    break;
                }
            }
            
            if (all_close) {
                goal_reached = true;
                RCLCPP_INFO(node->get_logger(), "Goal reached.");
                // Do NOT clear joint_cmd — keep publishing to hold position smoothly
            }
        }

        // Reset goal_reached when new target arrives
        if (target_updated) {
            goal_reached = false;
            // ... rest of IK solving
        }
        
        loop_rate.sleep();
        rclcpp::spin_some(node);     
    } 
    rclcpp::shutdown();
    return 0;
}