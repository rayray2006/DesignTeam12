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
using namespace KDL;
// TODO: set move_to_target to false for retrieving current xyzrpy without moving the robot; or set move_to_target to true for executing desired motion. Please compile after making changes 
bool move_to_target = false;

KDL::Chain LWR() {
  KDL::Chain chain;
  
  // ✅ UPDATED: Using your actual UR5 kinematics data (same as working ik.cpp)
  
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
        // ✅ FIXED: Proper joint angle wrapping to [-π, π]
        while(_jointpositions(i) > M_PI)
            _jointpositions(i) -= 2*M_PI;
        while(_jointpositions(i) < -M_PI)
            _jointpositions(i) += 2*M_PI;
        _point.positions[i] = _jointpositions(i);
    }
}

bool ref_received = false;
geometry_msgs::msg::Twist refl;
void get_ref(const geometry_msgs::msg::Twist::SharedPtr data) {
    refl = *data;
    ref_received = true;
}

int main(int argc, char * argv[]) {
    // Define the kinematic chain related.
    KDL::Chain chain = LWR();
    KDL::ChainFkSolverPos_recursive fksolver = KDL::ChainFkSolverPos_recursive(chain);
    KDL::ChainIkSolverVel_pinv iksolverv = KDL::ChainIkSolverVel_pinv(chain);
    KDL::ChainIkSolverPos_NR iksolver(chain, fksolver, iksolverv, 100, 1e-6);
    unsigned int nj = chain.getNrOfJoints();
    KDL::JntArray jointpositions = KDL::JntArray(nj);
    KDL::JntArray jointpositions_new = KDL::JntArray(nj);
    initialize_joints(jointpositions, nj, 0.2);
    geometry_msgs::msg::Twist xyz;
    KDL::Frame cartpos;

    // Define the ros2 node related.
      rclcpp::init(argc, argv);
      auto node = rclcpp::Node::make_shared("reflexxes");
      int loop_freq = 10;
      float dt = (float) 1 / loop_freq;
      rclcpp::Rate loop_rate(loop_freq);
    auto tf_broadcaster = std::make_shared<tf2_ros::TransformBroadcaster>(node);

      // ✅ FIXED: Change publisher to correct topic name
      auto cmd_pub = node->create_publisher<trajectory_msgs::msg::JointTrajectory>("/scaled_joint_trajectory_controller/joint_trajectory", 10);
    auto jointStates_sub = node->create_subscription<sensor_msgs::msg::JointState>("/joint_states", 10, get_joint_states);
    auto xyzrpy_pub = node->create_publisher<geometry_msgs::msg::Twist>("/robot/worldpos", 10);
    auto ref_sub = node->create_subscription<geometry_msgs::msg::Twist>("/reftraj", 10, get_ref);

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

    jointpositions(0) = joints.position[0];
    jointpositions(1) = joints.position[1];
    jointpositions(2) = joints.position[2];
    jointpositions(3) = joints.position[3];
    jointpositions(4) = joints.position[4];
    jointpositions(5) = joints.position[5];

    eval_points(pt, jointpositions, nj);
    pt.time_from_start = rclcpp::Duration::from_seconds(5.0);
    joint_cmd.header.stamp = node->now();
    joint_cmd.points.push_back(pt);

      while (rclcpp::ok()) {
        if (initialized) {
            bool kinematics_status;
            double roll, pitch, yaw, x, y, z;
            for (int i = 0; i < 6; i++) {
                jointpositions(i) = joints.position[i];
            }
            
            if (ref_received) {
                cartpos.p[0] = refl.linear.x;
                cartpos.p[1] = refl.linear.y;
                cartpos.p[2] = refl.linear.z;
                cartpos.M = KDL::Rotation::RPY(refl.angular.x, refl.angular.y, refl.angular.z);
                int ret = iksolver.CartToJnt(jointpositions, cartpos, jointpositions_new);

                if (ret >= 0) {
                    move_to_target = true;
                } else {
                    move_to_target = false;
                    RCLCPP_WARN(node->get_logger(), "❌ IK solution failed - disabling robot movement");
                }

                eval_points(pt, jointpositions_new, nj);
                pt.time_from_start = rclcpp::Duration::from_seconds(dt);
                joint_cmd.points[0] = pt;
                joint_cmd.header.stamp = node->now();
                if(move_to_target){
                    cmd_pub->publish(joint_cmd);
                }
            }
            // Debugging code. echo "/robot/worldpos" in a terminal or watch "tool_from_kdl" in rviz. 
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
            xyzrpy_pub->publish(xyz);
        }
        loop_rate.sleep();
        rclcpp::spin_some(node);     
    } 
    rclcpp::shutdown();
    return 0;
}