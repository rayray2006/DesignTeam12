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
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/msg/transform_stamped.hpp>

using namespace std;
using namespace KDL;

// KDL chain definition
KDL::Chain LWR() {
  KDL::Chain chain;

  //base_link -> shoulder_link
  KDL::Frame frame_1 = KDL::Frame(
    KDL::Rotation::RPY(0, 0, M_PI),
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

// Callback for reading joint_states values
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

// Initialize the joint positions with a non-zero value to be used in the solvers
void initialize_joints(KDL::JntArray & _jointpositions, int _nj, float _init) {
  for (int i = 0; i < _nj; ++i)
    _jointpositions(i) = _init;
}

// Initialize a joint command point
void initialize_points(trajectory_msgs::msg::JointTrajectoryPoint & _pt, int _nj, float _init) {
  for (int i = 0; i < _nj; ++i)
    _pt.positions.push_back(_init);
}

// Loads the joint space points (_jointpositions) to be sent as a command to the robot (_point)
// Also wraps joint angles to [-π, π]
void eval_points(trajectory_msgs::msg::JointTrajectoryPoint & _point, KDL::JntArray & _jointpositions, int _nj) {
  for (int i = 0; i < _nj; ++i) {
    while (_jointpositions(i) > M_PI)  _jointpositions(i) -= 2*M_PI;
    while (_jointpositions(i) < -M_PI) _jointpositions(i) += 2*M_PI;
    _point.positions[i] = _jointpositions(i);
  }
}

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("ik");

  // TF listener for hand_palm lookup
  tf2_ros::Buffer tf_buffer(node->get_clock());
  tf2_ros::TransformListener tf_listener(tf_buffer);

  // 10 Hz loop = 0.1 second delay between hand_palm checks
  const int loop_freq = 10;
  rclcpp::Rate loop_rate(loop_freq);

  auto tf_broadcaster = std::make_shared<tf2_ros::TransformBroadcaster>(node);

  auto cmd_pub = node->create_publisher<trajectory_msgs::msg::JointTrajectory>(
      "/scaled_joint_trajectory_controller/joint_trajectory", 10);
  auto jointStates_sub = node->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", 10, get_joint_states);
  auto xyzrpy_pub = node->create_publisher<geometry_msgs::msg::Twist>(
      "/robot/worldpos", 10);

  // KDL kinematics setup
  KDL::Chain chain = LWR();
  KDL::ChainFkSolverPos_recursive fksolver(chain);
  KDL::ChainIkSolverVel_pinv iksolverv(chain);
  KDL::ChainIkSolverPos_NR iksolver(chain, fksolver, iksolverv, 100, 1e-6);
  unsigned int nj = chain.getNrOfJoints();

  KDL::JntArray jointpositions(nj);
  KDL::JntArray jointpositions_new(nj);
  initialize_joints(jointpositions, nj, 0.2);

  geometry_msgs::msg::Twist xyz;
  KDL::Frame cartpos;
  KDL::Frame target_pt;

  // Trajectory message setup
  trajectory_msgs::msg::JointTrajectoryPoint pt;
  initialize_points(pt, nj, 0.0);

  trajectory_msgs::msg::JointTrajectory joint_cmd;
  joint_cmd.joint_names = {
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"
  };
  joint_cmd.points.push_back(pt);

  // Wait until the first /joint_states message is received
  RCLCPP_INFO(node->get_logger(), "Waiting for /joint_states...");
  while (!joint_received && rclcpp::ok()) {
    rclcpp::spin_some(node);
    loop_rate.sleep();
  }

  // Seed IK solver with the current robot joint positions
  for (unsigned int i = 0; i < nj; ++i)
    jointpositions(i) = joints.position[i];

  RCLCPP_INFO(node->get_logger(),
    "Joint states received. Starting hand_palm tracking at %d Hz (%.1f s delay).",
    loop_freq, 1.0 / loop_freq);

  // Main loop: continuously look for hand_palm TF and track it
  while (rclcpp::ok()) {
    rclcpp::spin_some(node);

    if (!initialized) {
      loop_rate.sleep();
      continue;
    }

    // Update current joint positions from latest /joint_states
    for (unsigned int i = 0; i < nj; ++i)
      jointpositions(i) = joints.position[i];

    // Forward kinematics: compute and publish current TCP pose
    if (fksolver.JntToCart(jointpositions, cartpos) >= 0) {
      double roll, pitch, yaw;
      cartpos.M.GetRPY(roll, pitch, yaw);

      xyz.linear.x  = cartpos.p[0];
      xyz.linear.y  = cartpos.p[1];
      xyz.linear.z  = cartpos.p[2];
      xyz.angular.x = roll;
      xyz.angular.y = pitch;
      xyz.angular.z = yaw;
      xyzrpy_pub->publish(xyz);

      // Broadcast tool_from_kdl TF frame
      geometry_msgs::msg::TransformStamped t;
      t.header.stamp    = node->now();
      t.header.frame_id = "base_link";
      t.child_frame_id  = "tool_from_kdl";
      t.transform.translation.x = cartpos.p[0];
      t.transform.translation.y = cartpos.p[1];
      t.transform.translation.z = cartpos.p[2];
      tf2::Quaternion q;
      q.setRPY(roll, pitch, yaw);
      t.transform.rotation.x = q.x();
      t.transform.rotation.y = q.y();
      t.transform.rotation.z = q.z();
      t.transform.rotation.w = q.w();
      tf_broadcaster->sendTransform(t);
    }

    // Try to look up hand_palm in the TF tree
    try {
      auto ht = tf_buffer.lookupTransform("base_link", "hand_palm", tf2::TimePointZero);

      // Target position from hand_palm TF
      KDL::Vector target_pos(ht.transform.translation.x,
                             ht.transform.translation.y,
                             ht.transform.translation.z);

      // Proportional controller: take 10% of remaining Cartesian distance per step.
      // This forces a straight-line Cartesian path and keeps joint deltas small,
      // avoiding the table-collision issue from large joint-space jumps.
      const double alpha = 0.10;
      KDL::Vector delta = target_pos - cartpos.p;
      double dist = delta.Norm();

      RCLCPP_INFO(node->get_logger(),
        "hand_palm: x=%.3f y=%.3f z=%.3f | TCP dist=%.3fm",
        target_pos.x(), target_pos.y(), target_pos.z(), dist);

      // Dead zone: don't send tiny jitter commands when already at target
      if (dist > 0.01) {
        KDL::Vector step_pos = cartpos.p + alpha * delta;
        target_pt.p = step_pos;
        target_pt.p[1] = target_pt.p[1] - 0.005; // add an offset in the y direction
        target_pt.p[2] = target_pt.p[2] + 0.03; // add an offset in the z direction
        target_pt.M = cartpos.M;  // maintain current end-effector orientation

        int ret = iksolver.CartToJnt(jointpositions, target_pt, jointpositions_new);
        if (ret >= 0) {
          eval_points(joint_cmd.points[0], jointpositions_new, nj);
          joint_cmd.header.stamp = node->now();
          // Give the robot 0.2s per step; loop runs every 0.1s so motion is smooth
          joint_cmd.points[0].time_from_start = rclcpp::Duration::from_seconds(0.5);
          cmd_pub->publish(joint_cmd);
          RCLCPP_INFO(node->get_logger(),
            "Step published: TCP x=%.3f y=%.3f z=%.3f (%.1f%% of %.3fm remaining)",
            step_pos.x(), step_pos.y(), step_pos.z(), alpha * 100.0, dist);
        } else {
          RCLCPP_WARN(node->get_logger(), "IK failed (code=%d), skipping publish.", ret);
        }
      } else {
        RCLCPP_INFO(node->get_logger(), "At target (dist=%.4fm), holding.", dist);
      }

    } catch (const tf2::TransformException &ex) {
      RCLCPP_WARN(node->get_logger(),
        "No hand_palm TF found, waiting... (%s)", ex.what()); 
    }

    loop_rate.sleep();
  }

  rclcpp::shutdown();
  return 0;
}
