#include <rclcpp/rclcpp.hpp>
#include <stdio.h>
#include <stdlib.h>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>  // ✅ ADD: For PoseStamped
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/bool.hpp>
#include <cmath>  // ✅ ADD: For atan2, asin functions

#include <ReflexxesAPI.h>
#include <RMLPositionFlags.h>
#include <RMLPositionInputParameters.h>
#include <RMLPositionOutputParameters.h>

#include "opencv2/opencv.hpp"

//*************************************************************************
// defines

#define CYCLE_TIME_IN_SECONDS                   0.005
#define NUMBER_OF_DOFS                          6

trajectory_msgs::msg::JointTrajectory plan;
bool plan_available = false;
bool rob_pos_received = false;
int number_of_points = 0;

double vel_max = 0.1; 
double acc_max = 0.25;
double jer_max = 0.5;

// ✅ Dynamic target values (set from initial pose)
double target_Z, target_roll, target_pitch, target_yaw;

// ✅ UPDATED: Use PoseStamped instead of Twist
geometry_msgs::msg::PoseStamped rob_pos;

double init_x, init_y, init_z, init_roll, init_pitch, init_yaw;
bool init_pos_received = false;
bool initial_point_reached = false; 

trajectory_msgs::msg::JointTrajectory error;
bool error_received = false; 

// ✅ UPDATED: Function to handle PoseStamped with quaternion to RPY conversion
void get_tcp_pose(const geometry_msgs::msg::PoseStamped::SharedPtr _data){
    rob_pos = *_data;
    rob_pos_received = true;
    
    if (!init_pos_received) {
        // ✅ Get position from PoseStamped
        init_x = _data->pose.position.x;
        init_y = _data->pose.position.y;
        init_z = _data->pose.position.z;
        
        // ✅ Convert quaternion to RPY (Roll, Pitch, Yaw)
        double qx = _data->pose.orientation.x;
        double qy = _data->pose.orientation.y;
        double qz = _data->pose.orientation.z;
        double qw = _data->pose.orientation.w;
        
        // ✅ Quaternion to Euler conversion
        init_roll = atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy));
        init_pitch = asin(2.0 * (qw * qy - qz * qx));
        init_yaw = atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
        
        init_pos_received = true;
        
        RCLCPP_INFO(rclcpp::get_logger("reflexx_traj"), "📍 Initial TCP pose received:");
        RCLCPP_INFO(rclcpp::get_logger("reflexx_traj"), "   Position: X=%.3f, Y=%.3f, Z=%.3f", 
                   init_x, init_y, init_z);
        RCLCPP_INFO(rclcpp::get_logger("reflexx_traj"), "   Orientation: Roll=%.3f, Pitch=%.3f, Yaw=%.3f", 
                   init_roll, init_pitch, init_yaw);
    }
}

// ✅ HELPER: Function to get current robot position in XYZ RPY format
void get_current_robot_pose(double &x, double &y, double &z, double &roll, double &pitch, double &yaw) {
    if (rob_pos_received) {
        x = rob_pos.pose.position.x;
        y = rob_pos.pose.position.y;
        z = rob_pos.pose.position.z;
        
        // Convert current quaternion to RPY
        double qx = rob_pos.pose.orientation.x;
        double qy = rob_pos.pose.orientation.y;
        double qz = rob_pos.pose.orientation.z;
        double qw = rob_pos.pose.orientation.w;
        
        roll = atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy));
        pitch = asin(2.0 * (qw * qy - qz * qx));
        yaw = atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
    }
}

void get_plan(const trajectory_msgs::msg::JointTrajectory::SharedPtr _data){
    plan = *_data;
    plan_available = true;
    number_of_points = plan.points.size();
}

void initialize_plan(RMLPositionInputParameters  *_IP){
    _IP->CurrentVelocityVector->VecData      [0] =    0     ;
    _IP->CurrentVelocityVector->VecData      [1] =    0      ;
    _IP->CurrentVelocityVector->VecData      [2] =    0      ;
    _IP->CurrentVelocityVector->VecData      [3] =    0      ;
    _IP->CurrentVelocityVector->VecData      [4] =    0      ;
    _IP->CurrentVelocityVector->VecData      [5] =    0      ;

    _IP->CurrentAccelerationVector->VecData  [0] =    0      ;
    _IP->CurrentAccelerationVector->VecData  [1] =    0      ;
    _IP->CurrentAccelerationVector->VecData  [2] =    0      ;
    _IP->CurrentAccelerationVector->VecData  [3] =    0      ;
    _IP->CurrentAccelerationVector->VecData  [4] =    0      ;
    _IP->CurrentAccelerationVector->VecData  [5] =    0      ;

    _IP->MaxVelocityVector->VecData          [0] =    vel_max      ;
    _IP->MaxVelocityVector->VecData          [1] =    vel_max      ;
    _IP->MaxVelocityVector->VecData          [2] =    vel_max      ;
    _IP->MaxVelocityVector->VecData          [3] =    vel_max      ;
    _IP->MaxVelocityVector->VecData          [4] =    vel_max      ;
    _IP->MaxVelocityVector->VecData          [5] =    vel_max      ;

    _IP->MaxAccelerationVector->VecData      [0] =    acc_max      ;
    _IP->MaxAccelerationVector->VecData      [1] =    acc_max      ;
    _IP->MaxAccelerationVector->VecData      [2] =    acc_max      ;
    _IP->MaxAccelerationVector->VecData      [3] =    acc_max      ;
    _IP->MaxAccelerationVector->VecData      [4] =    acc_max      ;
    _IP->MaxAccelerationVector->VecData      [5] =    acc_max      ;

    _IP->MaxJerkVector->VecData              [0] =    jer_max      ;
    _IP->MaxJerkVector->VecData              [1] =    jer_max      ;
    _IP->MaxJerkVector->VecData              [2] =    jer_max      ;
    _IP->MaxJerkVector->VecData              [3] =    jer_max      ;
    _IP->MaxJerkVector->VecData              [4] =    jer_max      ;
    _IP->MaxJerkVector->VecData              [5] =    jer_max      ;

    //setting the target velocity and positions
    _IP->TargetPositionVector->VecData       [0] =   plan.points[0].positions[0] ;
    _IP->TargetPositionVector->VecData       [1] =   plan.points[0].positions[1] ;
    _IP->TargetPositionVector->VecData       [2] =   target_Z        ;
    _IP->TargetPositionVector->VecData       [3] =   target_roll     ;
    _IP->TargetPositionVector->VecData       [4] =   target_pitch    ;
    _IP->TargetPositionVector->VecData       [5] =   target_yaw      ;

    _IP->TargetVelocityVector->VecData       [0] =   plan.points[0].velocities[0]       ;
    _IP->TargetVelocityVector->VecData       [1] =   plan.points[0].velocities[1]       ;
    _IP->TargetVelocityVector->VecData       [2] =   plan.points[0].velocities[2]       ;
    _IP->TargetVelocityVector->VecData       [3] =   plan.points[0].velocities[3]       ;
    _IP->TargetVelocityVector->VecData       [4] =   plan.points[0].velocities[4]       ;
    _IP->TargetVelocityVector->VecData       [5] =   plan.points[0].velocities[5]       ;

    //determine which Degrees of freedom should be calculated
    for (int i = 0; i < 6; ++i)
        _IP->SelectionVector->VecData[i] = true;
}

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("reflexx_traj");

    bool external_plan = false;
    node->declare_parameter("external_plan", false);
    node->get_parameter("external_plan", external_plan);

    int loop_freq = 200;
    float dt = (float) 1/loop_freq;
    rclcpp::Rate loop_rate(loop_freq);

    auto reflexxes_pub = node->create_publisher<geometry_msgs::msg::Twist>("/reftraj", 1);
    
    // ✅ UPDATED: Subscribe to tcp_pose_broadcaster/pose instead of /robot/worldpos
    auto tcp_pose_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/tcp_pose_broadcaster/pose", 1, get_tcp_pose);
    
    auto plan_sub = node->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        "/plan", 1, get_plan);

    geometry_msgs::msg::Twist ref;

    int ResultValue = 0;
    ReflexxesAPI *RML = new ReflexxesAPI(NUMBER_OF_DOFS, CYCLE_TIME_IN_SECONDS);
    RMLPositionInputParameters *IP = new RMLPositionInputParameters(NUMBER_OF_DOFS);
    RMLPositionOutputParameters *OP = new RMLPositionOutputParameters(NUMBER_OF_DOFS);
    RMLPositionFlags Flags;

    // ✅ Wait for initial TCP pose
    RCLCPP_INFO(node->get_logger(), "🔄 Waiting for initial TCP pose from /tcp_pose_broadcaster/pose...");
    while (!init_pos_received && rclcpp::ok()) {
        loop_rate.sleep();
        rclcpp::spin_some(node);
    }
    
    // ✅ SET: Target orientation from initial robot pose
    target_Z = init_z;          
    target_roll = init_roll;    
    target_pitch = init_pitch;  
    target_yaw = init_yaw;      
    
    RCLCPP_INFO(node->get_logger(), "🎯 Using initial TCP pose as target orientation:");
    RCLCPP_INFO(node->get_logger(), "   Z=%.3f, Roll=%.3f, Pitch=%.3f, Yaw=%.3f", 
               target_Z, target_roll, target_pitch, target_yaw);

    IP->CurrentPositionVector->VecData[0] = init_x;
    IP->CurrentPositionVector->VecData[1] = init_y;
    IP->CurrentPositionVector->VecData[2] = init_z;
    IP->CurrentPositionVector->VecData[3] = init_roll;
    IP->CurrentPositionVector->VecData[4] = init_pitch;
    IP->CurrentPositionVector->VecData[5] = init_yaw;

    if (external_plan) {
        RCLCPP_INFO(node->get_logger(), "🔄 Waiting for external plan...");
        while (!plan_available && rclcpp::ok()) {
            loop_rate.sleep();
            rclcpp::spin_some(node);
        }
        initialize_plan(IP);
        RCLCPP_INFO(node->get_logger(), "✅ External plan loaded with %d waypoints", number_of_points);
    } else {
        // initializing the solver for producing the trajectories with position, vel, acc and their constraints
        double vel_max = 0.1; 
        double acc_max = 0.25;
        double jer_max = 0.5;

        for (int i = 0; i < 6; ++i) {
            IP->CurrentVelocityVector->VecData[i] = 0.0;
            IP->CurrentAccelerationVector->VecData[i] = 0.0;
            IP->MaxVelocityVector->VecData[i] = vel_max;
            IP->MaxAccelerationVector->VecData[i] = acc_max;
            IP->MaxJerkVector->VecData[i] = jer_max;
            IP->TargetVelocityVector->VecData[i] = 0.0;
            IP->SelectionVector->VecData[i] = true;
        }
        IP->TargetPositionVector->VecData[0] = init_x;
        IP->TargetPositionVector->VecData[1] = init_y;
        IP->TargetPositionVector->VecData[2] = init_z;
        IP->TargetPositionVector->VecData[3] = init_roll;
        IP->TargetPositionVector->VecData[4] = init_pitch;
        IP->TargetPositionVector->VecData[5] = init_yaw;
    }

    // ✅ Main trajectory execution loop
    int ctr = 1;
    while (rclcpp::ok()) {
        ResultValue = RML->RMLPosition(*IP, OP, Flags);

        if (ResultValue < 0) {
            printf("An error occurred (%d).\n", ResultValue );
            break;
        }

        // ✅ Position tolerance check for waypoint completion
        double position_tolerance = 0.02;  // 2cm tolerance
        if (external_plan && rob_pos_received) {
            double current_x, current_y, current_z, current_roll, current_pitch, current_yaw;
            get_current_robot_pose(current_x, current_y, current_z, current_roll, current_pitch, current_yaw);
            
            double target_x = IP->TargetPositionVector->VecData[0];
            double target_y = IP->TargetPositionVector->VecData[1];
            
            double distance = sqrt(pow(current_x - target_x, 2) + pow(current_y - target_y, 2));
            
            // If close enough, consider waypoint reached
            if (distance < position_tolerance) {
                ResultValue = ReflexxesAPI::RML_FINAL_STATE_REACHED;
                RCLCPP_INFO(node->get_logger(), "⭐ Waypoint reached by proximity! Distance: %.4f m", distance);
            }
        }

        // ✅ Waypoint transition logic
        if (ResultValue == ReflexxesAPI::RML_FINAL_STATE_REACHED && external_plan) {
            int next_wp = ctr % number_of_points;
            
            RCLCPP_INFO(node->get_logger(), "🎯 REACHED WAYPOINT %d: X=%.3f, Y=%.3f", 
                       (ctr-1) % number_of_points, 
                       plan.points[(ctr-1) % number_of_points].positions[0],
                       plan.points[(ctr-1) % number_of_points].positions[1]);
            
            // ✅ Setup next target position
            IP->TargetPositionVector->VecData[0] = plan.points[next_wp].positions[0];
            IP->TargetPositionVector->VecData[1] = plan.points[next_wp].positions[1];
            IP->TargetPositionVector->VecData[2] = target_Z;
            IP->TargetPositionVector->VecData[3] = target_roll;
            IP->TargetPositionVector->VecData[4] = target_pitch;
            IP->TargetPositionVector->VecData[5] = target_yaw;

            // ✅ Update current position from robot feedback
            if (rob_pos_received) {
                double current_x, current_y, current_z, current_roll, current_pitch, current_yaw;
                get_current_robot_pose(current_x, current_y, current_z, current_roll, current_pitch, current_yaw);
                
                IP->CurrentPositionVector->VecData[0] = current_x;
                IP->CurrentPositionVector->VecData[1] = current_y;
                IP->CurrentPositionVector->VecData[2] = current_z;
                IP->CurrentPositionVector->VecData[3] = current_roll;
                IP->CurrentPositionVector->VecData[4] = current_pitch;
                IP->CurrentPositionVector->VecData[5] = current_yaw;
            }

            // ✅ Reset velocities and accelerations for new trajectory
            for (int i = 0; i < 6; i++) {
                IP->CurrentVelocityVector->VecData[i] = 0.0;
                IP->CurrentAccelerationVector->VecData[i] = 0.0;
            }

            RCLCPP_INFO(node->get_logger(), "🔄 MOVING TO NEXT WAYPOINT %d: X=%.3f, Y=%.3f", 
                       next_wp, plan.points[next_wp].positions[0], plan.points[next_wp].positions[1]);
            
            ctr++;
        }

        // ✅ Always update trajectory state
        *IP->CurrentPositionVector      =   *OP->NewPositionVector      ;
        *IP->CurrentVelocityVector      =   *OP->NewVelocityVector      ;
        *IP->CurrentAccelerationVector  =   *OP->NewAccelerationVector  ;

        // ✅ Always publish reference trajectory
        ref.linear.x = IP->CurrentPositionVector->VecData[0];
        ref.linear.y = IP->CurrentPositionVector->VecData[1];
        ref.linear.z = IP->CurrentPositionVector->VecData[2];
        ref.angular.x = IP->CurrentPositionVector->VecData[3];
        ref.angular.y = IP->CurrentPositionVector->VecData[4];
        ref.angular.z = IP->CurrentPositionVector->VecData[5];

        reflexxes_pub->publish(ref);

        loop_rate.sleep();
        rclcpp::spin_some(node);
    }

    delete  RML;
    delete  IP;
    delete  OP;

    rclcpp::shutdown();
    exit(EXIT_SUCCESS);
}