#include <rclcpp/rclcpp.hpp>
#include <stdio.h>
#include <stdlib.h>
#include <geometry_msgs/msg/twist.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>
#include <std_msgs/msg/u_int8.hpp>
#include <std_msgs/msg/bool.hpp>

#include <ReflexxesAPI.h>
#include <RMLPositionFlags.h>
#include <RMLPositionInputParameters.h>
#include <RMLPositionOutputParameters.h>

#include "opencv2/opencv.hpp"

#define CYCLE_TIME_IN_SECONDS                   0.005
#define NUMBER_OF_DOFS                          6

trajectory_msgs::msg::JointTrajectory plan;
bool plan_available = false;
bool rob_pos_received = false;
int number_of_points = 0;

geometry_msgs::msg::Twist rob_pos;

double init_x, init_y, init_z, init_roll, init_pitch, init_yaw;
bool init_pos_received = false;
bool initial_point_reached = false; 

trajectory_msgs::msg::JointTrajectory error;
bool error_received = false; 

void get_pos(const geometry_msgs::msg::Twist::SharedPtr _data){
    rob_pos = *_data;
    rob_pos_received = true;
    if (!init_pos_received) {
        init_x = _data->linear.x;
        init_y = _data->linear.y;
        init_z = _data->linear.z;
        init_roll = _data->angular.x;
        if (init_roll > 0) {
            init_roll = init_roll - M_PI * 2;
        }
        init_pitch = _data->angular.y;
        init_yaw = _data->angular.z;
        init_pos_received = true;
    }
}

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("reflexx_traj");

    bool external_plan = false;
    node->declare_parameter("external_plan", false);
    node->get_parameter("external_plan", external_plan);

    int loop_freq = 10;
    float dt = (float) 10 / loop_freq;
    rclcpp::Rate loop_rate(loop_freq);

    // 1. Publisher for sending geometry_msgs::msg::Twist at topic "/reftraj"
    auto reflexxes_pub = node->create_publisher<geometry_msgs::msg::Twist>("/reftraj", 1);
    // 2. Subscriber of the robot position "/robot/worldpos/" with the callback function get_pos
    auto pos_sub = node->create_subscription<geometry_msgs::msg::Twist>(
        "/robot/worldpos", 1, get_pos);

    geometry_msgs::msg::Twist ref;

    // ********************************************************************
    // Variable declarations and definitions

    int                         ResultValue                 =   0       ;

    ReflexxesAPI                *RML                        =   NULL    ;

    RMLPositionInputParameters  *IP                         =   NULL    ;

    RMLPositionOutputParameters *OP                         =   NULL    ;

    RMLPositionFlags            Flags                                   ;
    
    // ********************************************************************
    // Creating all relevant objects of the Type II Reflexxes Motion Library

    RML =   new ReflexxesAPI(                   NUMBER_OF_DOFS
                                            ,   CYCLE_TIME_IN_SECONDS   );

    IP  =   new RMLPositionInputParameters(     NUMBER_OF_DOFS          );

    OP  =   new RMLPositionOutputParameters(    NUMBER_OF_DOFS          );

    // initialize the current position
    while (!init_pos_received && rclcpp::ok()) {
        loop_rate.sleep();
        rclcpp::spin_some(node);
    }
    IP->CurrentPositionVector->VecData[0] = init_x;
    IP->CurrentPositionVector->VecData[1] = init_y;
    IP->CurrentPositionVector->VecData[2] = init_z;
    IP->CurrentPositionVector->VecData[3] = init_roll;
    IP->CurrentPositionVector->VecData[4] = init_pitch;
    IP->CurrentPositionVector->VecData[5] = init_yaw;

    if (external_plan) {
        // External plan handling (not implemented in this solution)
    } else {
        // initializing the solver for producing the trajectories with position, vel, acc and their constraints
        double vel_max = 0.1; 
        double acc_max = 0.25;
        double jer_max = 0.5;

        IP->CurrentVelocityVector->VecData      [0] =    0.0      ;
        IP->CurrentVelocityVector->VecData      [1] =    0.0      ;
        IP->CurrentVelocityVector->VecData      [2] =    0.0      ;
        IP->CurrentVelocityVector->VecData      [3] =    0.0      ;
        IP->CurrentVelocityVector->VecData      [4] =    0.0      ;
        IP->CurrentVelocityVector->VecData      [5] =    0.0      ;

        IP->CurrentAccelerationVector->VecData  [0] =    0.0      ;
        IP->CurrentAccelerationVector->VecData  [1] =    0.0      ;
        IP->CurrentAccelerationVector->VecData  [2] =    0.0      ;
        IP->CurrentAccelerationVector->VecData  [3] =    0.0      ;
        IP->CurrentAccelerationVector->VecData  [4] =    0.0      ;
        IP->CurrentAccelerationVector->VecData  [5] =    0.0      ;

        IP->MaxVelocityVector->VecData          [0] =    vel_max      ;
        IP->MaxVelocityVector->VecData          [1] =    vel_max      ;
        IP->MaxVelocityVector->VecData          [2] =    vel_max      ;
        IP->MaxVelocityVector->VecData          [3] =    vel_max      ;
        IP->MaxVelocityVector->VecData          [4] =    vel_max      ;
        IP->MaxVelocityVector->VecData          [5] =    vel_max      ;

        IP->MaxAccelerationVector->VecData      [0] =    acc_max      ;
        IP->MaxAccelerationVector->VecData      [1] =    acc_max      ;
        IP->MaxAccelerationVector->VecData      [2] =    acc_max      ;
        IP->MaxAccelerationVector->VecData      [3] =    acc_max      ;
        IP->MaxAccelerationVector->VecData      [4] =    acc_max      ;
        IP->MaxAccelerationVector->VecData      [5] =    acc_max      ;

        IP->MaxJerkVector->VecData              [0] =    jer_max      ;
        IP->MaxJerkVector->VecData              [1] =    jer_max      ;
        IP->MaxJerkVector->VecData              [2] =    jer_max      ;
        IP->MaxJerkVector->VecData              [3] =    jer_max      ;
        IP->MaxJerkVector->VecData              [4] =    jer_max      ;
        IP->MaxJerkVector->VecData              [5] =    jer_max      ;

        //setting the target velocity and positions
        IP->TargetPositionVector->VecData       [0] =    init_x-0.10    ;
        IP->TargetPositionVector->VecData       [1] =   init_y-0.05     ;
        IP->TargetPositionVector->VecData       [2] =    init_z+0.15     ;
        IP->TargetPositionVector->VecData       [3] =   init_roll     ;
        IP->TargetPositionVector->VecData       [4] =   init_pitch   ;
        IP->TargetPositionVector->VecData       [5] =    init_yaw    ;

        IP->TargetVelocityVector->VecData       [0] =    0.0       ;
        IP->TargetVelocityVector->VecData       [1] =    0.0       ;
        IP->TargetVelocityVector->VecData       [2] =    0.0       ;
        IP->TargetVelocityVector->VecData       [3] =    0.0       ;
        IP->TargetVelocityVector->VecData       [4] =    0.0       ;
        IP->TargetVelocityVector->VecData       [5] =    0.0       ;

        //determine which Degrees of freedom should be calculated
        IP->SelectionVector->VecData            [0] =   true        ;
        IP->SelectionVector->VecData            [1] =   true        ;
        IP->SelectionVector->VecData            [2] =   true        ;
        IP->SelectionVector->VecData            [3] =   true        ;
        IP->SelectionVector->VecData            [4] =   true        ;
        IP->SelectionVector->VecData            [5] =   true        ;
    }

    // ********************************************************************
    // Starting the control loop
    bool target_reached = false;

    while(rclcpp::ok() && !target_reached){

        if (ResultValue != ReflexxesAPI::RML_FINAL_STATE_REACHED){
            // Calling the Reflexxes OTG algorithm
            ResultValue =   RML->RMLPosition(*IP, OP, Flags);

            if (ResultValue < 0) {
                printf("An error occurred (%d).\n", ResultValue );
                break;
            }

            // Feed the output values of the current control cycle back to input values of the next control cycle
            *IP->CurrentPositionVector      =   *OP->NewPositionVector      ;
            *IP->CurrentVelocityVector      =   *OP->NewVelocityVector      ;
            *IP->CurrentAccelerationVector  =   *OP->NewAccelerationVector  ;

            ref.linear.x = IP->CurrentPositionVector->VecData[0];
            ref.linear.y = IP->CurrentPositionVector->VecData[1];
            ref.linear.z = IP->CurrentPositionVector->VecData[2];
            ref.angular.x = IP->CurrentPositionVector->VecData[3];
            ref.angular.y = IP->CurrentPositionVector->VecData[4];
            ref.angular.z = IP->CurrentPositionVector->VecData[5];

            reflexxes_pub->publish(ref);
        } else {
            // Target reached - stop publishing
            target_reached = true;
            RCLCPP_INFO(node->get_logger(), "Target reached! Stopping trajectory generation.");
        }
        
        loop_rate.sleep();
        rclcpp::spin_some(node);
    }
    delete  RML         ;
    delete  IP          ;
    delete  OP          ;

    rclcpp::shutdown();
    exit(EXIT_SUCCESS);
}
