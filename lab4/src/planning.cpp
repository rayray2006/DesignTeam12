#include <rclcpp/rclcpp.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <fstream>
#include <iostream>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>

using namespace std;
using namespace cv;

void check_files(ifstream& in_file, const string& in_name){
    if(!in_file.is_open()){
        cerr << "Cannot open trajectory file " << in_name << endl;
        exit(EXIT_FAILURE);
    }   
}

int main(int argc, char * argv[]){
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("planning");

    int loop_frequency = 1;
    rclcpp::Rate loop_rate(loop_frequency);

    auto plan_pub = node->create_publisher<trajectory_msgs::msg::JointTrajectory>("/plan", 10);
    trajectory_msgs::msg::JointTrajectory plan;
    trajectory_msgs::msg::JointTrajectoryPoint point;
    for (int i = 0; i < 6; ++i){
        point.positions.push_back(0.0);
        point.velocities.push_back(0.0);
        point.accelerations.push_back(0.0);
    }

    // Get the name of the trajectory parameter file and read it
    std::string plan_file_name;
    node->declare_parameter("plan_file_name", "plan1.txt");  // ✅ No leading slash
    node->get_parameter("plan_file_name", plan_file_name);

    // ✅ FIXED: Construct path with /traj/ subdirectory
    std::string package_share_dir = ament_index_cpp::get_package_share_directory("lab4");
    std::string full_path = package_share_dir + "/traj/" + plan_file_name;

    RCLCPP_INFO(node->get_logger(), "Looking for plan file: %s", full_path.c_str());

    ifstream plan_file(full_path.c_str(), ifstream::in);
    check_files(plan_file, full_path);
    string line;

    int ctr = 0;
    while(getline(plan_file, line)){
        // Skip empty lines
        if (line.empty()) continue;
        
        istringstream iss(line);

        if (ctr == 0){
            // ✅ FIXED: Skip text header properly
            RCLCPP_INFO(node->get_logger(), "Skipping header: %s", line.c_str());
            ctr++;
            continue;
        }
        
        // read the positions
        for (int i = 0; i < 6; ++i)
            iss >> point.positions[i];

        // read the velocities
        for (int i = 0; i < 6; ++i)
            iss >> point.velocities[i];
            
        // read the accelerations
        for (int i = 0; i < 6; ++i)
            iss >> point.accelerations[i];

        plan.points.push_back(point);
        
        RCLCPP_INFO(node->get_logger(), "Added waypoint %d: X=%.3f, Y=%.3f, Z=%.3f", 
                   ctr, point.positions[0], point.positions[1], point.positions[2]);
        ctr++;
    }

    plan_file.close();
    RCLCPP_INFO(node->get_logger(), "Successfully loaded %zu waypoints", plan.points.size());

    while(rclcpp::ok()){
        plan.header.stamp = node->now();
        plan_pub->publish(plan);

        rclcpp::spin_some(node);
        loop_rate.sleep();
    }
    rclcpp::shutdown();
    return 0;
}