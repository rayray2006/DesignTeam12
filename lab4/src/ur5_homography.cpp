#include <rclcpp/rclcpp.hpp>
#include <image_transport/image_transport.hpp>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include "opencv2/imgcodecs.hpp"
#include <iostream>
#include "opencv2/opencv.hpp"
#include "opencv2/dnn.hpp"
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <math.h>
#include <cmath>
#include <limits>

using namespace cv;
using namespace std;
using namespace cv_bridge;

Mat h;
cv_bridge::CvImagePtr cv_ptr;

Mat img_raw;
int width, height;
bool initialized = false;

// Robot initial pose (captured once from /tcp_pose_broadcaster/pose)
double initial_Z, initial_roll, initial_pitch, initial_yaw;
bool initial_pose_received = false;
geometry_msgs::msg::PoseStamped robot_pose;

// Hand landmark model
cv::dnn::Net landmark_net;
bool models_loaded = false;

// Aligned depth image (640x480, 16UC1, mm)
cv::Mat depth_raw;
bool depth_initialized = false;

// Camera intrinsics (updated from /camera/camera/color/camera_info)
double color_fx = 608.049, color_fy = 607.676, color_cx = 317.781, color_cy = 249.502;
bool camera_info_received = false;

void get_robot_pose(const geometry_msgs::msg::PoseStamped::SharedPtr _data) {
    robot_pose = *_data;

    if (!initial_pose_received) {
        initial_Z = _data->pose.position.z;

        double qx = _data->pose.orientation.x;
        double qy = _data->pose.orientation.y;
        double qz = _data->pose.orientation.z;
        double qw = _data->pose.orientation.w;

        initial_roll  = atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy));
        initial_pitch = asin(2.0  * (qw * qy - qz * qx));
        initial_yaw   = atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));

        initial_pose_received = true;
        RCLCPP_INFO(rclcpp::get_logger("ur5_homography"),
                    "Robot initial pose: Z=%.3f, R=%.3f, P=%.3f, Y=%.3f",
                    initial_Z, initial_roll, initial_pitch, initial_yaw);
    }
}

void get_img(const sensor_msgs::msg::Image::SharedPtr _data) {
    cv_ptr = cv_bridge::toCvCopy(_data, "rgb8");
    img_raw = cv_ptr->image;
    width  = _data->width;
    height = _data->height;
    initialized = true;
}

void get_depth(const sensor_msgs::msg::Image::SharedPtr _data) {
    cv_bridge::CvImagePtr p = cv_bridge::toCvCopy(_data, "16UC1");
    depth_raw = p->image.clone();
    depth_initialized = true;
}

void get_camera_info(const sensor_msgs::msg::CameraInfo::SharedPtr _data) {
    if (!camera_info_received) {
        color_fx = _data->k[0];
        color_fy = _data->k[4];
        color_cx = _data->k[2];
        color_cy = _data->k[5];
        camera_info_received = true;
        RCLCPP_INFO(rclcpp::get_logger("ur5_homography"),
                    "Camera intrinsics: fx=%.3f fy=%.3f cx=%.3f cy=%.3f",
                    color_fx, color_fy, color_cx, color_cy);
    }
}

// Run MediaPipe hand landmark model on full image.
// Returns pixel coords of landmark 9 (middle finger MCP = center of palm),
// or {-1,-1} if no hand detected (confidence < 0.5).
cv::Point2f runHandLandmarkDetection(const cv::Mat& img_rgb) {
    // Input: 224x224 RGB float32 normalized [0,1]; swapRB=false (already rgb8)
    cv::Mat blob = cv::dnn::blobFromImage(
        img_rgb, 1.0 / 255.0, cv::Size(224, 224), cv::Scalar(), false, false, CV_32F);
    landmark_net.setInput(blob);

    std::vector<std::string> out_names = landmark_net.getUnconnectedOutLayersNames();
    std::vector<cv::Mat> outputs;
    landmark_net.forward(outputs, out_names);

    // Log output names and shapes once for diagnostics
    static bool first_call = true;
    if (first_call) {
        first_call = false;
        for (size_t i = 0; i < outputs.size(); i++) {
            RCLCPP_INFO(rclcpp::get_logger("ur5_homography"),
                        "DNN output[%zu] name='%s' total=%zu",
                        i,
                        (i < out_names.size() ? out_names[i].c_str() : "?"),
                        outputs[i].total());
        }
    }

    // Find the landmark tensor (first output with total >= 63)
    // and the score tensor (first output with total == 1)
    cv::Mat landmarks_mat, score_mat;
    for (auto& out : outputs) {
        if (out.total() >= 63 && landmarks_mat.empty())
            landmarks_mat = out;
        else if (out.total() == 1 && score_mat.empty())
            score_mat = out;
    }

    if (landmarks_mat.empty() || score_mat.empty()) return {-1.0f, -1.0f};
    if (score_mat.at<float>(0) < 0.5f) return {-1.0f, -1.0f};

    const float* d = landmarks_mat.ptr<float>();
    // Landmark 9 = middle finger MCP (center of palm), coordinates normalized [0,1]
    float px = d[9 * 3 + 0] * static_cast<float>(img_rgb.cols);
    float py = d[9 * 3 + 1] * static_cast<float>(img_rgb.rows);
    return {px, py};
}

// Project a color-image pixel to a full 3D point in robot base_link frame
// using aligned depth + TF2. Returns {NaN,NaN,NaN} if depth is unavailable
// or TF2 transform fails.
geometry_msgs::msg::Point computeHandWorldXYZ(float px, float py,
                                               const cv::Mat& depth_img,
                                               tf2_ros::Buffer& tf_buf,
                                               rclcpp::Logger logger) {
    geometry_msgs::msg::Point nan_pt;
    nan_pt.x = nan_pt.y = nan_pt.z = std::numeric_limits<double>::quiet_NaN();

    int ix = static_cast<int>(std::round(px));
    int iy = static_cast<int>(std::round(py));
    if (ix < 0 || ix >= depth_img.cols || iy < 0 || iy >= depth_img.rows)
        return nan_pt;

    uint16_t d_mm = depth_img.at<uint16_t>(iy, ix);
    if (d_mm == 0) {
        // Fallback: 5x5 neighborhood average
        uint32_t sum = 0;
        int cnt = 0;
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                int nx = ix + dx, ny = iy + dy;
                if (nx >= 0 && nx < depth_img.cols && ny >= 0 && ny < depth_img.rows) {
                    uint16_t v = depth_img.at<uint16_t>(ny, nx);
                    if (v > 0) { sum += v; cnt++; }
                }
            }
        }
        if (cnt == 0) return nan_pt;
        d_mm = static_cast<uint16_t>(sum / cnt);
    }

    double D = d_mm * 0.001;  // mm → m
    geometry_msgs::msg::PointStamped pt_cam, pt_base;
    pt_cam.header.frame_id = "camera_color_optical_frame";
    pt_cam.header.stamp    = rclcpp::Time(0);
    pt_cam.point.x = (px - color_cx) * D / color_fx;
    pt_cam.point.y = (py - color_cy) * D / color_fy;
    pt_cam.point.z = D;

    try {
        tf_buf.transform(pt_cam, pt_base, "base_link", tf2::durationFromSec(0.1));
    } catch (tf2::TransformException& ex) {
        static rclcpp::Clock warn_clock{RCL_SYSTEM_TIME};
        RCLCPP_WARN_THROTTLE(logger, warn_clock, 2000, "TF2 failed: %s", ex.what());
        return nan_pt;
    }
    return pt_base.point;
}

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("ur5_homography");

    int loop_freq = 10;
    rclcpp::Rate loop_rate(loop_freq);

    auto img_pub = node->create_publisher<sensor_msgs::msg::Image>("homography", 1);
    auto cam_sub = node->create_subscription<sensor_msgs::msg::Image>(
        "camera/camera/color/image_raw", 1, get_img);

    auto robot_pose_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/tcp_pose_broadcaster/pose", 1, get_robot_pose);

    // Homography: camera pixel coords → robot world XY (meters)
    vector<Point2f> world_corner;
    world_corner.push_back(Point2f(-0.06236f, -0.49599f));
    world_corner.push_back(Point2f(-0.10983f, -0.48766f));
    world_corner.push_back(Point2f(-0.18894f, -0.41821f));
    world_corner.push_back(Point2f(-0.09054f, -0.38382f));

    vector<Point2f> camera_corner;
    camera_corner.push_back(Point2f(623.0f, 293.0f));
    camera_corner.push_back(Point2f(681.0f, 362.0f));
    camera_corner.push_back(Point2f(678.0f, 608.0f));
    camera_corner.push_back(Point2f(447.0f, 472.0f));

    h = findHomography(camera_corner, world_corner, cv::RANSAC);

    // Wait for initial robot pose (provides fallback Z and orientation)
    RCLCPP_INFO(node->get_logger(), "Waiting for robot initial pose...");
    while (!initial_pose_received && rclcpp::ok()) {
        rclcpp::spin_some(node);
        loop_rate.sleep();
    }
    RCLCPP_INFO(node->get_logger(), "Robot pose received. Loading hand landmark model...");

    // Load MediaPipe hand landmark model via OpenCV DNN
    std::string pkg = ament_index_cpp::get_package_share_directory("lab4");
    std::string model_path = pkg + "/models/hand_landmark_full.onnx";
    // OpenCV 4.5 C++ uses readNetFromONNX; TFLite requires 4.7+
    // Use pre-converted ONNX (same outputs as the original .tflite)
    landmark_net = cv::dnn::readNetFromONNX(model_path);
    landmark_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    landmark_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    models_loaded = true;
    RCLCPP_INFO(node->get_logger(), "Hand landmark model loaded: %s", model_path.c_str());

    // Publisher to IK node
    auto hand_pub = node->create_publisher<geometry_msgs::msg::Twist>("/move_with_homography", 1);

    // Depth and camera info subscribers
    auto depth_sub = node->create_subscription<sensor_msgs::msg::Image>(
        "/camera/camera/aligned_depth_to_color/image_raw", 1, get_depth);
    auto cam_info_sub = node->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/camera/camera/color/camera_info", 1, get_camera_info);

    // TF2 for camera_color_optical_frame → base_link
    auto tf_buffer   = std::make_shared<tf2_ros::Buffer>(node->get_clock());
    auto tf_listener = std::make_shared<tf2_ros::TransformListener>(*tf_buffer, node);

    RCLCPP_INFO(node->get_logger(), "Hand tracking node ready. Waiting for hand...");

    // EMA smoothing state (alpha=0.2: heavy smoothing; raise toward 1.0 for faster response)
    const double EMA_ALPHA = 0.2;
    double smooth_x = std::numeric_limits<double>::quiet_NaN();
    double smooth_y = std::numeric_limits<double>::quiet_NaN();
    double smooth_z = std::numeric_limits<double>::quiet_NaN();

    while (rclcpp::ok()) {
        rclcpp::spin_some(node);
        if (!initialized || !models_loaded) {
            loop_rate.sleep();
            continue;
        }

        cv::Mat frame = img_raw.clone();
        cv::Point2f lm9 = runHandLandmarkDetection(frame);

        if (lm9.x < 0) {
            RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 1000,
                                 "No hand detected.");
            // Reset smoother so it doesn't carry stale state when hand reappears
            smooth_x = smooth_y = smooth_z = std::numeric_limits<double>::quiet_NaN();
            loop_rate.sleep();
            continue;
        }

        // Primary: depth + TF2 → full 3D hand position in base_link
        // Fallback: homography for XY, initial_Z for Z (when depth unavailable)
        double raw_x, raw_y, raw_z;
        if (depth_initialized) {
            auto hand_pt = computeHandWorldXYZ(
                lm9.x, lm9.y, depth_raw, *tf_buffer, node->get_logger());
            if (!std::isnan(hand_pt.x)) {
                raw_x = hand_pt.x;
                raw_y = hand_pt.y;
                raw_z = hand_pt.z + 0.15;
            } else {
                // Depth pixel invalid — fall back to homography
                std::vector<cv::Point2f> px_in{lm9}, world_xy;
                cv::perspectiveTransform(px_in, world_xy, h);
                raw_x = world_xy[0].x;
                raw_y = world_xy[0].y;
                raw_z = initial_Z;
            }
        } else {
            // No depth yet — fall back to homography
            std::vector<cv::Point2f> px_in{lm9}, world_xy;
            cv::perspectiveTransform(px_in, world_xy, h);
            raw_x = world_xy[0].x;
            raw_y = world_xy[0].y;
            raw_z = initial_Z;
        }

        // EMA low-pass filter to reduce jitter
        if (std::isnan(smooth_x)) {
            smooth_x = raw_x; smooth_y = raw_y; smooth_z = raw_z;  // seed on first detection
        } else {
            smooth_x = EMA_ALPHA * raw_x + (1.0 - EMA_ALPHA) * smooth_x;
            smooth_y = EMA_ALPHA * raw_y + (1.0 - EMA_ALPHA) * smooth_y;
            smooth_z = EMA_ALPHA * raw_z + (1.0 - EMA_ALPHA) * smooth_z;
        }

        // Publish target pose to IK node
        geometry_msgs::msg::Twist cmd;
        cmd.linear.x  = smooth_x;
        cmd.linear.y  = smooth_y;
        cmd.linear.z  = smooth_z;
        cmd.angular.x = initial_roll;
        cmd.angular.y = initial_pitch;
        cmd.angular.z = initial_yaw;
        hand_pub->publish(cmd);

        // Debug visualization: draw landmark 9 on image
        if (cv_ptr) {
            cv::Mat vis = frame.clone();
            cv::circle(vis,
                       cv::Point(static_cast<int>(lm9.x), static_cast<int>(lm9.y)),
                       8, cv::Scalar(0, 255, 0), cv::FILLED);
            cv_ptr->image = vis;
            img_pub->publish(*(cv_ptr->toImageMsg()));
        }

        loop_rate.sleep();
    }

    rclcpp::shutdown();
    return 0;
}
