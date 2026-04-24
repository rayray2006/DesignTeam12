#include <rclcpp/rclcpp.hpp>
#include <image_transport/image_transport.hpp>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include "opencv2/imgcodecs.hpp"
#include <iostream>

using namespace cv;
using namespace std;

static const std::string OPENCV_WINDOW = "Image window";

int thresh = 100;
Mat src_gray;
int countour_detection = 1; // 1 if countour detection; 0 otherwise
int laserFollow = 1;        // 1 if laser follow; 0 otherwise

int iLowH = 75;
int iHighH = 96;

int iLowS = 75;
int iHighS = 157;

int iLowV = 114;
int iHighV = 240;

int iLastX = 1;
int iLastY = 1;

class ImageConverter : public rclcpp::Node
{
  image_transport::Publisher image_pub_;
  image_transport::Subscriber image_sub_;
  bool trackbars_created_; 

public:
  ImageConverter()
      : Node("cv_node"), trackbars_created_(false) 
  {
    image_pub_ = image_transport::create_publisher(this, "/image_converter/output_video");
    image_sub_ = image_transport::create_subscription(
        this, "/camera/camera/color/image_raw",
        std::bind(&ImageConverter::imageCb, this, std::placeholders::_1), "raw");

    cv::namedWindow(OPENCV_WINDOW);
    cv::namedWindow("Control", WINDOW_AUTOSIZE);
    
    createTrackbar("LowH", "Control", &iLowH, 179);   // Hue (0 - 179)
    createTrackbar("HighH", "Control", &iHighH, 179);
    createTrackbar("LowS", "Control", &iLowS, 255);   // Saturation (0 - 255)
    createTrackbar("HighS", "Control", &iHighS, 255);
    createTrackbar("LowV", "Control", &iLowV, 255);   // Value (0 - 255)
    createTrackbar("HighV", "Control", &iHighV, 255);
    
    trackbars_created_ = true;
    
    RCLCPP_INFO(this->get_logger(), "HSV Tuning Tool initialized");
    RCLCPP_INFO(this->get_logger(), "Adjust trackbars in 'Control' window to tune HSV values");
    RCLCPP_INFO(this->get_logger(), "Press 'ESC' to exit and print final values");
  }

  ~ImageConverter()
  {
    // Print final HSV values on exit
    RCLCPP_INFO(this->get_logger(), "=== FINAL HSV VALUES ===");
    RCLCPP_INFO(this->get_logger(), "iLowH = %d;  iHighH = %d;", iLowH, iHighH);
    RCLCPP_INFO(this->get_logger(), "iLowS = %d;  iHighS = %d;", iLowS, iHighS);
    RCLCPP_INFO(this->get_logger(), "iLowV = %d;  iHighV = %d;", iLowV, iHighV);
    RCLCPP_INFO(this->get_logger(), "Copy these values to your laser following code!");
    
    cv::destroyWindow(OPENCV_WINDOW);
    cv::destroyWindow("Control");
  }

  void imageCb(const sensor_msgs::msg::Image::ConstSharedPtr &msg)
  {
    cv_bridge::CvImagePtr cv_ptr;
    try
    {
      cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    }
    catch (cv_bridge::Exception &e)
    {
      RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
      return;
    }

    cv::resize(cv_ptr->image, cv_ptr->image, cv::Size(), 0.5, 0.5); // resize image

    
    Mat imgHSV;
    cvtColor(cv_ptr->image, imgHSV, COLOR_BGR2HSV); //Convert the captured frame from BGR to HSV
    Mat imgThresholded;
    inRange(imgHSV, Scalar(iLowH, iLowS, iLowV), Scalar(iHighH, iHighS, iHighV), imgThresholded); //Threshold the image

    //morphological opening (removes small objects from the foreground)
    erode(imgThresholded, imgThresholded, getStructuringElement(MORPH_ELLIPSE, Size(5, 5)));
    dilate(imgThresholded, imgThresholded, getStructuringElement(MORPH_ELLIPSE, Size(5, 5)));

    //morphological closing (removes small holes from the foreground)
    dilate(imgThresholded, imgThresholded, getStructuringElement(MORPH_ELLIPSE, Size(5, 5)));
    erode(imgThresholded, imgThresholded, getStructuringElement(MORPH_ELLIPSE, Size(5, 5)));

    // Show current HSV values on the image
    putText(imgThresholded,
            "H:" + to_string(iLowH) + "-" + to_string(iHighH) +
            " S:" + to_string(iLowS) + "-" + to_string(iHighS) +
            " V:" + to_string(iLowV) + "-" + to_string(iHighV), 
            Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255), 1);

    // Update GUI Window
    cv::imshow(OPENCV_WINDOW, imgThresholded);
    cv::waitKey(3);

    int key = waitKey(1);
    if (key == 27) // ESC key
    {
      RCLCPP_INFO(this->get_logger(), "ESC key pressed - exiting...");
      rclcpp::shutdown();
    }
    else if (key == 's' || key == 'S') // 'S' key to save values
    {
      RCLCPP_INFO(this->get_logger(), "Current HSV values:");
      RCLCPP_INFO(this->get_logger(), "H: %d-%d, S: %d-%d, V: %d-%d", 
                 iLowH, iHighH, iLowS, iHighS, iLowV, iHighV);
    }
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto ic = std::make_shared<ImageConverter>();
  rclcpp::spin(ic);
  rclcpp::shutdown();
  return 0;
}