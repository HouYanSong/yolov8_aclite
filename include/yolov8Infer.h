#pragma once
#include <opencv2/opencv.hpp>
#include "AclLiteUtils.h"
#include "AclLiteImageProc.h"
#include "AclLiteResource.h"
#include "AclLiteError.h"
#include "AclLiteModel.h"
#include "BYTETracker.h"

const static std::vector<std::string> CLASS_NAMES = {"pedestrian", "people", "bicycle", "car", "van", 
                                                     "truck", "tricycle", "awning-tricycle", "bus", "motor"};

const static std::vector<std::vector<float>> COLOR_LIST = {
        {1, 1, 1},
        {0.098, 0.325, 0.850},
        {0.125, 0.694, 0.929},
        {0.556, 0.184, 0.494},
        {0.188, 0.674, 0.466},
        {0.933, 0.745, 0.301},
        {0.184, 0.078, 0.635},
        {0.300, 0.300, 0.300},
        {0.600, 0.600, 0.600},
        {0.000, 0.000, 1.000},

};

struct Result {
    // The object class.
    int label{};
    // The detection's confidence probability.
    float probability{};
    // The object bounding box rectangle.
    cv::Rect_<float> rect;
};

class YOLOv8Detector
{
private:
    AclLiteResource *aclResource_ {nullptr};
    aclrtRunMode runMode_;
    AclLiteModel model_;
    AclLiteError ret;
    aclError aclRet;
    void *deviceBuffer_ {nullptr};
    float *imageBytes {nullptr};
    int32_t imageWidth;
    int32_t imageHeight;
    int32_t modelWidth;
    int32_t modelHeight;
    int32_t channel;
    size_t dataSize;
    int32_t numChannels;
    int32_t numAnchors;
    int32_t numClasses;
    int32_t TOP_K {1000};
    float conf_threshold;
    float nms_threshold;
    float meanRgb[3] {0, 0, 0};
    float stdRgb {1 / 255.0f};
    unsigned int scale = 1;
    cv::Mat image_resized;
    cv::Mat output;
    cv::Mat blob;
public:
    YOLOv8Detector(const char *modelPath, const int32_t modelWidth, const int32_t modelHeight, 
    const int32_t numChannels, const int32_t numAnchors, const int32_t numClasses, 
    const float conf_threshold, const float nms_threshold, const int32_t deviceId);
    void preProcess(cv::Mat &image);
    void inference();
    void postProcess(std::vector<Result> &objects);
    void drawObjectLabels(cv::Mat& frame, const std::vector<STrack> &output_stracks);
    ~YOLOv8Detector();
};