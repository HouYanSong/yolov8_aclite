#include "yolov8Infer.h"
#include <algorithm>

YOLOv8Detector::YOLOv8Detector(const char *modelPath, const int32_t modelWidth, const int32_t modelHeight, 
const int32_t numChannels, const int32_t numAnchors, const int32_t numClasses, 
const float conf_threshold, const float nms_threshold, const int32_t deviceId)
                             : aclResource_(new AclLiteResource(deviceId, ""))
{
    this->channel = 3;
    this->modelWidth = modelWidth;
    this->modelHeight = modelHeight;
    this->numChannels = numChannels;
    this->numAnchors = numAnchors;
    this->numClasses = numClasses;
    this->conf_threshold = conf_threshold;
    this->nms_threshold = nms_threshold;
    // Initialize resource
    ret = aclResource_->Init();
    if (ret != 0) {
        ACLLITE_LOG_ERROR("resource init failed, errorCode is %d", ret);
        throw std::runtime_error("resource init failed");
    }
    ret = aclrtGetRunMode(&runMode_);
    if (ret != 0) {
        ACLLITE_LOG_ERROR("get runMode failed, errorCode is %d", ret);
        throw std::runtime_error("get runMode failed");
    }
    // load model from file
    ret = model_.Init(modelPath);
    if (ret != 0) {
        ACLLITE_LOG_ERROR("model init failed, errorCode is %d", ret);
        throw std::runtime_error("model init failed");
    }
    // Calculate required memory size
    dataSize = modelWidth * modelHeight * 3 * sizeof(float);
    // Allocate device memory
    aclRet = acldvppMalloc(&deviceBuffer_, dataSize);
    if (aclRet != ACL_SUCCESS) {
        ACLLITE_LOG_ERROR("Malloc device memory failed, errorCode is %d", aclRet);
        throw std::runtime_error("Malloc device memory failed");
    }
    // Create input using device memory address
    ret = model_.CreateInput(deviceBuffer_, dataSize);
    if (ret != 0) {
        ACLLITE_LOG_ERROR("CreateInput failed, errorCode is %d", ret);
        acldvppFree(deviceBuffer_);
        throw std::runtime_error("CreateInput failed");
    }
    // Allocate temporary host memory
    imageBytes = (float*)malloc(channel * modelWidth * modelHeight * sizeof(float));
    memset(imageBytes, 0, channel * modelWidth * modelHeight * sizeof(float));
}

void YOLOv8Detector::preProcess(cv::Mat &image)
{
    this->imageWidth = image.cols;
    this->imageHeight = image.rows;
    cv::resize(image, image_resized, cv::Size(modelWidth, modelHeight));
    // Convert HWC format to CHW format, and apply normalization
    cv::dnn::blobFromImage(image_resized, blob, stdRgb, 
                           cv::Size(modelWidth, modelHeight), 
                           cv::Scalar(meanRgb[0], meanRgb[1], meanRgb[2]), 
                           true, false, CV_32F);
    memcpy(imageBytes, blob.ptr<float>(), dataSize);
    // Copy data to device memory
    aclRet = aclrtMemcpy(deviceBuffer_, dataSize, imageBytes, dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if (aclRet != ACL_SUCCESS) {
        ACLLITE_LOG_ERROR("Copy image data to device failed, errorCode is %d", aclRet);
        acldvppFree(deviceBuffer_);
        throw std::runtime_error("Copy image data to device failed");
    }
}

void YOLOv8Detector::inference()
{
    // inference
    std::vector<InferenceOutput> inferOutputs;
    ret = model_.Execute(inferOutputs);
    if (ret != ACL_SUCCESS) {
        ACLLITE_LOG_ERROR("execute model failed, errorCode is %d", ret);
        acldvppFree(deviceBuffer_);
        throw std::runtime_error("execute model failed");
    }
    float *rawData = static_cast<float *>(inferOutputs[0].data.get());
    output = cv::Mat(numChannels, numAnchors, CV_32F, rawData);
    output = output.t();
}

float clamp_T(float value, float low, float high) {
    if (value < low) return low;
    if (high < value) return high;
    return value;
}

void YOLOv8Detector::postProcess(std::vector<Result> &objects)
{
    std::vector<cv::Rect> bboxes;
    std::vector<float> scores;
    std::vector<int> labels;
    std::vector<int> indices;
    // Calculate scaling ratios
    float m_ratio_w = 1.f / (static_cast<float>(modelWidth) / static_cast<float>(imageWidth));
    float m_ratio_h = 1.f / (static_cast<float>(modelHeight) / static_cast<float>(imageHeight));
    // Get all the YOLO proposals
    for (int i = 0; i < numAnchors; i++) {
        auto rowPtr = output.row(i).ptr<float>();
        auto bboxesPtr = rowPtr;
        auto scoresPtr = rowPtr + 4;
        auto maxSPtr = std::max_element(scoresPtr, scoresPtr + numClasses);
        float score = *maxSPtr;
        if (score > conf_threshold) {
            float x = *bboxesPtr++;
            float y = *bboxesPtr++;
            float w = *bboxesPtr++;
            float h = *bboxesPtr;
            float x0 = clamp_T((x - 0.5f * w) * m_ratio_w, 0.f, static_cast<float>(imageWidth));
            float y0 = clamp_T((y - 0.5f * h) * m_ratio_h, 0.f, static_cast<float>(imageHeight));
            float x1 = clamp_T((x + 0.5f * w) * m_ratio_w, 0.f, static_cast<float>(imageWidth));
            float y1 = clamp_T((y + 0.5f * h) * m_ratio_h, 0.f, static_cast<float>(imageHeight));
            int label = maxSPtr - scoresPtr;
            cv::Rect_<float> bbox;
            bbox.x = x0;
            bbox.y = y0;
            bbox.width = x1 - x0;
            bbox.height = y1 - y0;
            bboxes.push_back(bbox);
            labels.push_back(label);
            scores.push_back(score);
        }
    }
    // Run NMS
    cv::dnn::NMSBoxes(bboxes, scores, conf_threshold, nms_threshold, indices);
    // Choose the top k detections
    int cnt = 0;
    for (auto& chosenIdx : indices) {
        if (cnt >= TOP_K) {
            break;
        }
        Result obj{};
        obj.probability = scores[chosenIdx];
        obj.label = labels[chosenIdx];
        obj.rect = bboxes[chosenIdx];
        objects.push_back(obj);
        cnt += 1;
    }
}

void YOLOv8Detector::drawObjectLabels(cv::Mat& frame, const std::vector<STrack> &output_stracks) {
    for (int i = 0; i < output_stracks.size(); i++)
    {
        int track_id = output_stracks[i].track_id;
        int class_id = output_stracks[i].label;
        float conf = output_stracks[i].score;
        std::vector<float> tlwh = output_stracks[i].tlwh;   
        float x {tlwh[0]}, y {tlwh[1]}, w {tlwh[2]}, h {tlwh[3]};
        int colorIndex = class_id % COLOR_LIST.size(); 
        cv::Scalar color = cv::Scalar(COLOR_LIST[colorIndex][0],
                                        COLOR_LIST[colorIndex][1],
                                        COLOR_LIST[colorIndex][2]);
        float meanColor = cv::mean(color)[0];
        cv::Scalar txtColor;
        if (meanColor > 0.5)
            txtColor = cv::Scalar(0, 0, 0);
        else
            txtColor = cv::Scalar(255, 255, 255);
        char text[256];
        sprintf(text, "%s-%d %.1f%%", CLASS_NAMES[class_id].c_str(), track_id, conf * 100);
        int baseLine = 0;
        cv::Size labelSize = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.35 * scale, scale, &baseLine);
        cv::Scalar txt_bk_color = color * 0.7 * 255;
        cv::rectangle(frame, cv::Rect(x, y, w, h), color * 255, scale + 1);
        cv::rectangle(frame, cv::Rect(cv::Point(x, y), cv::Size(labelSize.width, labelSize.height + baseLine)),
                        txt_bk_color, -1);
        cv::putText(frame, text, cv::Point(x, y + labelSize.height), cv::FONT_HERSHEY_SIMPLEX, 0.35 * scale, 
                    txtColor, scale);
    }
}

YOLOv8Detector::~YOLOv8Detector()
{
    model_.DestroyResource();
    if (deviceBuffer_ != nullptr) 
    {
        acldvppFree(deviceBuffer_);
        deviceBuffer_ = nullptr;
    }
    if (imageBytes != nullptr) 
    {
        free(imageBytes);
        imageBytes = nullptr;
    }
    aclResource_->Release();
    delete aclResource_;
    aclResource_ = nullptr;
}