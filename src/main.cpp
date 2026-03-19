#include "yolov8Infer.h"

int main()
{ 
    int32_t modelWidth {800}, modelHeight {800}, numChannels {14}, numAnchors {13125}, numClasses {10}, deviceId {0};
    float conf_threshold {0.45}, nms_threshold {0.55};
    std::unique_ptr<YOLOv8Detector> detector {new YOLOv8Detector {"best_m.om", 
    modelWidth, modelHeight, numChannels, numAnchors, numClasses, conf_threshold, nms_threshold, deviceId}};
    cv::VideoCapture capture("video/car.mp4");
    int fps = capture.get(cv::CAP_PROP_FPS);
    int width = capture.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = capture.get(cv::CAP_PROP_FRAME_HEIGHT);
    BYTETracker tracker(fps, 30);
    ACLLITE_LOG_INFO("Init ByteTrack Success");
    ACLLITE_LOG_INFO("Video Hidth: %d,  Video Height: %d", width, height);
    cv::VideoWriter writer("result.mp4", cv::VideoWriter::fourcc('a', 'v', 'c', '1'), fps, cv::Size(width, height));
    auto start = std::chrono::high_resolution_clock::now();
    cv::Mat frame;
    int frame_count = 0;
    while (capture.isOpened())
    {
        frame_count++;
        capture.read(frame);
        if (frame.empty())
            break;
        std::vector<Result> results;
        detector->preProcess(frame);
        detector->inference();
        detector->postProcess(results);
        std::vector<Object> objects;
        for (auto &result : results)
        {
            int class_id = result.label;
            float conf = result.probability;
            cv::Rect_<float> rect = result.rect;
            Object obj {rect, class_id, conf};
            objects.push_back(obj);
        }
        std::vector<STrack> output_stracks = tracker.update(objects);
        detector->drawObjectLabels(frame, output_stracks);
        auto end = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.f;
        if (elapsed > 1000)
        {
            ACLLITE_LOG_INFO("Time:%fms, FPS:%f, Frame Count:%d", elapsed, frame_count / (elapsed / 1000.0f), frame_count);
            start = std::chrono::high_resolution_clock::now();
            frame_count = 0;
        }
        writer.write(frame);
    }
    capture.release();
    writer.release();
    return 0;
}