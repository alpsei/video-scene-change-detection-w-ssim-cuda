#ifndef DISK_WRITER_H
#define DISK_WRITER_H

#include <opencv4/opencv2/opencv.hpp>

class DiskWriter {
public:
    static void save_frame_asenkron(const cv::Mat& kare, int frame_no);
};

#endif