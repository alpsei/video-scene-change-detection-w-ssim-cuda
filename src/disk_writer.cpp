#include "../include/disk_writer.h"
#include <omp.h>
#include <utmpx.h>
#include <string>
#include <iostream>

void DiskWriter::save_frame_asenkron(const cv::Mat& kare, int frame_no) {
    cv::Mat asenkron_kare = kare.clone();
    int asenkron_frame_no = frame_no;

    #pragma omp task firstprivate(asenkron_kare, asenkron_frame_no) untied
    {
        std::string dosya_adi = "sahne_degisimi_frame_" + std::to_string(asenkron_frame_no) + ".jpg";
        cv::imwrite(dosya_adi, asenkron_kare);
        
        #pragma omp critical
        {
            std::cout << ">>> [CPU Core: " << sched_getcpu() << "] Frame " << asenkron_frame_no << " diske yazildi." << std::endl;
        }
    }
}