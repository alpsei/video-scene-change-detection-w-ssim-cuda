#include "../include/disk_writer.h"
#include <omp.h>
#include <utmpx.h>
#include <string>
#include <iostream>

void DiskWriter::save_frame_asenkron(const cv::Mat& kare, int frame_no) {
    cv::Mat asenkron_kare = kare.clone();
    
    #pragma omp task firstprivate(asenkron_kare, frame_no) untied
    {
        std::string dosya_adi = "sahne_degisimi_frame_" + std::to_string(frame_no) + ".jpg";
        cv::imwrite(dosya_adi, asenkron_kare);
        
        #pragma omp critical
        {
            std::cout << ">>> [CPU Core: " << sched_getcpu() << "] Frame " << frame_no << " diske yazildi." << std::endl;
        }
    }
}