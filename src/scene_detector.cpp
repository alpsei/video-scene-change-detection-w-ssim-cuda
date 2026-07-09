#include "../include/scene_detector.h"
#include "../include/cuda_kernels.h"
#include "../include/disk_writer.h"
#include <cuda_runtime.h>
#include <opencv4/opencv2/opencv.hpp>
#include <omp.h>
#include <iostream>

SceneDetector::SceneDetector(const std::string& video_path) : video_yolu(video_path), h_ssim_haritasi(nullptr) {}

SceneDetector::~SceneDetector() {
    cudaFree(d_onceki);
    cudaFree(d_simdiki);
    cudaFree(d_ssim_haritasi);
    if(h_ssim_haritasi) delete[] h_ssim_haritasi;
}

int SceneDetector::detect_scenes() {
    cv::VideoCapture cap(video_yolu);
    if(!cap.isOpened()) {
        std::cerr << "video acilmadi" << std::endl;
        return -1;
    }

    genislik = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    yukseklik = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    resim_boyutu = genislik * yukseklik * sizeof(unsigned char);
    harita_boyutu = genislik * yukseklik * sizeof(float);

    cudaMalloc(&d_onceki, resim_boyutu);
    cudaMalloc(&d_simdiki, resim_boyutu);
    cudaMalloc(&d_ssim_haritasi, harita_boyutu);
    h_ssim_haritasi = new float[genislik * yukseklik];

    cv::Mat kare, onceki_gri, simdiki_gri;
    cap >> kare;
    if(kare.empty()) return 0;
    
    cv::cvtColor(kare, onceki_gri, cv::COLOR_BGR2GRAY);
    int toplam_frame = 1;
    
    std::cout << "ilk sahne kaydediliyor. Frame No:" << toplam_frame << std::endl;
    std::string ilk_dosya = "sahne_degisimi_frame_" + std::to_string(toplam_frame) + ".jpg";
    cudaMemcpy(d_onceki, onceki_gri.data, resim_boyutu, cudaMemcpyHostToDevice);
    cv::imwrite(ilk_dosya, kare);

    float onceki_ssim_skoru = 1.0f;
    cv::Mat ssim_matrisi(yukseklik, genislik, CV_32FC1, h_ssim_haritasi);

    omp_set_num_threads(20);

    #pragma omp parallel
    {
        #pragma omp single
        {
            while (true)
            {
                cap >> kare;
                if (kare.empty()) break;

                toplam_frame++;
                cv::cvtColor(kare, simdiki_gri, cv::COLOR_BGR2GRAY);
                cudaMemcpy(d_simdiki, simdiki_gri.data, resim_boyutu, cudaMemcpyHostToDevice);
                
                run_ssim_kernel(d_onceki, d_simdiki, d_ssim_haritasi, genislik, yukseklik);
                
                cudaMemcpy(h_ssim_haritasi, d_ssim_haritasi, harita_boyutu, cudaMemcpyDeviceToHost);

                cv::Scalar ort_ssim_scalar = cv::mean(ssim_matrisi);
                float ortalama_ssim = ort_ssim_scalar[0];

                if (ortalama_ssim < 0.75f && (onceki_ssim_skoru - ortalama_ssim) > 0.04f)
                {
                    std::cout << "Sahne degisti ve kaydedildi. Frame No: " << toplam_frame << " | SSIM Skoru: " << ortalama_ssim << std::endl;
                    DiskWriter::save_frame_asenkron(kare, toplam_frame);
                }
                onceki_ssim_skoru = ortalama_ssim;
                cudaMemcpy(d_onceki, d_simdiki, resim_boyutu, cudaMemcpyDeviceToDevice);
            }
        }
    }
    return toplam_frame;
}