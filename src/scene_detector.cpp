#include "../include/scene_detector.h"
#include "../include/cuda_kernels.h"
#include "../include/disk_writer.h"
#include <cuda_runtime.h>
#include <opencv4/opencv2/opencv.hpp>
#include <omp.h>
#include <iostream>
#include <string>

SceneDetector::SceneDetector(const std::string& video_path) : video_yolu(video_path) {}

int SceneDetector::detect_scenes() {
    int toplam_frame = 0;
    cv::VideoCapture cap(video_yolu);
    if(!cap.isOpened())
    {
        std::cout << "video acilmadi" << std::endl;
        return -1;
    }

    int genislik = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int yukseklik = cap.get(cv::CAP_PROP_FRAME_HEIGHT);

    size_t resim_boyutu = genislik * yukseklik * sizeof(unsigned char);
    size_t harita_boyutu = genislik * yukseklik * sizeof(float);

    unsigned char *d_onceki, *d_simdiki;
    float *d_ssim_haritasi;

    cudaMalloc(&d_onceki, resim_boyutu);
    cudaMalloc(&d_simdiki, resim_boyutu);
    cudaMalloc(&d_ssim_haritasi, harita_boyutu);

    float *h_ssim_haritasi = new float[genislik*yukseklik];

    cv::Mat kare, onceki_gri, simdiki_gri;
    cap >> kare;
    if(kare.empty()) {
        delete[] h_ssim_haritasi;
        cudaFree(d_onceki); cudaFree(d_simdiki); cudaFree(d_ssim_haritasi);
        return 0;
    }
    cv::cvtColor(kare, onceki_gri, cv::COLOR_BGR2GRAY);
    toplam_frame = 1;
    
    std::cout << "ilk sahne kaydediliyor. Frame No:"<<toplam_frame << std::endl;
    std::string ilk_dosya = "sahne_degisimi_frame_" + std::to_string(toplam_frame) + ".jpg";
    cudaMemcpy(d_onceki, onceki_gri.data, resim_boyutu, cudaMemcpyHostToDevice);
    cv::imwrite(ilk_dosya, kare);

    dim3 blocks(16, 16);
    dim3 grids((genislik + blocks.x - 1) / blocks.x, (yukseklik + blocks.y - 1) / blocks.y);
    std::cout << "----------------------------------------------------------" << std::endl;
    std::cout << "Blok Basina Thread:" << blocks.x << std::endl;
    std::cout << "Toplam Blok Sayisi:" << grids.x * grids.y << std::endl;
    std::cout << "Sahne basina toplam thread:" << (grids.x * grids.y) * (blocks.x * blocks.y) << std::endl;
    std::cout << "----------------------------------------------------------" << std::endl;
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
                run_ssim_kernel(d_onceki, d_simdiki, d_ssim_haritasi, genislik, yukseklik, grids, blocks);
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

    cudaFree(d_onceki);
    cudaFree(d_simdiki);
    cudaFree(d_ssim_haritasi);
    delete[] h_ssim_haritasi;

    return toplam_frame;
}