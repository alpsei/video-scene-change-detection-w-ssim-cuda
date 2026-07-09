#include <iostream>
#include <stdio.h>
#include <math.h>
#include <opencv4/opencv2/opencv.hpp>
#include <opencv4/opencv2/videoio.hpp>
#include <chrono>
#include <thread>
#include <mutex>
#include <queue>
#include <condition_variable>
#include <omp.h>

#define C1 6.5025f
#define C2 58.5225f

__global__ void kernel(unsigned char* onceki_kare, unsigned char* simdiki_kare, float* ssim_haritasi, int genislik, int yukseklik)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    if(x < genislik && y < yukseklik)
    {
        float toplam_eski = 0.0f;
        float toplam_yeni = 0.0f;
        int sayac = 0;

        for(int i = 0; i<11; i++){
            for(int j=0; j<11; j++){
                int komsu_x = x + j;
                int komsu_y = y + i;

                if(komsu_x >= 0 && komsu_x < genislik && komsu_y >= 0 && komsu_y < yukseklik)
                {
                    int komsu_indeks = komsu_y * genislik + komsu_x;

                    toplam_eski += onceki_kare[komsu_indeks];
                    toplam_yeni += simdiki_kare[komsu_indeks];
                    sayac ++;
                }
            }
        }

        float ort_eski = toplam_eski / sayac;
        float ort_yeni = toplam_yeni / sayac;

        float varyans_eski = 0.0f;
        float varyans_yeni = 0.0f;
        float kovaryans_ortak = 0.0f;

        for(int i = 0; i<11; i++){
            for(int j=0; j<11; j++){
                int komsu_x = x + j;
                int komsu_y = y + i;

                if(komsu_x >= 0 && komsu_x < genislik && komsu_y >= 0 && komsu_y < yukseklik)
                {
                    int komsu_indeks = komsu_y * genislik + komsu_x;

                    float fark_eski = onceki_kare[komsu_indeks] - ort_eski;
                    float fark_yeni = simdiki_kare[komsu_indeks] - ort_yeni;

                    varyans_eski += fark_eski * fark_eski;
                    varyans_yeni += fark_yeni * fark_yeni;
                    kovaryans_ortak = fark_eski * fark_yeni;
                }
            }
        }
        varyans_eski = varyans_eski / sayac;
        varyans_yeni = varyans_yeni / sayac;
        kovaryans_ortak = kovaryans_ortak / sayac;

        float pay = (2.0f * ort_eski * ort_yeni + C1) * (2.0f * kovaryans_ortak + C2);
        float payda = (ort_eski * ort_eski + ort_yeni * ort_yeni + C1) * (varyans_eski + varyans_yeni + C2);

        int merkez_indeks = y * genislik + x;

        ssim_haritasi[merkez_indeks] = pay / payda;
    }
}

int main(){
    int toplam_frame = 0;
    cv::VideoCapture cap("cikti.mp4");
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
    if(kare.empty()) return 0;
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
    //int son_kaydedilen_frame = -60;
    auto baslangic = std::chrono::high_resolution_clock::now();

    cv::Mat ssim_matrisi(yukseklik, genislik, CV_32FC1, h_ssim_haritasi);
    std::vector<cv::Mat> yakalanan_kareler;
    std::vector<int> yakalanan_frame_numaralari;

    cv::namedWindow("HUD", cv::WINDOW_NORMAL);
    cv::resizeWindow("HUD", 800, 600);
    int hud_sayac = 0;

    yakalanan_kareler.push_back(kare.clone());
    yakalanan_frame_numaralari.push_back(toplam_frame);

    std::queue<std::pair<int, cv::Mat>> disk_kuyrugu;
    std::mutex kuyruk_mutexi;
    std::condition_variable kuyruk_sinyali;
    bool video_bitti_mi = false;
    std::vector<std::thread> havuz;
    int toplam_cpu_thread_sayisi = 20;

    for (int i = 0; i < toplam_cpu_thread_sayisi; i++) {
        havuz.push_back(std::thread([&]() {
            while (true) {
                std::pair<int, cv::Mat> islenecek_eleman;
                {
                    std::unique_lock<std::mutex> lock(kuyruk_mutexi);
                    kuyruk_sinyali.wait(lock, [&]() { 
                        return !disk_kuyrugu.empty() || video_bitti_mi; 
                    });

                    if (disk_kuyrugu.empty() && video_bitti_mi) {
                        break;
                    }

                    islenecek_eleman = disk_kuyrugu.front();
                    disk_kuyrugu.pop();
                }

                std::string dosya_adi = "sahne_degisimi_frame_" + std::to_string(islenecek_eleman.first) + ".jpg";
                cv::imwrite(dosya_adi, islenecek_eleman.second);
                std::cout << ">>> [CPU WORKER THREAD] Frame " << islenecek_eleman.first << " diske basariyla yazildi." << std::endl;
            }
        }));
    }

    while (true)
    {
        cap >> kare;
        if (kare.empty()) break;

        toplam_frame++;
        cv::cvtColor(kare, simdiki_gri, cv::COLOR_BGR2GRAY);
        cudaMemcpy(d_simdiki, simdiki_gri.data, resim_boyutu, cudaMemcpyHostToDevice);
        kernel<<<grids, blocks>>>(d_onceki, d_simdiki, d_ssim_haritasi, genislik, yukseklik);
        cudaMemcpy(h_ssim_haritasi, d_ssim_haritasi, harita_boyutu, cudaMemcpyDeviceToHost);

        cv::Scalar ort_ssim_scalar = cv::mean(ssim_matrisi);
        float ortalama_ssim = ort_ssim_scalar[0];

        if (ortalama_ssim < 0.75f && (onceki_ssim_skoru - ortalama_ssim) > 0.04f)
        {
            std::cout << "Sahne degisti ve kaydedildi. Frame No: " << toplam_frame << " | SSIM Skoru: " << ortalama_ssim << std::endl;
            
            {
                std::lock_guard<std::mutex> lock(kuyruk_mutexi);
                disk_kuyrugu.push({toplam_frame, kare.clone()});
            }
            kuyruk_sinyali.notify_one();

            yakalanan_kareler.push_back(kare.clone());
            yakalanan_frame_numaralari.push_back(toplam_frame);
            hud_sayac = 15;
        }

        cv::Mat hud_kare = kare.clone();
        cv::putText(hud_kare, "Anlik SSIM: " + std::to_string(ortalama_ssim).substr(0, 4), cv::Point(30, 50), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 0), 2);
        cv::putText(hud_kare, "Frame: " + std::to_string(toplam_frame), cv::Point(30, 90), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 0), 2);

        if (hud_sayac > 0)
        {
            cv::putText(hud_kare, "SAHNE YAKALANDI!", cv::Point(30, 140), cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(0, 0, 255), 3);
            cv::rectangle(hud_kare, cv::Point(0,0), cv::Point(hud_kare.cols, hud_kare.rows), cv::Scalar(0, 0, 255), 10);
            hud_sayac--;
        }

        cv::imshow("HUD", hud_kare);
        cv::waitKey(1);

        onceki_ssim_skoru = ortalama_ssim;
        cudaMemcpy(d_onceki, d_simdiki, resim_boyutu, cudaMemcpyDeviceToDevice);
    }

    {
        std::lock_guard<std::mutex> lock(kuyruk_mutexi);
        video_bitti_mi = true;
    }
    kuyruk_sinyali.notify_all();

    for (auto& t : havuz) {
        if (t.joinable()) {
            t.join();
        }
    }

    auto bitis = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> toplam_sure = bitis - baslangic;

    float ortalama_fps = toplam_frame / (toplam_sure.count() / 1000.0f);

    std::cout << "====================================================" << std::endl;
    std::cout << "Toplam islenen frame sayisi: " << toplam_frame << std::endl;
    std::cout << "Toplam sure: " << toplam_sure.count() / 1000.0f << " | saniye" << std::endl;
    std::cout << "Ortalama FPS: " << ortalama_fps << " | kare/saniye" << std::endl;
    std::cout << "====================================================" << std::endl;

    if(!yakalanan_kareler.empty())
    {
        std::cout << yakalanan_kareler.size() << " adet sahne diske kaydediliyor" << std::endl;
        
        for(size_t i = 0; i < yakalanan_kareler.size(); i++)
        {
            std::string dosya_adi = "sahne_degisimi_frame_" + std::to_string(yakalanan_frame_numaralari[i]) + ".jpg";
            cv::imwrite(dosya_adi, yakalanan_kareler[i]);
        }
        std::cout << ">>> Tüm resimler kaydedildi" << std::endl;

        int sutun = 4;
        int satir = std::ceil((double)yakalanan_kareler.size() / sutun);
        int h_w = 320;
        int h_h = 180;
        cv::Mat film_seridi(satir * h_h, sutun * h_w, CV_8UC3, cv::Scalar(40, 40, 40));
        
        for(size_t i = 0; i < yakalanan_kareler.size(); i++)
        {
            cv::Mat tmp;
            cv::resize(yakalanan_kareler[i], tmp, cv::Size(h_w, h_h));
            int r = i / sutun;
            int c = i % sutun;
            cv::Rect roi(c * h_w, r * h_h, h_w, h_h);
            tmp.copyTo(film_seridi(roi));
            cv::rectangle(film_seridi, roi, cv::Scalar(100, 100, 100), 1);
        }
        cv::imwrite("ozet_film_seridi.jpg", film_seridi);
        std::cout << ">>> Film seridi ozeti diske kaydedildi." << std::endl;
    }

    // openmp versiyonu

    // while (true)
    // {
    //     cap >> kare;
    //     if (kare.empty()) break;

    //     toplam_frame++;
    //     cv::cvtColor(kare, simdiki_gri, cv::COLOR_BGR2GRAY);
    //     cudaMemcpy(d_simdiki, simdiki_gri.data, resim_boyutu, cudaMemcpyHostToDevice);
    //     kernel<<<grids, blocks>>>(d_onceki, d_simdiki, d_ssim_haritasi, genislik, yukseklik);
    //     cudaMemcpy(h_ssim_haritasi, d_ssim_haritasi, harita_boyutu, cudaMemcpyDeviceToHost);

    //     cv::Scalar ort_ssim_scalar = cv::mean(ssim_matrisi);
    //     float ortalama_ssim = ort_ssim_scalar[0];

    //     if (ortalama_ssim < 0.7f && (onceki_ssim_skoru - ortalama_ssim) > 0.08f)
    //     {
    //         std::cout << "Sahne degisti. Frame No: " << toplam_frame << " | SSIM Skoru: " << ortalama_ssim << " (RAM'de biriktiriliyor)" << std::endl;
    //         yakalanan_kareler.push_back(kare.clone());
    //         yakalanan_frame_numaralari.push_back(toplam_frame);
    //     }
    //     onceki_ssim_skoru = ortalama_ssim;
    //     cudaMemcpy(d_onceki, d_simdiki, resim_boyutu, cudaMemcpyDeviceToDevice);
    // }

    // auto bitis = std::chrono::high_resolution_clock::now();
    // std::chrono::duration<float, std::milli> toplam_sure = bitis - baslangic;

    // float ortalama_fps = toplam_frame / (toplam_sure.count() / 1000.0f);

    // std::cout << "====================================================" << std::endl;
    // std::cout << "Toplam islenen frame sayisi: " << toplam_frame << std::endl;
    // std::cout << "Toplam sure (Video Isleme): " << toplam_sure.count() / 1000.0f << " | saniye" << std::endl;
    // std::cout << "Ortalama FPS: " << ortalama_fps << " | kare/saniye" << std::endl;
    // std::cout << "====================================================" << std::endl;

    // if (!yakalanan_kareler.empty())
    // {
    //     std::cout << yakalanan_kareler.size() << " adet sahne OpenMP ile diske yaziliyor..." << std::endl;
        
    //     omp_set_num_threads(20);

    //     #pragma omp parallel for
    //     for (int i = 0; i < (int)yakalanan_kareler.size(); i++)
    //     {
    //         std::string dosya_adi = "sahne_degisimi_frame_" + std::to_string(yakalanan_frame_numaralari[i]) + ".jpg";
    //         cv::imwrite(dosya_adi, yakalanan_kareler[i]);
            
    //         #pragma omp critical
    //         {
    //             std::cout << "[OpenMP Thread " << omp_get_thread_num() << "] Frame " << yakalanan_frame_numaralari[i] << " kaydetti." << std::endl;
    //         }
    //     }
    //     std::cout << ">>> Tüm resimler OpenMP ile diske basildi!" << std::endl;
    // }

    cudaFree(d_onceki);
    cudaFree(d_simdiki);
    cudaFree(d_ssim_haritasi);
    delete[] h_ssim_haritasi;

    return 0;
}