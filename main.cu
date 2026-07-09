#include <iostream>
#include <chrono>
#include "include/scene_detector.h"

int main() {
    auto baslangic = std::chrono::high_resolution_clock::now();

    SceneDetector detector("cikti.mp4");
    int toplam_frame = detector.detect_scenes();

    if (toplam_frame < 0) return -1;

    auto bitis = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> toplam_sure = bitis - baslangic;

    float ortalama_fps = toplam_frame / (toplam_sure.count() / 1000.0f);

    std::cout << "====================================================" << std::endl;
    std::cout << "Toplam islenen frame sayisi: " << toplam_frame << std::endl;
    std::cout << "Toplam sure: " << toplam_sure.count() / 1000.0f << " | saniye" << std::endl;
    std::cout << "Ortalama FPS: " << ortalama_fps << " | kare/saniye" << std::endl;
    std::cout << "====================================================" << std::endl;

    return 0;
}