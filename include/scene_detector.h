#ifndef SCENE_DETECTOR_H
#define SCENE_DETECTOR_H

#include <string>

class SceneDetector {
private:
    std::string video_yolu;
    int genislik, yukseklik;
    size_t resim_boyutu, harita_boyutu;
    unsigned char *d_onceki, *d_simdiki;
    float *d_ssim_haritasi, *h_ssim_haritasi;

public:
    SceneDetector(const std::string& video_path);
    ~SceneDetector();
    int detect_scenes();
};

#endif