#ifndef SCENE_DETECTOR_H
#define SCENE_DETECTOR_H

#include <string>

class SceneDetector {
private:
    std::string video_yolu;

public:
    SceneDetector(const std::string& video_path);
    int detect_scenes();
};

#endif