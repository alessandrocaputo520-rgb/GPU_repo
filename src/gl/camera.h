#pragma once

#include <glm/glm.hpp>

namespace erosion::gl {

enum class CameraMode {
    Orbit = 0,
    FreeFly = 1
};

class Camera {
public:
    Camera();

    void reset(float worldSize = 1024.0f, float centerHeight = 45.0f);
    void setMode(CameraMode mode);
    CameraMode mode() const { return mode_; }

    void processOrbitDrag(float dx, float dy);
    void processPanDrag(float dx, float dy);
    void processLookDrag(float dx, float dy);
    void processScroll(float yOffset);
    void processKeyboard(bool forward, bool backward, bool left, bool right, bool up, bool down, float dt);

    glm::mat4 getViewMatrix() const;
    glm::mat4 getProjectionMatrix(float aspectRatio) const;
    glm::vec3 getPosition() const;

    float moveSpeed = 320.0f;
    float fovDeg = 48.0f;
    float nearPlane = 1.0f;
    float farPlane = 6000.0f;

private:
    CameraMode mode_ = CameraMode::Orbit;

    // Stato Orbit
    glm::vec3 target_{0.0f, 45.0f, 0.0f};
    float distance_ = 980.0f;
    float maxOrbitDistance_ = 3500.0f;
    float orbitYawDeg_ = 45.0f;
    float orbitPitchDeg_ = 30.0f;

    // Stato Free-Fly
    glm::vec3 position_{600.0f, 360.0f, 600.0f};
    float flyYawDeg_ = -135.0f;
    float flyPitchDeg_ = -25.0f;

    glm::vec3 getFlyForward() const;
    glm::vec3 getOrbitPosition() const;
};

} // namespace erosion::gl
