#include "gl/camera.h"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>

namespace erosion::gl {

Camera::Camera() {
    reset();
}

void Camera::reset(float worldSize, float centerHeight) {
    target_ = glm::vec3(0.0f, centerHeight, 0.0f);
    distance_ = worldSize * 0.96f;
    maxOrbitDistance_ = std::max(3500.0f, worldSize * 2.5f);
    farPlane = std::max(6000.0f, worldSize * 4.5f);
    moveSpeed = std::max(320.0f, worldSize * 0.32f);
    orbitYawDeg_ = 45.0f;
    orbitPitchDeg_ = 30.0f;

    position_ = getOrbitPosition();
    const glm::vec3 dir = glm::normalize(target_ - position_);
    flyPitchDeg_ = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
    flyYawDeg_ = glm::degrees(std::atan2(dir.z, dir.x));
}

void Camera::setMode(CameraMode mode) {
    if (mode_ == mode) {
        return;
    }
    if (mode == CameraMode::FreeFly) {
        position_ = getOrbitPosition();
        const glm::vec3 dir = glm::normalize(target_ - position_);
        flyPitchDeg_ = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
        flyYawDeg_ = glm::degrees(std::atan2(dir.z, dir.x));
    } else {
        const glm::vec3 fwd = getFlyForward();
        target_ = position_ + fwd * std::max(distance_ * 0.5f, 150.0f);
        const glm::vec3 offset = position_ - target_;
        distance_ = glm::length(offset);
        if (distance_ > 1.0f) {
            orbitPitchDeg_ = glm::degrees(std::asin(std::clamp(offset.y / distance_, -0.99f, 0.99f)));
            orbitYawDeg_ = glm::degrees(std::atan2(offset.z, offset.x));
        }
    }
    mode_ = mode;
}

void Camera::processOrbitDrag(float dx, float dy) {
    constexpr float sensitivity = 0.28f;
    orbitYawDeg_ += dx * sensitivity;
    orbitPitchDeg_ = std::clamp(orbitPitchDeg_ + dy * sensitivity, 2.0f, 88.0f);
}

void Camera::processPanDrag(float dx, float dy) {
    const glm::vec3 pos = getOrbitPosition();
    const glm::vec3 forward = glm::normalize(target_ - pos);
    const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
    const glm::vec3 up = glm::normalize(glm::cross(right, forward));

    const float panScale = distance_ * 0.0012f;
    target_ -= right * (dx * panScale);
    target_ += up * (dy * panScale);
}

void Camera::processLookDrag(float dx, float dy) {
    constexpr float sensitivity = 0.18f;
    flyYawDeg_ += dx * sensitivity;
    flyPitchDeg_ = std::clamp(flyPitchDeg_ - dy * sensitivity, -89.0f, 89.0f);
}

void Camera::processScroll(float yOffset) {
    if (mode_ == CameraMode::Orbit) {
        const float factor = std::pow(0.90f, yOffset);
        distance_ = std::clamp(distance_ * factor, 40.0f, maxOrbitDistance_);
    } else {
        const float maxFlySpeed = std::max(2000.0f, maxOrbitDistance_ * 0.8f);
        moveSpeed = std::clamp(moveSpeed * std::pow(1.15f, yOffset), 20.0f, maxFlySpeed);
    }
}

void Camera::processKeyboard(bool forward, bool backward, bool left, bool right, bool up, bool down, float dt) {
    const float step = moveSpeed * dt;
    if (mode_ == CameraMode::FreeFly) {
        const glm::vec3 fwd = getFlyForward();
        const glm::vec3 rgt = glm::normalize(glm::cross(fwd, glm::vec3(0.0f, 1.0f, 0.0f)));
        if (forward)  position_ += fwd * step;
        if (backward) position_ -= fwd * step;
        if (right)    position_ += rgt * step;
        if (left)     position_ -= rgt * step;
        if (up)       position_.y += step;
        if (down)     position_.y -= step;
    } else {
        // In modalità Orbit, WASD sposta comodamente il punto target sul piano orizzontale
        const glm::vec3 pos = getOrbitPosition();
        glm::vec3 fwd = target_ - pos;
        fwd.y = 0.0f;
        if (glm::length(fwd) > 1e-4f) {
            fwd = glm::normalize(fwd);
        } else {
            fwd = glm::vec3(0.0f, 0.0f, -1.0f);
        }
        const glm::vec3 rgt = glm::normalize(glm::cross(fwd, glm::vec3(0.0f, 1.0f, 0.0f)));
        if (forward)  target_ += fwd * step;
        if (backward) target_ -= fwd * step;
        if (right)    target_ += rgt * step;
        if (left)     target_ -= rgt * step;
        if (up)       target_.y += step;
        if (down)     target_.y -= step;
    }
}

glm::vec3 Camera::getFlyForward() const {
    const float yawRad = glm::radians(flyYawDeg_);
    const float pitchRad = glm::radians(flyPitchDeg_);
    return glm::normalize(glm::vec3(
        std::cos(yawRad) * std::cos(pitchRad),
        std::sin(pitchRad),
        std::sin(yawRad) * std::cos(pitchRad)
    ));
}

glm::vec3 Camera::getOrbitPosition() const {
    const float yawRad = glm::radians(orbitYawDeg_);
    const float pitchRad = glm::radians(orbitPitchDeg_);
    const glm::vec3 offset(
        distance_ * std::cos(pitchRad) * std::cos(yawRad),
        distance_ * std::sin(pitchRad),
        distance_ * std::cos(pitchRad) * std::sin(yawRad)
    );
    return target_ + offset;
}

glm::vec3 Camera::getPosition() const {
    return (mode_ == CameraMode::Orbit) ? getOrbitPosition() : position_;
}

glm::mat4 Camera::getViewMatrix() const {
    if (mode_ == CameraMode::Orbit) {
        return glm::lookAt(getOrbitPosition(), target_, glm::vec3(0.0f, 1.0f, 0.0f));
    }
    return glm::lookAt(position_, position_ + getFlyForward(), glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 Camera::getProjectionMatrix(float aspectRatio) const {
    return glm::perspective(glm::radians(fovDeg), std::max(aspectRatio, 0.1f), nearPlane, farPlane);
}

} // namespace erosion::gl
