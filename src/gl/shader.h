#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <string>

namespace erosion::gl {

class Shader {
public:
    Shader() = default;
    ~Shader();

    Shader(const Shader&) = delete;
    Shader& operator=(const Shader&) = delete;

    Shader(Shader&& other) noexcept;
    Shader& operator=(Shader&& other) noexcept;

    bool loadFromFiles(const std::string& vertexPath, const std::string& fragmentPath);
    void use() const;

    void setInt(const char* name, int value) const;
    void setFloat(const char* name, float value) const;
    void setVec3(const char* name, const glm::vec3& value) const;
    void setMat4(const char* name, const glm::mat4& value) const;

    GLuint id() const { return program_; }
    bool isValid() const { return program_ != 0; }

private:
    GLuint program_ = 0;

    static std::string readTextFile(const std::string& path);
    static GLuint compileStage(GLenum type, const std::string& source, const std::string& label);
};

} // namespace erosion::gl
