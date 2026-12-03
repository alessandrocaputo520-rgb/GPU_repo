#include "gl/shader.h"

#include <glm/gtc/type_ptr.hpp>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>

namespace erosion::gl {

Shader::~Shader() {
    if (program_ != 0) {
        glDeleteProgram(program_);
        program_ = 0;
    }
}

Shader::Shader(Shader&& other) noexcept : program_(other.program_) {
    other.program_ = 0;
}

Shader& Shader::operator=(Shader&& other) noexcept {
    if (this != &other) {
        if (program_ != 0) {
            glDeleteProgram(program_);
        }
        program_ = other.program_;
        other.program_ = 0;
    }
    return *this;
}

std::string Shader::readTextFile(const std::string& path) {
    std::ifstream file(path, std::ios::in);
    if (!file.is_open()) {
        std::fprintf(stderr, "[SHADER ERROR] Impossibile aprire il file: %s\n", path.c_str());
        return {};
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

GLuint Shader::compileStage(GLenum type, const std::string& source, const std::string& label) {
    GLuint shader = glCreateShader(type);
    const char* srcPtr = source.c_str();
    glShaderSource(shader, 1, &srcPtr, nullptr);
    glCompileShader(shader);

    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (success != GL_TRUE) {
        GLint logLen = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLen);
        std::vector<char> log(static_cast<size_t>(logLen > 0 ? logLen : 1));
        glGetShaderInfoLog(shader, logLen, nullptr, log.data());
        std::fprintf(stderr, "[SHADER COMPILE ERROR] (%s):\n%s\n", label.c_str(), log.data());
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

bool Shader::loadFromFiles(const std::string& vertexPath, const std::string& fragmentPath) {
    const std::string vertSrc = readTextFile(vertexPath);
    const std::string fragSrc = readTextFile(fragmentPath);
    if (vertSrc.empty() || fragSrc.empty()) {
        return false;
    }

    GLuint vert = compileStage(GL_VERTEX_SHADER, vertSrc, vertexPath);
    GLuint frag = compileStage(GL_FRAGMENT_SHADER, fragSrc, fragmentPath);
    if (vert == 0 || frag == 0) {
        if (vert != 0) glDeleteShader(vert);
        if (frag != 0) glDeleteShader(frag);
        return false;
    }

    GLuint prog = glCreateProgram();
    glAttachShader(prog, vert);
    glAttachShader(prog, frag);
    glLinkProgram(prog);

    glDeleteShader(vert);
    glDeleteShader(frag);

    GLint linked = GL_FALSE;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        GLint logLen = 0;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &logLen);
        std::vector<char> log(static_cast<size_t>(logLen > 0 ? logLen : 1));
        glGetProgramInfoLog(prog, logLen, nullptr, log.data());
        std::fprintf(stderr, "[SHADER LINK ERROR]:\n%s\n", log.data());
        glDeleteProgram(prog);
        return false;
    }

    if (program_ != 0) {
        glDeleteProgram(program_);
    }
    program_ = prog;
    return true;
}

void Shader::use() const {
    glUseProgram(program_);
}

void Shader::setInt(const char* name, int value) const {
    glUniform1i(glGetUniformLocation(program_, name), value);
}

void Shader::setFloat(const char* name, float value) const {
    glUniform1f(glGetUniformLocation(program_, name), value);
}

void Shader::setVec3(const char* name, const glm::vec3& value) const {
    glUniform3fv(glGetUniformLocation(program_, name), 1, glm::value_ptr(value));
}

void Shader::setMat4(const char* name, const glm::mat4& value) const {
    glUniformMatrix4fv(glGetUniformLocation(program_, name), 1, GL_FALSE, glm::value_ptr(value));
}

} // namespace erosion::gl
