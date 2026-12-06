#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include "scene.hpp"
#include <iostream>
#include <stdexcept>

int main() {
  try {
    if(!glfwInit())throw std::runtime_error("GLFW unavailable");
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3);glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,2);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);glfwWindowHint(GLFW_VISIBLE,GL_FALSE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT,GL_TRUE);
#endif
    auto*window=glfwCreateWindow(64,64,"Renderer image isolation",nullptr,nullptr);
    if(!window)throw std::runtime_error("OpenGL context unavailable");
    glfwMakeContextCurrent(window);
    auto renderer=studio::render::CreateOpenGLRenderer();
    const std::vector<std::uint8_t> red{255,0,0,255},green{0,255,0,255,0,255,0,255},blue{0,0,255,255,0,0,255,255};
    const auto camera=renderer->UploadImage(red,1,1,0);
    const auto grid=renderer->UploadImage(green,2,1,1);
    if(camera.handle==grid.handle)throw std::runtime_error("Camera and grid share a texture");
    auto verify=[](const studio::render::Texture&t,const std::vector<std::uint8_t>&expected) {
      glBindTexture(GL_TEXTURE_2D,GLuint(t.handle));std::vector<std::uint8_t> pixels(std::size_t(t.width)*t.height*4);
      glGetTexImage(GL_TEXTURE_2D,0,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
      if(pixels!=expected)throw std::runtime_error("Image slot overwrote another preview");
    };
    verify(camera,red);verify(grid,green);
    const auto resized=renderer->UploadImage(blue,2,1,0);
    verify(grid,green);verify(resized,blue);
    bool rejected=false;try{renderer->UploadImage(red,1,1,2);}catch(const std::runtime_error&){rejected=true;}
    if(!rejected)throw std::runtime_error("Invalid slot accepted");
    renderer.reset();glfwDestroyWindow(window);glfwTerminate();
    std::cout<<"Independent camera/grid texture storage verified\n";return 0;
  } catch(const std::exception&e){std::cerr<<e.what()<<'\n';glfwTerminate();return 1;}
}
