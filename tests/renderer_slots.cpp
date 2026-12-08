#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include "scene.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
std::array<double,2> ProjectedAnchor(const studio::render::Texture& texture) {
  glBindTexture(GL_TEXTURE_2D,GLuint(texture.handle));
  std::vector<std::uint8_t> pixels(std::size_t(texture.width)*texture.height*4);
  glGetTexImage(GL_TEXTURE_2D,0,GL_RGBA,GL_UNSIGNED_BYTE,pixels.data());
  double sum_x=0,sum_y=0;
  int count=0;
  for(int row=0;row<texture.height;++row)for(int x=0;x<texture.width;++x) {
    const auto offset=(std::size_t(row)*texture.width+x)*4;
    if(pixels[offset]<200||pixels[offset+1]>60||pixels[offset+2]>60)continue;
    sum_x+=x;
    sum_y+=texture.height-1-row; // Texture readback starts at the bottom.
    ++count;
  }
  if(!count)throw std::runtime_error("Camera pan anchor is outside the rendered view");
  return {sum_x/count,sum_y/count};
}

void VerifyCameraPan(studio::render::Renderer& renderer,bool top) {
  using namespace studio::render;
  constexpr int Width=72,Height=144;
  constexpr double dx=14,dy=-11;
  Camera camera;
  camera.target={4,-3,2};
  camera.yaw=.9f;
  camera.pitch=.56f;
  camera.distance=8;
  camera.top=top;
  Scene scene;
  scene.revision=top?2:1;
  scene.points.push_back(V(camera.target,{1,0,0}));
  const auto before=ProjectedAnchor(renderer.Draw(scene,camera,Width,Height));
  PanCamera(camera,dx,dy,Height);
  const auto after=ProjectedAnchor(renderer.Draw(scene,camera,Width,Height));
  if(std::abs((after[0]-before[0])-dx)>1||std::abs((after[1]-before[1])-dy)>1)
    throw std::runtime_error(std::string(top?"Top view":"Perspective")+" pan did not move the rendered anchor with the pointer");
}
} // namespace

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
    VerifyCameraPan(*renderer,false);
    VerifyCameraPan(*renderer,true);
    renderer.reset();glfwDestroyWindow(window);glfwTerminate();
    std::cout<<"Independent image slots and screen-space camera pan verified\n";return 0;
  } catch(const std::exception&e){std::cerr<<e.what()<<'\n';glfwTerminate();return 1;}
}
