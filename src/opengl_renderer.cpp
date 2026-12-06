#include "scene.hpp"
#include <GL/glew.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace studio::render {
namespace {
using Matrix=std::array<float,16>;
double Dot(Vec3 a,Vec3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
Vec3 Cross(Vec3 a,Vec3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
Vec3 Unit(Vec3 v){return Scale(v,1./std::max(1e-12,std::sqrt(Dot(v,v))));}
Matrix Multiply(const Matrix&a,const Matrix&b) {
  Matrix c{};
  for(int col=0;col<4;++col)for(int row=0;row<4;++row)
    for(int k=0;k<4;++k)c[col*4+row]+=a[k*4+row]*b[col*4+k];
  return c;
}
Matrix View(const Camera& c) {
  Vec3 eye,up{0,0,1};
  if(c.top){eye=Add(c.target,{0,0,c.distance});up={1,0,0};}
  else eye=Add(c.target,{-c.distance*std::cos(c.pitch)*std::cos(c.yaw),
                        -c.distance*std::cos(c.pitch)*std::sin(c.yaw),c.distance*std::sin(c.pitch)});
  auto f=Unit(Sub(c.target,eye)),r=Unit(Cross(f,up)),u=Cross(r,f);
  return {float(r.x),float(u.x),float(-f.x),0,float(r.y),float(u.y),float(-f.y),0,
          float(r.z),float(u.z),float(-f.z),0,float(-Dot(r,eye)),float(-Dot(u,eye)),float(Dot(f,eye)),1};
}
Matrix Projection(const Camera&c,float aspect) {
  if(c.top){float h=c.distance*.55f,w=h*aspect;return {1/w,0,0,0,0,1/h,0,0,0,0,-2.f/9999.9f,0,0,0,-1.00002f,1};}
  float f=1.f/std::tan(.45f);return {f/aspect,0,0,0,0,f,0,0,0,0,-1.00002f,-1,0,0,-.200002f,0};
}
GLuint Shader(GLenum type,const char*source) {
  GLuint id=glCreateShader(type);glShaderSource(id,1,&source,nullptr);glCompileShader(id);
  GLint ok=0;glGetShaderiv(id,GL_COMPILE_STATUS,&ok);
  if(!ok){char log[2048]{};glGetShaderInfoLog(id,sizeof(log),nullptr,log);glDeleteShader(id);throw std::runtime_error(log);}return id;
}
class OpenGLRenderer final:public Renderer {
  GLuint program_{},vao_{},vbo_{},fbo_{},color_{},depth_{};
  struct ImageSlot{GLuint texture{};int width{},height{};};
  std::array<ImageSlot,2> images_{};
  GLint matrix_{};
  int width_{},height_{};
  std::uint64_t revision_=~std::uint64_t(0);
  GLsizei triangles_{},lines_{},points_{};
  std::string device_;
public:
  OpenGLRenderer() {
    glewExperimental=GL_TRUE;if(glewInit()!=GLEW_OK)throw std::runtime_error("Cannot initialize OpenGL");
    while(glGetError()!=GL_NO_ERROR){}
    const auto*device=glGetString(GL_RENDERER);device_=device?reinterpret_cast<const char*>(device):"OpenGL";
    const char*vs="#version 150\nin vec3 position;in vec4 color;uniform mat4 mvp;out vec4 vColor;void main(){gl_Position=mvp*vec4(position,1);gl_PointSize=2.5;vColor=color;}";
    const char*fs="#version 150\nin vec4 vColor;out vec4 result;void main(){result=vColor;}";
    auto vertex=Shader(GL_VERTEX_SHADER,vs),fragment=Shader(GL_FRAGMENT_SHADER,fs);
    program_=glCreateProgram();glAttachShader(program_,vertex);glAttachShader(program_,fragment);
    glBindAttribLocation(program_,0,"position");glBindAttribLocation(program_,1,"color");glLinkProgram(program_);
    glDeleteShader(vertex);glDeleteShader(fragment);GLint ok=0;glGetProgramiv(program_,GL_LINK_STATUS,&ok);
    if(!ok)throw std::runtime_error("Cannot link scene shader");
    matrix_=glGetUniformLocation(program_,"mvp");
    glGenVertexArrays(1,&vao_);glGenBuffers(1,&vbo_);glBindVertexArray(vao_);glBindBuffer(GL_ARRAY_BUFFER,vbo_);
    glEnableVertexAttribArray(0);glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),nullptr);
    glEnableVertexAttribArray(1);glVertexAttribPointer(1,4,GL_FLOAT,GL_FALSE,sizeof(Vertex),reinterpret_cast<void*>(3*sizeof(float)));
    glBindVertexArray(0);glGenFramebuffers(1,&fbo_);glGenTextures(1,&color_);glGenRenderbuffers(1,&depth_);
    for(auto&image:images_)glGenTextures(1,&image.texture);
  }
  ~OpenGLRenderer() override {
    for(auto&image:images_)glDeleteTextures(1,&image.texture);
    glDeleteTextures(1,&color_);glDeleteRenderbuffers(1,&depth_);
    glDeleteFramebuffers(1,&fbo_);glDeleteBuffers(1,&vbo_);glDeleteVertexArrays(1,&vao_);glDeleteProgram(program_);
  }
  const char*Device() const override{return device_.c_str();}
  Texture UploadImage(const std::vector<std::uint8_t>&rgba,int w,int h,unsigned slot) override {
    if(w<=0||h<=0||rgba.size()!=std::size_t(w)*h*4)throw std::runtime_error("Invalid RGBA image");
    if(slot>=images_.size())throw std::runtime_error("Unknown image slot");
    auto&image=images_[slot];
    glBindTexture(GL_TEXTURE_2D,image.texture);glPixelStorei(GL_UNPACK_ALIGNMENT,1);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    if(w!=image.width||h!=image.height){glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,w,h,0,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());image.width=w;image.height=h;}
    else glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,rgba.data());
    return {image.texture,w,h};
  }
  Texture Draw(const Scene&s,const Camera&c,int w,int h) override {
    w=std::clamp(w,32,4096);h=std::clamp(h,32,4096);glBindFramebuffer(GL_FRAMEBUFFER,fbo_);
    if(w!=width_||h!=height_) {
      width_=w;height_=h;glBindTexture(GL_TEXTURE_2D,color_);
      glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,w,h,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
      glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
      glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,color_,0);
      glBindRenderbuffer(GL_RENDERBUFFER,depth_);glRenderbufferStorage(GL_RENDERBUFFER,GL_DEPTH_COMPONENT24,w,h);
      glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,depth_);
      if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)throw std::runtime_error("Scene target is incomplete");
    }
    glViewport(0,0,w,h);glClearColor(.036f,.046f,.064f,1);glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);glDepthMask(GL_TRUE);glEnable(GL_BLEND);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(program_);auto m=Multiply(Projection(c,float(w)/h),View(c));glUniformMatrix4fv(matrix_,1,GL_FALSE,m.data());
    glBindVertexArray(vao_);glBindBuffer(GL_ARRAY_BUFFER,vbo_);
    if(revision_!=s.revision) {
      std::vector<Vertex> vertices;vertices.reserve(s.triangles.size()+s.lines.size()+s.points.size());
      vertices.insert(vertices.end(),s.triangles.begin(),s.triangles.end());
      vertices.insert(vertices.end(),s.lines.begin(),s.lines.end());vertices.insert(vertices.end(),s.points.begin(),s.points.end());
      glBufferData(GL_ARRAY_BUFFER,GLsizeiptr(vertices.size()*sizeof(Vertex)),vertices.data(),GL_DYNAMIC_DRAW);
      triangles_=GLsizei(s.triangles.size());lines_=GLsizei(s.lines.size());points_=GLsizei(s.points.size());revision_=s.revision;
    }
    glEnable(GL_POLYGON_OFFSET_FILL);glPolygonOffset(1,1);glDrawArrays(GL_TRIANGLES,0,triangles_);glDisable(GL_POLYGON_OFFSET_FILL);
    glLineWidth(1);glDrawArrays(GL_LINES,triangles_,lines_);glEnable(GL_PROGRAM_POINT_SIZE);
    glDrawArrays(GL_POINTS,triangles_+lines_,points_);glBindVertexArray(0);
    glBindFramebuffer(GL_FRAMEBUFFER,0);glDisable(GL_DEPTH_TEST);glDisable(GL_BLEND);
    return {color_,w,h};
  }
  void BeginWindow(int w,int h) override {
    glBindFramebuffer(GL_FRAMEBUFFER,0);glViewport(0,0,w,h);glDisable(GL_SCISSOR_TEST);
    glClearColor(.055f,.065f,.085f,1);glClear(GL_COLOR_BUFFER_BIT);
  }
  void Screenshot(const std::filesystem::path&path,int w,int h) override {
    if(!path.parent_path().empty())std::filesystem::create_directories(path.parent_path());
    std::vector<unsigned char> rgb(std::size_t(w)*h*3);glPixelStorei(GL_PACK_ALIGNMENT,1);
    glReadBuffer(GL_BACK);glReadPixels(0,0,w,h,GL_RGB,GL_UNSIGNED_BYTE,rgb.data());
    std::ofstream file(path,std::ios::binary);file<<"P6\n"<<w<<" "<<h<<"\n255\n";
    for(int y=h-1;y>=0;--y)file.write(reinterpret_cast<const char*>(rgb.data()+std::size_t(y)*w*3),w*3);
    if(!file)throw std::runtime_error("Cannot save screenshot");
  }
};
} // namespace
std::unique_ptr<Renderer>CreateOpenGLRenderer(){return std::make_unique<OpenGLRenderer>();}
} // namespace studio::render
