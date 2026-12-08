#pragma once
#include "studio/types.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace studio::render {
struct Color {float r{},g{},b{},a{1};};
struct Vertex {float x,y,z,r,g,b,a;};
struct Scene {
  std::vector<Vertex> triangles,lines,points;
  std::uint64_t revision{};
};
struct Camera {
  Vec3 target{15,0,0};
  float yaw{.6f},pitch{.55f},distance{48};
  bool top{false};
};
// Opaque UI image handle. No GL types or platform resources in this interface.
struct Texture {std::uintptr_t handle{};int width{},height{};};
class Renderer {
public:
  virtual ~Renderer()=default;
  virtual Texture UploadImage(const std::vector<std::uint8_t>& rgba,int width,int height,unsigned slot=0)=0;
  virtual Texture Draw(const Scene&,const Camera&,int width,int height)=0;
  virtual void BeginWindow(int width,int height)=0;
  virtual void Screenshot(const std::filesystem::path& path,int width,int height)=0;
  virtual const char* Device() const=0;
};
std::unique_ptr<Renderer> CreateOpenGLRenderer();

inline Vec3 Add(Vec3 a,Vec3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline Vec3 Sub(Vec3 a,Vec3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline Vec3 Scale(Vec3 a,double s){return {a.x*s,a.y*s,a.z*s};}

inline constexpr float CameraHalfFov=.45f;
inline constexpr float TopViewHalfHeightScale=.55f;
struct CameraAxes {Vec3 forward,right,up;};

inline CameraAxes CameraBasis(const Camera& camera) {
  if(camera.top)return {{0,0,-1},{0,-1,0},{1,0,0}};
  const double cy=std::cos(camera.yaw),sy=std::sin(camera.yaw);
  const double cp=std::cos(camera.pitch),sp=std::sin(camera.pitch);
  return {{cy*cp,sy*cp,-sp},{sy,-cy,0},{cy*sp,sy*sp,cp}};
}

inline void PanCamera(Camera& camera,double dx,double dy,double viewport_height) {
  const auto [forward,right,up]=CameraBasis(camera);
  const double half_height=camera.distance*(camera.top?TopViewHalfHeightScale:std::tan(CameraHalfFov));
  const double units_per_pixel=2.*half_height/viewport_height;
  camera.target=Add(camera.target,Add(Scale(right,-dx*units_per_pixel),Scale(up,dy*units_per_pixel)));
}

inline Vertex V(Vec3 p,Color c){return {float(p.x),float(p.y),float(p.z),c.r,c.g,c.b,c.a};}
inline void Line(Scene& s,Vec3 a,Vec3 b,Color c){s.lines.push_back(V(a,c));s.lines.push_back(V(b,c));}
inline void Triangle(Scene& s,Vec3 a,Vec3 b,Vec3 c,Color color) {
  s.triangles.push_back(V(a,color));s.triangles.push_back(V(b,color));s.triangles.push_back(V(c,color));
}
void Box(Scene&,Vec3 center,Vec3 size,double yaw,Color line,Color fill);
} // namespace studio::render
