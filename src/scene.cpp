#include "scene.hpp"
#include <cmath>

namespace studio::render {
void Box(Scene&s,Vec3 center,Vec3 size,double yaw,Color line,Color fill) {
  std::array<Vec3,8> p;const double co=std::cos(yaw),si=std::sin(yaw);
  const int signs[8][3]={{1,1,-1},{1,-1,-1},{-1,-1,-1},{-1,1,-1},{1,1,1},{1,-1,1},{-1,-1,1},{-1,1,1}};
  for(int i=0;i<8;++i){double x=signs[i][0]*size.x/2,y=signs[i][1]*size.y/2;
    p[i]={center.x+co*x-si*y,center.y+si*x+co*y,center.z+signs[i][2]*size.z/2};}
  const int edges[][2]={{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
  for(auto&e:edges)Line(s,p[e[0]],p[e[1]],line);
  const int faces[][4]={{0,1,2,3},{4,5,6,7},{0,1,5,4},{1,2,6,5},{2,3,7,6},{3,0,4,7}};
  for(auto&f:faces){Triangle(s,p[f[0]],p[f[1]],p[f[2]],fill);Triangle(s,p[f[0]],p[f[2]],p[f[3]],fill);}
}
} // namespace studio::render
