#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace studio {
// T_parent_child maps points in child coordinates into parent coordinates.
// Body frame: +X forward, +Y left, +Z up. Quaternion order: x,y,z,w.
struct Vec3 { double x{}, y{}, z{}; };
struct Pose {
  std::int64_t timestamp_ns{};
  std::string parent_frame{"world"}, child_frame{"camera_flu"};
  Vec3 position;
  std::array<double,4> orientation_xyzw{0,0,0,1};
};
enum class DistanceUnit {Meters, Arbitrary};
struct Trajectory {
  std::string algorithm, run_id;
  DistanceUnit unit{DistanceUnit::Arbitrary};
  std::vector<Pose> poses;
};
struct Box3D {
  std::string frame_id{"camera_flu"}, source; // ground_truth / prediction
  std::int64_t timestamp_ns{};
  Vec3 center, size;
  double yaw_rad{};
  std::string class_name, track_id;
};
} // namespace studio
