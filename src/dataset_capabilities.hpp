#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>
#include <nlohmann/json.hpp>

namespace studio {

enum class DatasetFeature {
  Camera, Detection, Segmentation, Tracking, Flow, Quality, MaskAnnotations, BoxAnnotations,
  Stereo, Trajectory, Map3D, Relocalization, Grid, Surround, Adas, Scene, Teacher, Count
};

enum class CapabilityStatus { Ready, Setup, Unavailable, Unknown };

struct Capability {
  CapabilityStatus status;
  std::string detail;

  bool accepts_dataset() const {
    return status == CapabilityStatus::Ready || status == CapabilityStatus::Setup;
  }
};

inline constexpr std::array<const char*,static_cast<std::size_t>(DatasetFeature::Count)> DatasetFeatureNames{
  "RGB preview", "2D detection", "Model segmentation", "2D tracking", "Optical flow", "Image quality",
  "Annotation masks", "Annotated 3D boxes", "Stereo depth", "Camera trajectory", "Metric 3D map",
  "Relocalization", "2D grid / A*", "Surround view", "ADAS events", "Imported 3D results", "LiDAR teacher projection"
};

inline const char* FeatureName(DatasetFeature feature) {
  return DatasetFeatureNames[static_cast<std::size_t>(feature)];
}

inline bool DatasetBool(const nlohmann::json& value,const char* key,bool fallback=false) {
  const auto field=value.find(key);
  if(field==value.end()||!field->is_boolean())return fallback;
  return field->get<bool>();
}

inline std::string_view DatasetText(const nlohmann::json& value,const char* key) {
  const auto field=value.find(key);
  return field!=value.end()&&field->is_string()?field->get_ref<const std::string&>():std::string_view{};
}

inline int DatasetFrames(const nlohmann::json& value,const char* key) {
  const auto field=value.find(key);
  if(field==value.end()||!field->is_number_integer()||*field<0||*field>std::numeric_limits<int>::max())return 0;
  return field->get<int>();
}

inline bool DatasetStream(const nlohmann::json& source,const char* stream) {
  const auto streams=source.find("streams");
  if(streams==source.end())return false;
  const auto item=streams->find(stream);
  return item!=streams->end()&&DatasetBool(*item,"available");
}

struct DatasetInput {
  bool known{};
  bool present{};
  int frames{};
  bool surround{};
  bool independent{};
  bool sparse{};
  bool recorded_clock{};
  bool calibrated{};
  bool stereo{};
  bool depth{};
  bool odometry{};
  bool mapping{};
  bool can_make_grid{};
  bool masks{};
  bool boxes{};
  bool ego_state{};
  bool synthetic{};
  std::string odometry_reason;

  bool camera() const { return present && !surround; }
  bool ordered() const { return camera() && frames>=2 && !independent; }
  bool temporal() const { return ordered() && !sparse; }

  static DatasetInput FromSource(const nlohmann::json& source) {
    DatasetInput input;
    input.known=true;
    input.frames=DatasetFrames(source,"count");
    input.present=input.frames>0;
    input.surround=DatasetText(source,"dataset_format")=="surround_avm";
    input.independent=DatasetBool(source,"independent_images");
    input.sparse=!DatasetBool(source,"consecutive_frames",true);
    input.recorded_clock=DatasetBool(source,"timestamps_recorded");
    input.calibrated=DatasetBool(source,"intrinsics_calibrated");
    input.stereo=DatasetBool(source,"stereo_supported");
    input.depth=DatasetStream(source,"depth");
    input.odometry=input.ordered()&&DatasetBool(source,"vo_supported");
    input.mapping=input.ordered()&&!DatasetText(source,"input_path").empty()&&
      (DatasetBool(source,"rgbd_mapping_supported")||DatasetBool(source,"stereo_mapping_supported"));
    input.can_make_grid=input.mapping&&DatasetBool(source,"mapping_floor_aligned");
    input.synthetic=DatasetBool(source,"synthetic");
    input.masks=input.synthetic||DatasetStream(source,"semantic_ground_truth");
    input.boxes=input.synthetic||DatasetStream(source,"box_ground_truth");
    const auto speed=source.find("ego_speed_mps");
    const auto extrinsics=source.find("T_vehicle_camera_flu");
    input.ego_state=speed!=source.end()&&speed->is_number()&&
      extrinsics!=source.end()&&!extrinsics->is_null();
    input.odometry_reason=DatasetText(source,"vo_unavailable_reason");
    return input;
  }

  // Only use profiles for samples shipped by the catalog. Imported folders are
  // always checked against their validated metadata when they are opened.
  static DatasetInput FromExample(const nlohmann::json& entry) {
    DatasetInput input;
    if(DatasetText(entry,"sample_path").empty())return input;
    const auto format=DatasetText(entry,"format");
    auto frame_count=[&](int fallback) {
      const auto slot=entry.find("source");
      return slot!=entry.end()&&DatasetFrames(*slot,"frame_count")>0?
        DatasetFrames(*slot,"frame_count"):fallback;
    };
    input.known=input.present=true;
    if(format=="surround_avm") {
      input.frames=1;
      input.surround=input.independent=input.calibrated=true;
    } else if(format=="kitti_raw" || format=="calibrated_stereo") {
      input.frames=frame_count(8);
      input.recorded_clock=input.calibrated=input.odometry=true;
      input.stereo=input.mapping=format=="calibrated_stereo";
    } else if(format=="rgbd_manifest") {
      const auto sampler=DatasetText(entry,"sampler");
      input.frames=frame_count(sampler=="redwood_rgbd"?5:sampler=="tum_fr3_long_office"?2488:2);
      input.depth=input.calibrated=input.mapping=true;
      input.recorded_clock=sampler!="redwood_rgbd";
      input.sparse=sampler=="fountain_rgbd";
      input.odometry_reason="Use Metric 3D map for the depth-based camera trajectory.";
    } else if(format=="camvid") {
      input.frames=3;
      input.independent=input.masks=true;
    } else if(format=="kitti_object") {
      input.frames=1;
      input.independent=input.calibrated=input.boxes=true;
    } else if(DatasetText(entry,"sampler")=="tum_prefix") {
      input.frames=12;
      input.sparse=input.recorded_clock=input.calibrated=true;
      input.odometry_reason="This RGB-only subset has gaps between frames.";
    } else {
      return {};
    }
    return input;
  }
};

// Remember which inputs were actually reported. Older recording entries have
// only a format and a few flags, so they require another open before we show the full matrix.
inline nlohmann::json SaveDatasetInput(const DatasetInput& input) {
  return {{"frames",input.frames},{"surround",input.surround},{"independent",input.independent},
    {"sparse",input.sparse},{"recorded_clock",input.recorded_clock},{"calibrated",input.calibrated},
    {"stereo",input.stereo},{"depth",input.depth},{"odometry",input.odometry},{"mapping",input.mapping},
    {"can_make_grid",input.can_make_grid},{"masks",input.masks},{"boxes",input.boxes},
    {"ego_state",input.ego_state},{"odometry_reason",input.odometry_reason}};
}

inline DatasetInput SavedDatasetInput(const nlohmann::json& record) {
  const auto profile=record.find("input_profile");
  if(profile==record.end()||!profile->is_object()||DatasetFrames(*profile,"frames")<1)return {};
  const auto& p=*profile;
  DatasetInput input;
  input.known=input.present=true;
  input.frames=DatasetFrames(p,"frames");
  input.surround=DatasetBool(p,"surround");
  input.independent=DatasetBool(p,"independent");
  input.sparse=DatasetBool(p,"sparse");
  input.recorded_clock=DatasetBool(p,"recorded_clock");
  input.calibrated=DatasetBool(p,"calibrated");
  input.stereo=DatasetBool(p,"stereo");
  input.depth=DatasetBool(p,"depth");
  input.odometry=DatasetBool(p,"odometry");
  input.mapping=DatasetBool(p,"mapping");
  input.can_make_grid=DatasetBool(p,"can_make_grid");
  input.masks=DatasetBool(p,"masks");
  input.boxes=DatasetBool(p,"boxes");
  input.ego_state=DatasetBool(p,"ego_state");
  input.odometry_reason=DatasetText(p,"odometry_reason");
  return input;
}

struct ToolContext {
  bool detector{};
  bool segmenter{};
  bool landmark_map{};
  bool occupancy_grid{};
  bool scene_snapshot{};
};

inline Capability AssessFeature(DatasetFeature feature,const DatasetInput& input,ToolContext context={}) {
  constexpr auto ready=CapabilityStatus::Ready, setup=CapabilityStatus::Setup;
  constexpr auto no=CapabilityStatus::Unavailable, unknown=CapabilityStatus::Unknown;
  if(feature==DatasetFeature::Scene)
    return context.scene_snapshot?Capability{ready,"Inspect the loaded scene and export its JSON."}:
      Capability{setup,"Open a SceneSnapshot JSON to inspect 3D boxes, vector maps and occupancy."};
  if(feature==DatasetFeature::Teacher)
    return {setup,"Open a teacher prediction SceneSnapshot and matching camera calibration and timestamps."};
  if(feature==DatasetFeature::Grid&&context.occupancy_grid)
    return {ready,"Plan a route or export the loaded occupancy grid."};
  if(feature==DatasetFeature::Relocalization&&context.landmark_map)
    return {ready,"Match a query frame against the current landmark map."};
  if(!input.known)return {unknown,"Open the recording to check its streams and calibration."};
  if(feature==DatasetFeature::Grid&&(!input.present||!input.can_make_grid))
    return {setup,input.mapping?
      "This recording lacks gravity and floor alignment. Import a ROS map YAML or try the grid demo.":
      "Open a ROS map YAML, try the grid demo, or build a floor-aligned 3D map."};
  if(!input.present)return {no,"Choose a dataset to use this tool."};
  if(feature==DatasetFeature::Surround)
    return input.surround?Capability{ready,"Stitch the four calibrated cameras onto a ground-plane image."}:
      Capability{no,"Requires a surround.json recording with four calibrated cameras."};
  if(input.surround)return {no,"This input is a surround rig. Use Surround view, or open a camera image separately."};

  switch(feature) {
    case DatasetFeature::Camera:return {ready,"Inspect the input image and its frame information."};
    case DatasetFeature::Detection:return context.detector?Capability{ready,"Detect objects as 2D image boxes."}:
      Capability{setup,"Install a 2D detector in Camera tools. A single image is enough."};
    case DatasetFeature::Segmentation:return context.segmenter?Capability{ready,"Predict a pixel mask with an installed model."}:
      Capability{setup,"Install a segmentation model. Dataset annotation masks are a separate option."};
    case DatasetFeature::Tracking:
      if(!input.temporal())return {no,"Needs consecutive camera frames. Independent images and sparse previews can run detection."};
      return context.detector?Capability{ready,"Enable tracking in 2D detection and play the recording in order."}:
        Capability{setup,"Install a 2D detector, then enable tracking and play the recording."};
    case DatasetFeature::Flow:
      if(!input.ordered())return {no,"Needs two ordered images from the same camera."};
      return {ready,input.sparse?"Compares neighboring samples. Gaps can reduce accuracy.":
                                 "Compares the current frame with the previous one."};
    case DatasetFeature::Quality:return {ready,"Measure image brightness, contrast and sharpness."};
    case DatasetFeature::MaskAnnotations:return input.masks?Capability{ready,"Display provided pixel labels where present."}:
      Capability{no,"This recording does not provide pixel-label masks. Try CamVid."};
    case DatasetFeature::BoxAnnotations:return input.boxes?Capability{ready,"Display provided 3D labels where present."}:
      Capability{no,"This recording does not provide 3D box annotations."};
    case DatasetFeature::Stereo:return input.stereo?Capability{ready,"Compute metric depth from the calibrated left and right images."}:
      Capability{no,"Requires a synchronized stereo pair with calibration in stereo.json."};
    case DatasetFeature::Trajectory:
      if(input.odometry)return {ready,input.calibrated?"Monocular ORB/KLT uses the camera images. Scale is arbitrary.":
                                                      "Uses approximate camera intrinsics. Scale is arbitrary."};
      return {no,input.odometry_reason.empty()?"Needs an ordered camera sequence with usable intrinsics.":input.odometry_reason};
    case DatasetFeature::Map3D:return input.mapping?Capability{ready,"Build a point cloud and metric camera trajectory."}:
      Capability{no,input.depth?"Depth is present. This recording needs registered optical depth in rgbd.json for mapping.":
                                 "Needs ordered RGB-D (rgbd.json) or calibrated stereo (stereo.json)."};
    case DatasetFeature::Relocalization:return input.mapping?Capability{setup,"Build a landmark map before locating a query frame."}:
      Capability{no,"Choose a mapping recording and build a landmark map first."};
    case DatasetFeature::Grid:return {setup,"Build a map with a floor-aligned metric frame before generating a grid."};
    case DatasetFeature::Adas:return input.temporal()&&input.boxes&&input.ego_state?
      Capability{ready,"Replay event rules using 3D boxes, ego speed and camera extrinsics."}:
      Capability{no,"Needs tracked metric boxes and ego state. Try a synthetic ADAS scenario."};
    default:return {no,"Tool unavailable."};
  }
}

} // namespace studio
