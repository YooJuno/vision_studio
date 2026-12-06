# Visual SLAM, VO and VIO research references

Checked against primary papers, author repositories and their license files on
**2026-12-06**. The machine-readable catalog is
[research_slam.json](../config/research_slam.json).

All 14 entries have status **reference**, installed **false** and executable
**false**. This catalog does not install engines, fetch checkpoints, claim
cross-platform engine support or substitute a built-in VO baseline for a paper's
implementation. The independently implemented ORB/KLT VO demonstrations in the
Studio are not ORB-SLAM3, DPVO or any other method below.

## Comparison tracks

| Track | Method and primary paper | Author code | Input / scale | Loop handling and integration focus |
| --- | --- | --- | --- | --- |
| Classical | [ORB-SLAM3, 2021](https://arxiv.org/abs/2007.11898) | [UZ-SLAMLab](https://github.com/UZ-SLAMLab/ORB_SLAM3) | Mono, stereo, RGB-D, optional IMU; scale depends on profile | Loop closure, relocalization and map reuse; distinguish pure mono from inertial or stereo experiments. |
| Classical | [OpenVINS, 2020](https://pgeneva.com/downloads/papers/Geneva2020ICRA.pdf) | [RPNG](https://github.com/rpng/open_vins) | Camera + IMU; metric after valid initialization | Core estimator is VIO with sparse SLAM features; global loop closure is an extension. |
| Classical | [VINS-Mono related paper](https://arxiv.org/abs/1708.03852), VINS-Fusion release 2019 | [HKUST](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion) | Stereo or camera + IMU; metric | Optional loop-fusion node. The repository explicitly says the related papers do not exactly describe all Fusion code. |
| Classical | [DSO, 2016 preprint](https://arxiv.org/abs/1607.02565) | [Jakob Engel](https://github.com/JakobEngel/dso) | Mono; arbitrary scale | Direct photometric VO; no core loop closure. Preserve exposure, response and vignette calibration. |
| Learned | [DROID-SLAM, 2021](https://arxiv.org/abs/2108.10869) | [Princeton](https://github.com/princeton-vl/DROID-SLAM) | Mono, stereo, RGB-D; profile-dependent scale | Dense correspondence and global bundle adjustment. Keep frontend/backend and visualization GPU settings in each run. |
| Learned | [DPVO, 2023](https://arxiv.org/abs/2208.04726) | [Princeton](https://github.com/princeton-vl/DPVO) | Mono; arbitrary scale | Learned patch VO profile, without loop closure; a speed-focused learned baseline candidate. |
| Learned | [Deep Patch Visual SLAM, 2024](https://arxiv.org/abs/2408.01654) | [Princeton, same repository](https://github.com/princeton-vl/DPVO) | Mono; arbitrary scale | Neural and classical loop mechanisms extend DPVO. Record both loop switches explicitly. |
| Foundation | [MASt3R-SLAM, CVPR 2025](https://arxiv.org/abs/2412.12392) | [Authors](https://github.com/rmurai0610/MASt3R-SLAM) | Mono, known-calibration variant; learned scale prior | Dense pointmap tracking, fusion and global loop optimization; dense-map inspection candidate. |
| Foundation | [VGGT-SLAM 1.0, 2025](https://arxiv.org/abs/2505.12549) | [MIT-SPARK version1.0 branch](https://github.com/MIT-SPARK/VGGT-SLAM/tree/version1.0) | Mono; projective or scale-ambiguous | SL(4) and optional Sim(3) submap alignment. Keep version1.0 separate from current main. |
| Foundation | [VGGT-SLAM 2.0, RSS 2026](https://arxiv.org/abs/2601.19887) | [MIT-SPARK](https://github.com/MIT-SPARK/VGGT-SLAM) | RGB; learned scale prior | Updated graph design and attention-assisted loop verification. Optional open-set 3D detection is a separate capability. |
| Foundation | [VGGT-SLAM++, CVPRW 2026](https://arxiv.org/abs/2604.06830) | [Authors](https://github.com/Leopardise/vggt-slam-pp) | Mono; learned scale prior | DEM covisibility, visual place retrieval and corrective Sim(3) backend. |
| Foundation + IMU | [FoundationVIO, October 2026 preprint](https://arxiv.org/abs/2610.14951) | [Oxford ORI](https://github.com/ori-drs/FoundationVIO) | Camera + IMU; metric-scale constraints | Feed-forward geometry plus inertial factor graph; odometry-only and loop-closing modes. |
| NVIDIA runtime | [cuVSLAM, 2025 technical report](https://arxiv.org/abs/2506.04359) | [NVIDIA](https://github.com/nvidia-isaac/cuVSLAM) | Mono, RGB-D, overlapping multi-camera, stereo + IMU; profile-dependent scale | SLAM, map reuse and optional AnyLoc global localization; version-specific runtime profiles matter. |
| LiDAR fusion bridge | [FAST-LIVO2, 2024 preprint](https://arxiv.org/abs/2408.14035) | [HKU MARS](https://github.com/hku-mars/FAST-LIVO2) | LiDAR + camera + IMU; metric | Direct multisensor odometry; included for future LiDAR/Vision integration, not as a camera-only or globally loop-closing method. |

The 2026 entries are confirmed public references rather than extrapolated
roadmap names. [VGGT-SLAM's current README](https://github.com/MIT-SPARK/VGGT-SLAM)
records the 2.0 release and a June 2026 real-time/visualizer update.
[VGGT-SLAM++](https://github.com/Leopardise/vggt-slam-pp) provides its public
CVPRW 2026 implementation. [FoundationVIO](https://github.com/ori-drs/FoundationVIO)
provides code for its October 2026 preprint.

## Runtime and model availability

The following are upstream requirements or author experiment descriptions,
not measurements on this computer:

- ORB-SLAM3, OpenVINS, VINS-Fusion and DSO are CPU-oriented native baselines.
  Vocabulary and calibration files are distinct from learned checkpoints.
- DROID-SLAM's [official requirements](https://github.com/princeton-vl/DROID-SLAM#requirements)
  state at least 11 GB GPU memory for its demos; some evaluation configurations
  need 24 GB. Its CUDA extensions are not a native Apple GPU implementation.
- DPVO/DPV-SLAM's [official setup](https://github.com/princeton-vl/DPVO#setup-and-installation)
  documents Ubuntu/CUDA and model downloads. The DPV-SLAM paper's memory results
  are tied to its own configuration; they are not a guaranteed Studio minimum.
- MASt3R-SLAM's [author implementation](https://github.com/rmurai0610/MASt3R-SLAM)
  uses CUDA/PyTorch and links model/retrieval checkpoints; the reported experiments
  use an RTX 4090, which is not stated as a universal hardware minimum.
- VGGT-family methods require their upstream geometric/retrieval models.
  Frame/submap sizes, dense outputs and loop settings affect resource use.
  VGGT-SLAM++ has no separate trained checkpoint of its own.
- FoundationVIO's [README](https://github.com/ori-drs/FoundationVIO) describes a
  tested CUDA 12.8 setup with more than 12 GB VRAM and first-run model downloads.
- cuVSLAM's [official platform/runtime tables](https://github.com/nvidia-isaac/cuVSLAM)
  describe Ubuntu/NVIDIA runtime builds. Optional AnyLoc place recognition has a
  separate TensorRT engine-building step.
- FAST-LIVO2 needs the calibrated, synchronized three-sensor input. Its authors
  also provide a [2025 resource-constrained-platform study](https://arxiv.org/abs/2501.13876).

## Scale and evaluation contract

Every future adapter should export the original timestamps, pose frame IDs,
quaternion order, pose direction, valid/lost status, scale status and exact
configuration/checkpoint revision. Sensor transforms should be explicit:
camera optical coordinates are not the same frame as a vehicle's forward-left-up
coordinates or the IMU body frame.

RGB-only mono geometry does not obtain a physical distance measurement merely
because a model was trained on metric data. This distinction is discussed
directly in the [FoundationVIO paper](https://arxiv.org/abs/2610.14951).
Keep learned scale priors, unscaled trajectories and sensor-constrained metric
trajectories as different statuses.

For offline evaluation, time-associate poses before computing errors. Choose
SE(3) alignment for compatible metric trajectories and explicitly label Sim(3)
alignment when scale is estimated for comparison. Keep raw results unchanged.
Do not overlay unscaled VO with meter-valued 3D boxes as though their scale were
already compatible.

Report ATE/RPE only when compatible ground truth exists. Record tracking-loss
and recovery intervals, loop corrections, source resolution/rate, accepted
frames, compute latency and memory. Separate model/engine initialization,
image decoding, inference/optimization and display cost. A paper's FPS is not
the Studio's input-to-display latency.

SLAM and odometry adapters consume ordered frames and synchronized sensor
measurements. A viewer may display the newest available result, but evaluation
must not silently discard intermediate estimator inputs.

## Code and checkpoint terms

The catalog records code licenses separately from checkpoint availability.
Source links point at the author's own license files:

- [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/master/LICENSE),
  [OpenVINS](https://github.com/rpng/open_vins/blob/master/LICENSE),
  [VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion/blob/master/LICENCE)
  and [DSO](https://github.com/JakobEngel/dso/blob/master/LICENSE): GPL-3.0.
- [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM/blob/main/LICENSE):
  BSD-3-Clause; [DPVO/DPV-SLAM](https://github.com/princeton-vl/DPVO/blob/main/LICENSE):
  MIT. Dependencies and checkpoint notices remain separate.
- [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM/blob/main/LICENSE.md):
  CC-BY-NC-SA-4.0. Its upstream pretrained models have a separate
  [NAVER checkpoint notice](https://github.com/naver/mast3r/blob/mast3r_sfm/CHECKPOINTS_NOTICE).
- [VGGT-SLAM](https://github.com/MIT-SPARK/VGGT-SLAM/blob/main/LICENSE) and
  [VGGT-SLAM++](https://github.com/Leopardise/vggt-slam-pp/blob/main/LICENSE):
  BSD-2-Clause code, with the [VGGT license](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt)
  and other model terms retained separately.
- [FoundationVIO](https://github.com/ori-drs/FoundationVIO/blob/main/LICENSE):
  GPL-3.0 code. Its README distinguishes the noncommercial DA3 Giant/Large and
  VGGT-Omega model terms.
- [cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM/blob/main/LICENSE):
  NVIDIA Community License with NVIDIA-platform terms.
- [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2/blob/main/LICENSE):
  GPL-2.0.

Engine integration should remain isolated from rendering and data playback.
The cross-platform Studio can inspect imported results even when a particular
engine runs on a separately configured Ubuntu/CUDA worker. That is an integration
design recommendation, not a claim that such remote execution is implemented.
