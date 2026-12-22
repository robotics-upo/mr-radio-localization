---
venue: ICRA
year: 2026
repo: robotics-upo__mr-radio-localization
url: https://github.com/robotics-upo/mr-radio-localization
commit: c219c47
paper: Radio-based Multi-Robot Odometry and Relative Localization
languages: C++, Python
ros: ROS 2 Jazzy
upstream_docker: "Dockerfile present, not built (PX4 and Gazebo simulator image, multi-GB; it does not install the radar package that the dataset experiment needs)"
replication_files: docker/Dockerfile.demo, docker/demo/run_demo.sh, docker/demo/dataset_headless.launch.py, docker/demo/evaluate.py, docker/demo/fetch_dataset.sh
base_image: ros:jazzy-ros-base
gpu_required: "no"
data: "downloaded: the authors' real-world bag, Harvard Dataverse doi:10.7910/DVN/KNKWMJ (2.2 GB, 4.7 GB extracted, CC BY-SA 4.0)"
demo: replays the real-world UGV-UAV bag in real time through the full stack (UWB transform, radar pre-processing, pose graph) and scores it with the authors' plot_data.py against Table II (Dataset) and Fig. 7
run_command: "docker build -f docker/Dockerfile.demo -t mr-radio-localization:demo . && bash docker/demo/fetch_dataset.sh <data> && docker run --rm --shm-size=1g -v <data>:/data:ro -v <out>:/out mr-radio-localization:demo"
result: partial
result_detail: "published code fails the preset limits (paper + 25 %) in all 7 runs: UAV ATE 1.66-3.44 m vs 1.44, UGV 1.01-2.46 m vs 0.94; all radar keyframes share one cloud, so GICP compares a scan with itself; with that fixed (4 lines, optimised build) UAV 1.33 m / 4.3 deg and UGV 1.12 m / 12-13 deg vs 1.44 / 5.74 and 0.94 / 11.4 (3 runs); UWB transform 1.0 m / 4.5 deg from the first true poses vs about 1.1 / 5; the scored relative translation (config prior as reference) still fails; simulated missions not run"
fixes: "new headless Dockerfile without PX4/Gazebo and with the missing radar package; small_gicp, 4D-Radar-Odom and eliko_ros pinned; bag path as launch argument (upstream names an .mcap that is not the published file); odometry origins of plot_data.py set to the dataset; optional build arguments for Release and for the radar history fix (off by default)"
image_size: 4.6 GB
build_minutes: 9
work_minutes: 95
date: "2026-12-22"
---

## Summary

The localization stack builds on ROS 2 Jazzy and runs on the authors' public recording, scored with the authors' own evaluation script.

- **As published, it misses Table II.** All runs of the published code fail the criterion fixed beforehand. UAV ATE is 1.66 to 3.44 m (paper 1.44 m) and changes from run to run.
- **One bug explains it.** All radar keyframes share one point cloud, so scan matching compares a scan with itself and adds "did not move" constraints with a standard deviation of about 1 mm. The author fixed this in their own repository, of which this one is a fork, on 10 November 2026 (`b01257e`); the repository replicated here does not have the fix.
- **With those four lines changed, or with radar off, all four Table II numbers are within 25 % of the paper.** Fixed code: UAV 1.33 m and 4.3 deg (paper 1.44 m, 5.74 deg), UGV 1.12 m and 12 to 13 deg (paper 0.94 m, 11.4 deg).
- **The UWB relative transform matches Fig. 7** when the solver keeps up: 50 estimates (paper: 50), 1.0 m and 4.5 deg (paper: about 1.1 m and 5 deg), measured against the first ground-truth poses.

The result is `partial`: the published code fails, the match needs a fix, and the two simulated missions were not run.

## Repository

- `uwb_localization` (C++): dead reckoning of both robots, 4-DOF UAV-UGV transform from UWB ranges (RANSAC linear prior, then Ceres), and a two-robot pose graph with odometry, radar GICP and UWB constraints.
- `uwb_simulator` (Python): simple simulator for debugging. `UWBPX4Sim`: submodule with the PX4/Gazebo simulation.
- `utils/plot_data.py`: the authors' evaluation.
- External packages: `4D-Radar-Odom` (branch `arco-drone-integration`), `eliko_ros`, `small_gicp`.
- Issues are disabled and there is only the `main` branch. The author's own repository (this one is a fork of it), `amartinezsilva/mr-radio-localization`, is newer (November 2026) and documents the dataset run.

## Steps

1. **Target and criterion, written before the first run.** Table II, rows "Dataset", and Fig. 7, with `params_dataset.yaml`, the plain `colcon build` of the README and real-time playback. Each run passes if all six numbers are at most 25 % above the paper: UAV ATE 1.80 m, UAV yaw 7.18 deg, UGV ATE 1.175 m, UGV yaw 14.25 deg, median error of the UWB transform between 60 and 100 s 1.375 m and 6.25 deg. `success` needs three passing runs. The criterion was not changed.
2. **Upstream Dockerfile.** Not built. It clones and prepares PX4 and Gazebo for the simulation and never installs `radar_odom`, which `localization_dataset.launch.py` needs. `docker/Dockerfile.demo` holds only the localization stack, with pinned dependencies (`small_gicp` v1.0.1, `4D-Radar-Odom` f4ff94e, `eliko_ros` 594f897). It built at the first attempt.
3. **Launch file.** Upstream hard-codes `experiment1_gt_v2_0/experiment1_gt_v2_0.mcap` (`localization_dataset.launch.py:16`); the published archive holds `experiment1_gt_v2/experiment1_gt_v2_0.db3`. The headless copy takes the bag path as an argument, records the outputs and stops when the bag ends.
4. **Evaluation.** The recorded topics are written as the CSV that `plot_data.py` reads, and its `plot_experiment_data()` is called unchanged. Its odometry origins (lines 23-24) are those of a simulation, so they are set to the anchor priors of `params_dataset.yaml`. Matching by absolute time instead of time since start gives the same ATE to within 0.01 m.
5. **Three criterion runs: FAIL, FAIL, FAIL.** A fourth run, with the final image, also fails. The solves were slow (0.38 to 0.48 s for the transform, paper 0.140 s): `CMakeLists.txt` sets no build type, so a plain `colcon build` is not optimised, and the host was shared.
6. **Optimised build** (`BUILD_TYPE=Release`, two runs): solves take 2 ms and 6-7 ms. The transform now matches Fig. 7, but the ATE is worse (UAV 3.30 and 3.44 m).
7. **Reference of the relative transform.** `uav_anchor_prior` (`params_dataset.yaml:56`) is 0.72 m from the first UAV ground-truth pose (15.942, 22.979, 0.900). Against the first ground-truth poses, which a commented block of `plot_data.py` (line 700) uses, the error is 1.0 m; against the prior it is 1.6 m. The scored number still uses the prior, chosen before the first run, so it stays FAIL; the other is printed as "not scored".
8. **Cause of the high ATE.** In all seven runs of the published code, 53 to 64 % of the accepted radar constraints have a GICP score of 0.000000 and no motion (134 of 252 and 142 of 260 in the two Release runs, all below 1 mm), although keyframes are at least 0.5 m or 15 deg apart. `Measurements::radar_scan` is a shared pointer (`posegraph.hpp:66`); each keyframe stores the pointer (`poseOptimization.cpp:1276`, `1413`) and the next one overwrites the cloud behind it (`1259`, `1397`). The score becomes the variance (`1073`), here about 1e-6 m².
9. **Tests of that cause**, all with the optimised build: radar off (one run), the four-line fix alone (two runs), and the author's repository at 151c5b1 (two runs). All five meet the four Table II limits.

## Result

"Rel." is the UWB transform error, median between 60 and 100 s. The first of the two columns uses the config prior (scored), the second the first ground-truth poses (not scored).

| Run | UAV ATE (m) | UAV yaw (deg) | UGV ATE (m) | UGV yaw (deg) | Rel. scored | Rel. first GT | Demo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Paper** (Table II, Fig. 7) | 1.44 | 5.74 | 0.94 | 11.4 | about 1.1 m, 5 deg | about 1.1 m, 5 deg | |
| Limit | 1.80 | 7.18 | 1.175 | 14.25 | 1.375 m, 6.25 deg | | |
| Published, run 1 | 3.10 | 9.70 | 1.30 | 12.8 | 2.18 m, 1.8 deg | 1.81 m, 1.9 deg | FAIL |
| Published, run 2 | 2.29 | 11.2 | 1.53 | 12.4 | 2.45 m, 8.3 deg | 1.95 m, 8.2 deg | FAIL |
| Published, run 3 | 1.66 | 10.7 | 1.01 | 10.3 | 1.96 m, 7.2 deg | 1.38 m, 7.1 deg | FAIL |
| Published, run 4 (shipped image) | 1.79 | 6.76 | 1.28 | 10.4 | 1.92 m, 5.7 deg | 1.36 m, 5.6 deg | FAIL |
| Published, playback 0.33x | 1.97 | 10.3 | 1.31 | 11.9 | 1.73 m, 4.6 deg | 1.14 m, 4.5 deg | FAIL |
| Published, Release, run 1 | 3.44 | 12.6 | 1.70 | 13.0 | 1.63 m, 4.7 deg | 1.02 m, 4.5 deg | FAIL |
| Published, Release, run 2 | 3.30 | 6.44 | 2.46 | 16.5 | 1.62 m, 4.7 deg | 1.01 m, 4.6 deg | FAIL |
| Release, radar off | 1.35 | 4.41 | 1.12 | 12.7 | 1.64 m, 4.7 deg | 1.03 m, 4.6 deg | FAIL |
| Release, radar fix, run 1 | 1.34 | 4.33 | 1.12 | 12.1 | 1.62 m, 4.7 deg | 1.01 m, 4.5 deg | FAIL |
| Release, radar fix, run 2 | 1.33 | 4.25 | 1.11 | 13.0 | 1.63 m, 4.7 deg | 1.01 m, 4.6 deg | FAIL |
| Release, radar fix, run 3 (built with the two build arguments) | 1.36 | 4.41 | 1.12 | 11.7 | 1.62 m, 4.6 deg | 1.01 m, 4.5 deg | FAIL |
| Author's repository, run 1 | 1.25 | 5.08 | 1.17 | 13.6 | 1.63 m, 4.7 deg | 1.01 m, 4.6 deg | FAIL |
| Author's repository, run 2 | 1.22 | 4.33 | 1.15 | 13.1 | 1.63 m, 4.7 deg | 1.01 m, 4.5 deg | FAIL |

The last six rows fail only on the scored relative translation (limit 1.375 m).

Solver runs and mean time per solve (Table III, "Dataset"; our times are only indicative, the host was shared):

| | UWB transform | Pose graph |
| --- | --- | --- |
| Paper | 50, 0.140 s | 226, 0.118 s |
| Published, runs 1-4 | 41-47, 0.38-0.48 s | 161-169, 0.37-0.43 s |
| Published, Release | 50, 0.002 s | 304-309, 0.006-0.007 s |

Output of the shipped image (published code, run 4):

```
[demo] bag /data/experiment1_gt_v2, rate 1.0
[demo] UWB transform: 44 estimates, 22 in 60-100 s (median used)
[demo] check, matched by absolute time: uav ATE 1.789 m, yaw RMSE 6.78 deg (93 nodes)
[demo] baseline, raw odometry from the true start pose: uav ATE 0.662 m, yaw RMSE 0.96 deg
[demo] check, matched by absolute time: agv ATE 1.267 m, yaw RMSE 8.85 deg (34 nodes)
[demo] baseline, raw odometry from the true start pose: agv ATE 0.880 m, yaw RMSE 6.80 deg
[demo] check, relative transform against the first true poses: 1.359 m, 5.62 deg (not scored)
[demo] metric                         paper   limit     ours
[demo] UAV ATE (m)                     1.44    1.80    1.787 ok
[demo] UAV yaw RMSE (deg)              5.74    7.18    6.755 ok
[demo] UGV ATE (m)                     0.94    1.17    1.276 FAIL
[demo] UGV yaw RMSE (deg)             11.40   14.25   10.384 ok
[demo] rel. translation error (m)      1.10    1.38    1.920 FAIL
[demo] rel. rotation error (deg)       5.00    6.25    5.744 ok
[demo] RESULT: FAIL
```

### Findings for the authors

1. **Radar history shares one cloud** (step 8). Already fixed in the author's repository, not in this repository. With the fix almost no radar constraint is accepted (6 and 9 in the two runs, against 252 and 260 without it), so on this recording the result is close to that with radar off. The author's newer code, which has further changes, accepts 117 and 114.
2. **No default build type.** The author's repository now defaults to Release.
3. **Bag name** in `localization_dataset.launch.py`: it expects an `.mcap` file, in line with the README's advice to convert the bag, but also a folder name (`experiment1_gt_v2_0`) that is not the one in the archive. Jazzy plays the published `.db3` directly. The author's repository now uses the published name.
4. **`uav_anchor_prior`** is 0.72 m from the first ground-truth pose; the author's repository still has the same value.
5. **"Mean RMSE" of the relative transform** (`plot_data.py:381-398`) is `sqrt(mean(norm))`: the errors are not squared, and the rotation is a square root of radians converted to degrees. Were the 0.57 m and 22.9 deg of Section IV-C computed this way? Not confirmed.
6. **Raw odometry is a strong baseline here.** Placed at the true start pose, which the method does not know, it gives 0.64 to 0.71 m (UAV) and 0.81 to 1.11 m (UGV) at the same nodes.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/robotics-upo__mr-radio-localization.git
cd robotics-upo__mr-radio-localization
docker build -f docker/Dockerfile.demo -t mr-radio-localization:demo .
bash docker/demo/fetch_dataset.sh <data>
mkdir -p <out> && chmod a+w <out>
docker run --rm --shm-size=1g -v <data>:/data:ro -v <out>:/out mr-radio-localization:demo
```

A run takes about 4.5 minutes and leaves the figures, CSV files and logs in `<out>`.

- Optimised build: `--build-arg BUILD_TYPE=Release`.
- Optimised build with the radar fix: `--build-arg BUILD_TYPE=Release --build-arg RADAR_HISTORY_FIX=1`.
- Slower playback: `-e RATE=0.33`.

## Limitations / notes

- Only the real-world dataset was replicated. Missions 1 and 2 (Table II), Fig. 5 and the linear-method comparison need the PX4/Gazebo simulation and were not run. Table I and Fig. 8 were not compared.
- The published code is newer than the paper's experiments. The same pointer sharing is in the September 2025 version of the author's repository (69ccd76). How the paper's run reached 1.44 m with it is not known: the ATE depends on the solver speed and varies between runs.
- Runs limited to 3 CPU cores, builds with at most 3 jobs, CPU only, on a shared computer (1-minute load average 5 to 26).
- `small_gicp` is pinned to v1.0.1; upstream takes the latest version.
- The author's repository was run at 151c5b1 with the same launch and evaluation files, without its optional GTSAM backend.

## Reviewer note (2026-12-22)

- The table was compared with the logs of all 12 runs: all values agree. In the source, `radar_scan` is a shared pointer and each new keyframe writes into the same cloud (`poseOptimization.cpp:1259` and `1397`), as described.
- Corrected: this repository is the fork. GitHub gives `amartinezsilva/mr-radio-localization`, the first author's repository, as its parent; that one is 42 commits ahead and has the radar fix.
- The result stays `partial`. The published code misses Table II, and the two versions that meet its four values are a patched one and the author's newer code, both run with an optimised build. The scored relative translation fails everywhere because of the reference chosen before the runs; it was not changed. The simulated missions were not run.
- Raw odometry placed at the true start pose is more accurate than the pose graph for the UAV. The comparison is not like for like, since the method does not know that pose.
- Run 3 of the radar fix was added during the PR preparation, to test the build arguments given in the pull request.
