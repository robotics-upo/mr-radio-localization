"""Score one run with the authors' utils/plot_data.py (Table II, "Dataset").

The recorded topics are written as the CSV that plot_data.py expects (one
column per message field) and its plot_experiment_data() is called unchanged.
Only its two odometry origins are set, because the file ships with those of a
simulation: here they are the anchor priors of params_dataset.yaml.
"""
import contextlib
import csv
import importlib.util
import io
import os
import re
import sys

import numpy as np
import pandas as pd
import rosbag2_py
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation

PLOT_DATA = os.environ.get('PLOT_DATA', '/ws/utils/plot_data.py')
# Paper, Table II (Dataset rows) and Fig. 7 / Section IV-D.
PAPER = {'UAV ATE (m)': 1.44, 'UAV yaw RMSE (deg)': 5.74,
         'UGV ATE (m)': 0.94, 'UGV yaw RMSE (deg)': 11.4,
         'rel. translation error (m)': 1.1, 'rel. rotation error (deg)': 5.0}
# Pass criterion, fixed before the first run: at most 25 % above the paper.
MARGIN = 1.25
XYZ, XYZW = 'xyz', 'xyzw'


def pose_row(topic, msg):
    pose = msg.pose.pose
    row = {f'{topic}/pose/pose/position/{a}': getattr(pose.position, a) for a in XYZ}
    row.update({f'{topic}/pose/pose/orientation/{a}': getattr(pose.orientation, a)
                for a in XYZW})
    for i in (0, 1, 2, 5):
        value = msg.pose.covariance[7 * i]
        if topic.endswith('/odom'):
            row[f'{topic}/pose/covariance/[{i};{i}]'] = value
        else:
            row[f'{topic}/pose/covariance[{7 * i}]'] = value
    return row


def twist_row(topic, msg):
    return {f'{topic}/twist/twist/linear/{a}': getattr(msg.twist.twist.linear, a)
            for a in XYZ}


def export_csv(bag, path):
    """Write the bag as the PlotJuggler-like CSV read by plot_data.py."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=''),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    rows, counts = [], {}
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        msg = deserialize_message(data, types[topic])
        row = {'__time': stamp * 1e-9}
        if hasattr(msg, 'pose'):
            row.update(pose_row(topic, msg))
        if hasattr(msg, 'twist'):
            row.update(twist_row(topic, msg))
        rows.append(row)
        counts[topic] = counts.get(topic, 0) + 1
    rows.sort(key=lambda r: r['__time'])
    fields = sorted({key for row in rows for key in row})
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    for topic in sorted(types):
        print(f'[demo] recorded {counts.get(topic, 0):6d}  {topic}')


def load_authors_script(priors):
    spec = importlib.util.spec_from_file_location('plot_data', PLOT_DATA)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.AGV_ODOM_ORIGIN_POSE = priors['agv_anchor_prior']
    module.UAV_ODOM_ORIGIN_POSE = priors['uav_anchor_prior']
    return module


def poses(frame, topic):
    cols = ['__time'] + [f'{topic}/pose/pose/position/{a}' for a in XYZ] + [
        f'{topic}/pose/pose/orientation/{a}' for a in XYZW]
    return frame[cols].dropna().to_numpy()


def matrix(xyz, quat):
    out = np.eye(4)
    out[:3, 3] = xyz
    out[:3, :3] = Rotation.from_quat(quat).as_matrix()
    return out


def relative_errors(frame, origin_agv, origin_uav):
    """Per-sample error of the UWB transform, as in Fig. 7."""
    truth_inv = np.linalg.inv(np.linalg.inv(origin_uav) @ origin_agv)
    t0 = poses(frame, '/dll_node/pose_estimation')[0, 0]
    out = []
    for row in poses(frame, '/eliko_optimization_node/optimized_T'):
        err = truth_inv @ matrix(row[1:4], row[4:8])
        angle = Rotation.from_matrix(err[:3, :3]).magnitude()
        out.append((row[0] - t0, np.linalg.norm(err[:3, 3]), np.rad2deg(angle)))
    return np.array(out)


def synchronised(frame, csv_path, topic, anchor_topic, t_max, odom_topic=None):
    """Check: same errors, matched by absolute time instead of time since start.

    With odom_topic, score the raw odometry at the same nodes instead, placed on
    the map with the first ground-truth pose (which the method does not know).
    """
    graph = pd.read_csv(csv_path)
    graph = graph[graph.timestamp < graph.timestamp.iloc[0] + t_max]
    truth = poses(frame, topic)
    if odom_topic is None:
        last = poses(frame, anchor_topic)[-1]
        anchor = matrix(last[1:4], last[4:8])
    else:
        anchor = matrix(truth[0, 1:4], truth[0, 4:8])
        odom = poses(frame, odom_topic)
        nearest = [int(np.argmin(np.abs(odom[:, 0] - t))) for t in graph.timestamp]
        graph = graph.copy()
        graph[['position_x', 'position_y', 'position_z', 'orientation_x', 'orientation_y',
               'orientation_z', 'orientation_w']] = odom[nearest, 1:8]
    trans, yaw = [], []
    for _, node in graph.iterrows():
        i = int(np.argmin(np.abs(truth[:, 0] - node.timestamp)))
        if abs(truth[i, 0] - node.timestamp) > 0.5:
            continue
        est = anchor @ matrix(
            node[['position_x', 'position_y', 'position_z']].to_numpy(float),
            node[['orientation_x', 'orientation_y', 'orientation_z',
                  'orientation_w']].to_numpy(float))
        gt = matrix(truth[i, 1:4], truth[i, 4:8])
        trans.append(np.linalg.norm(est[:3, 3] - gt[:3, 3]))
        delta = (np.arctan2(est[1, 0], est[0, 0]) - np.arctan2(gt[1, 0], gt[0, 0]))
        yaw.append(np.arctan2(np.sin(delta), np.cos(delta)))
    return (np.sqrt(np.mean(np.square(trans))),
            np.rad2deg(np.sqrt(np.mean(np.square(yaw)))), len(trans))


def main():
    out = sys.argv[1]
    config = os.path.join(get_package_share_directory('uwb_localization'),
                          'config', 'params_dataset.yaml')
    with open(config, encoding='utf-8') as handle:
        priors = yaml.safe_load(handle)['pose_optimization_node']['ros__parameters']

    data_csv = os.path.join(out, 'data.csv')
    export_csv(os.path.join(out, 'recorded'), data_csv)
    authors = load_authors_script(priors)

    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        authors.plot_experiment_data(data_csv, out, 'dataset')
    with open(os.path.join(out, 'plot_data.log'), 'w', encoding='utf-8') as handle:
        handle.write(text.getvalue())
    ours = {}
    for robot, ate, yaw in re.findall(
            r'RMSE (UGV|UAV) ----> Translation: (\S+) m, Rotation: (\S+) º', text.getvalue()):
        ours[f'{robot} ATE (m)'] = float(ate)
        ours[f'{robot} yaw RMSE (deg)'] = float(yaw)

    frame = pd.read_csv(data_csv)
    errors = relative_errors(frame, authors.pose_to_matrix(priors['agv_anchor_prior']),
                             authors.pose_to_matrix(priors['uav_anchor_prior']))
    np.savetxt(os.path.join(out, 'relative_errors.csv'), errors, delimiter=',',
               header='time_s,translation_m,rotation_deg', comments='')
    window = errors[(errors[:, 0] > 60.0) & (errors[:, 0] <= 100.0)]
    if len(window):
        ours['rel. translation error (m)'] = float(np.median(window[:, 1]))
        ours['rel. rotation error (deg)'] = float(np.median(window[:, 2]))
    print(f'[demo] UWB transform: {len(errors)} estimates, {len(window)} in 60-100 s (median used)')

    for robot, topic, t_max in [('uav', '/dll_node/pose_estimation', 175.0),
                                ('agv', '/dll_node_arco/pose_estimation', 120.0)]:
        ate, yaw, count = synchronised(
            frame, os.path.join(out, f'{robot}_pose_graph.csv'), topic,
            f'/pose_graph_node/{robot}_anchor', t_max)
        print(f'[demo] check, matched by absolute time: {robot} ATE {ate:.3f} m, '
              f'yaw RMSE {yaw:.2f} deg ({count} nodes)')
        ate, yaw, _ = synchronised(
            frame, os.path.join(out, f'{robot}_pose_graph.csv'), topic, None, t_max,
            f'/{robot}/odom')
        print(f'[demo] baseline, raw odometry from the true start pose: {robot} ATE '
              f'{ate:.3f} m, yaw RMSE {yaw:.2f} deg')

    # The UAV prior of the parameter file is 0.7 m from the first true UAV pose.
    first = [matrix(row[1:4], row[4:8]) for row in (
        poses(frame, '/dll_node_arco/pose_estimation')[0],
        poses(frame, '/dll_node/pose_estimation')[0])]
    errors = relative_errors(frame, *first)
    window = errors[(errors[:, 0] > 60.0) & (errors[:, 0] <= 100.0)]
    if len(window):
        print('[demo] check, relative transform against the first true poses: '
              f'{np.median(window[:, 1]):.3f} m, {np.median(window[:, 2]):.2f} deg (not scored)')

    passed = True
    print(f'[demo] {"metric":28s} {"paper":>7s} {"limit":>7s} {"ours":>8s}')
    for name, paper in PAPER.items():
        value = ours.get(name, float('nan'))
        good = value <= MARGIN * paper
        passed &= good
        print(f'[demo] {name:28s} {paper:7.2f} {MARGIN * paper:7.2f} {value:8.3f} '
              f'{"ok" if good else "FAIL"}')
    print(f'[demo] RESULT: {"PASS" if passed else "FAIL"}')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
