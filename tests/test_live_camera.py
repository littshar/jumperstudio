"""Offscreen smoke checks for camera capture and streaming retargeting."""

from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QCoreApplication, QTimer

import rtmlib
import app.core.live_camera as live_camera


class _FakeCapture:
    def __init__(self, *_args):
        self.open = True

    def isOpened(self):
        return self.open

    def set(self, *_args):
        return True

    def read(self):
        time.sleep(0.02)
        return True, np.zeros((240, 320, 3), dtype=np.uint8)

    def release(self):
        self.open = False


class _FakePoseEstimator:
    last_options = {}

    def __init__(self, **_kwargs):
        self.__class__.last_options = _kwargs
        self.det_model = self
        self.pose_model = self
        self.session = self

    def get_providers(self):
        if self.last_options.get("backend") == "onnxruntime":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def __call__(self, frame, bboxes=None):
        if bboxes is None:
            return np.empty((0, 4), dtype=np.float32)
        points = np.zeros((1, 26, 2), dtype=np.float32)
        scores = np.ones((1, 26), dtype=np.float32)
        points[0, :, 0] = 160
        points[0, :, 1] = 100
        return points, scores



def _camera_worker_check(app: QCoreApplication) -> None:
    live_camera.cv2.VideoCapture = _FakeCapture
    rtmlib.BodyWithFeet = _FakePoseEstimator
    worker = live_camera.LiveCameraWorker()
    frames, poses, errors = [], [], []
    worker.frame_ready.connect(frames.append)

    def got_pose(pose):
        poses.append(pose)
        QTimer.singleShot(100, worker.stop)

    worker.pose_ready.connect(got_pose)
    worker.failed.connect(errors.append)
    worker.start()
    QTimer.singleShot(6000, app.quit)
    worker.finished.connect(app.quit)
    app.exec()
    worker.wait(2000)
    assert frames, "camera worker produced no preview frames"
    assert poses, "camera worker produced no pose samples"
    assert not errors, errors
    assert "shoulder_l" in poses[0]["xy"]
    assert live_camera.LiveCameraWorker._pose_has_core(poses[0]["xy"])
    assert tuple(frames[-1][100, 160]) == (60, 140, 255), \
        "live preview frame is missing the pose overlay"
    import onnxruntime as ort
    if "CUDAExecutionProvider" in ort.get_available_providers():
        assert _FakePoseEstimator.last_options["device"] == "cuda"
        assert _FakePoseEstimator.last_options["backend"] == "onnxruntime"


def _retarget_worker_check(app: QCoreApplication) -> None:
    worker = live_camera.LiveRetargetWorker()
    results, errors = [], []
    worker.reference_ready.connect(results.append)
    worker.update_failed.connect(errors.append)
    worker.start()

    base = {
        "nose": (320, 95), "neck": (320, 135),
        "shoulder_l": (350, 145), "shoulder_r": (290, 145),
        "elbow_l": (365, 185), "elbow_r": (275, 185),
        "wrist_l": (370, 225), "wrist_r": (270, 225),
        "hip_l": (340, 235), "hip_r": (300, 235),
        "knee_l": (345, 300), "knee_r": (295, 300),
        "ankle_l": (350, 365), "ankle_r": (290, 365),
    }
    for frame in range(live_camera._LIVE_WINDOW_FRAMES):
        coords = {
            name: np.asarray((x + 1.5 * math.sin(frame / 6), y), dtype=float)
            for name, (x, y) in base.items()
        }
        worker.submit_pose({
            "time": frame * live_camera._RETARGET_INTERVAL_S,
            "xy": coords,
            "confidence": {name: 0.95 for name in coords},
        })

    QTimer.singleShot(10000, app.quit)
    worker.reference_ready.connect(app.quit)
    app.exec()
    worker.stop()
    worker.wait(5000)
    assert results, errors or "retarget worker produced no rolling reference"
    table = results[0]["table"]
    assert len(table.times) == live_camera._LIVE_WINDOW_FRAMES
    assert np.isfinite(table.base_z).all()


def _keypoint_filter_check() -> None:
    base = {
        "nose": (320, 95), "neck": (320, 135),
        "shoulder_l": (350, 145), "shoulder_r": (290, 145),
        "elbow_l": (365, 185), "elbow_r": (275, 185),
        "wrist_l": (370, 225), "wrist_r": (270, 225),
        "hip_l": (340, 235), "hip_r": (300, 235),
        "knee_l": (345, 300), "knee_r": (295, 300),
        "ankle_l": (350, 365), "ankle_r": (290, 365),
    }
    samples = []
    for frame in range(live_camera._LIVE_WINDOW_FRAMES):
        coords = {name: np.asarray(point, dtype=float)
                  for name, point in base.items()}
        if frame == 4:
            coords["wrist_l"] = np.asarray((620, 10), dtype=float)
        confidence = {name: 0.95 for name in coords}
        if frame == 4:
            coords["ankle_l"] = np.asarray((10, 10), dtype=float)
            confidence["ankle_l"] = 0.05
        samples.append({"xy": coords, "confidence": confidence})
        samples[-1]["time"] = frame * live_camera._RETARGET_INTERVAL_S

    kps = live_camera.LiveRetargetWorker._keypoints(samples)
    assert np.allclose(kps.xy("wrist_l")[4], base["wrist_l"]), \
        "one-frame wrist outlier moved the retarget source"
    assert np.allclose(kps.xy("ankle_l")[4], base["ankle_l"]), \
        "low-confidence ankle outlier moved the retarget source"
    partial = {name: np.asarray(point, dtype=float)
               for name, point in base.items()}
    for name in ("elbow_l", "elbow_r", "wrist_l", "wrist_r"):
        partial[name][:] = np.nan
    assert not live_camera.LiveCameraWorker._pose_has_core(partial), \
        "partial object-like keypoints passed the live pose gate"


def _live_command_smoothing_check() -> None:
    from types import SimpleNamespace

    previous = SimpleNamespace(
        base_z=np.asarray([0.1, 0.2]), roll=np.asarray([0.0, 10.0]),
        pitch=np.asarray([0.0, 0.0]), yaw=np.asarray([170.0, 179.0]),
        leg_sway=np.asarray([0.0, 0.0]), jump=np.asarray([0.0, 0.0]),
        raise_l=np.asarray([0.0, 0.0]), raise_r=np.asarray([0.0, 0.0]),
        claw={"LF_J0_joint": np.asarray([0.0, 0.2])},
        foot_lift={"LM": np.asarray([0.0, 0.1])},
    )
    current = SimpleNamespace(
        base_z=np.asarray([0.3, 0.4]), roll=np.asarray([20.0, 30.0]),
        pitch=np.asarray([0.0, 0.0]), yaw=np.asarray([-179.0, -170.0]),
        leg_sway=np.asarray([0.0, 0.0]), jump=np.asarray([0.0, 1.0]),
        raise_l=np.asarray([0.0, 0.0]), raise_r=np.asarray([0.0, 0.0]),
        claw={"LF_J0_joint": np.asarray([0.4, 0.6])},
        foot_lift={"LM": np.asarray([0.2, 0.3])},
    )
    live_camera.LiveRetargetWorker._smooth_live_table(
        previous, current, elapsed_s=0.1)
    alpha = min(
        live_camera._LIVE_COMMAND_ALPHA,
        1.0 - np.exp(-0.1 / live_camera._LIVE_FILTER_TIME_S),
    )
    assert current.roll[-1] <= 10.0 + live_camera._LIVE_BODY_RATE_DEG_S * 0.1
    assert current.claw["LF_J0_joint"][-1] <= (
        0.2 + live_camera._LIVE_CLAW_RATE_RAD_S * 0.1)
    assert np.isclose(current.yaw[-1], 179.0 + alpha * 11.0), \
        "yaw endpoint was not smoothed across the angle wrap"
    assert np.isclose(previous.roll[-1], 10.0), \
        "smoothing mutated the previous reference"


def main() -> int:
    app = QCoreApplication.instance() or QCoreApplication([])
    _camera_worker_check(app)
    _retarget_worker_check(app)
    _keypoint_filter_check()
    _live_command_smoothing_check()
    print("live camera checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
