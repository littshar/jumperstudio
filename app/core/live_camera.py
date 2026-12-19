"""Live-camera pose estimation and continuous dance retargeting."""

from __future__ import annotations

import threading
import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from app.core.crab_model import CrabModel
from app.core.retarget import (
    KP_NAMES,
    SKELETON_EDGES,
    Keypoints,
    build_crab_commands,
    compute_human_channels,
)

_HALPE_INDEX = {
    "nose": 0,
    "neck": 18,
    "shoulder_l": 5,
    "shoulder_r": 6,
    "elbow_l": 7,
    "elbow_r": 8,
    "wrist_l": 9,
    "wrist_r": 10,
    "hip_l": 11,
    "hip_r": 12,
    "knee_l": 13,
    "knee_r": 14,
    "ankle_l": 15,
    "ankle_r": 16,
}
_POSE_CONFIDENCE = 0.25
_LIVE_WINDOW_FRAMES = 5
_RETARGET_INTERVAL_S = 1.0 / 60.0
_MIN_LIVE_QUALITY = 0.12
_MIN_CORE_COVERAGE = 0.45
_LIVE_COMMAND_ALPHA = 0.6
_MIN_POSE_JOINTS = 7
_LIVE_FILTER_TIME_S = 0.12
_LIVE_CLAW_RATE_RAD_S = 1.8
_LIVE_BODY_RATE_DEG_S = 120.0
_LIVE_HEIGHT_RATE_M_S = 0.08
_CORE_JOINTS = (
    "neck", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r",
    "wrist_l", "wrist_r", "hip_l", "hip_r",
)


class _LatestCameraFrame:
    """Keep camera capture flowing while pose inference works on the newest frame."""

    def __init__(self, capture, failed):
        self.capture = capture
        self.failed = failed
        self.condition = threading.Condition()
        self.latest = None
        self.sequence = 0
        self.stopping = threading.Event()
        self.thread = threading.Thread(
            target=self._read_loop, name="camera-frame-reader", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _read_loop(self) -> None:
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetThreadPriority(kernel32.GetCurrentThread(), 1)
        except (AttributeError, OSError):
            pass
        while not self.stopping.is_set():
            ok, frame = self.capture.read()
            if not ok or frame is None:
                if not self.stopping.is_set():
                    self.failed("摄像头读取画面失败")
                return
            with self.condition:
                self.latest = frame
                self.sequence += 1
                self.condition.notify_all()

    def read_latest(self, after_sequence: int):
        with self.condition:
            self.condition.wait_for(
                lambda: self.stopping.is_set()
                or self.sequence != after_sequence,
                timeout=0.05)
            if self.stopping.is_set() or self.latest is None:
                return after_sequence, None
            return self.sequence, self.latest.copy()

    def stop(self) -> None:
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2.0)


class LiveCameraWorker(QThread):
    """Read the camera continuously and emit pose samples without recording."""

    frame_ready = Signal(object)
    pose_ready = Signal(object)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, device: int = 0, parent=None):
        super().__init__(parent)
        self.device = device
        self._stop_requested = threading.Event()

    def stop(self) -> None:
        self._stop_requested.set()

    def run(self) -> None:
        cv2.setNumThreads(4)
        cap = None
        reader = None
        try:
            from rtmlib import BodyWithFeet

            self.status.emit("正在加载实时姿态模型…")
            estimator, compute_device = self._load_estimator(BodyWithFeet)
            detector = estimator.det_model
            pose_model = estimator.pose_model
            cap = cv2.VideoCapture(self.device, cv2.CAP_DSHOW)
            if not cap.isOpened():
                raise RuntimeError("无法打开摄像头，请检查连接或占用情况")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            reader = _LatestCameraFrame(
                cap, lambda message: self.failed.emit(message))
            reader.start()
            self.status.emit(f"摄像头实时分析中 · {compute_device}")
            tracked_box = None
            tracked_box_time = 0.0
            frame_index = 0
            captured_sequence = 0
            while not self._stop_requested.is_set():
                captured_sequence, frame = reader.read_latest(captured_sequence)
                if frame is None:
                    continue
                now = time.monotonic()
                # Sports2D detects every frame. Reusing an old box while the
                # dancer moves shifts the pose crop and bends the skeleton.
                # Run detection on each analyzed frame so the crop follows
                # the current body position.
                if frame_index % 3 == 0:
                    detections = detector(frame)
                    if len(detections):
                        areas = ((detections[:, 2] - detections[:, 0])
                                 * (detections[:, 3] - detections[:, 1]))
                        detected_box = detections[int(np.argmax(areas))]
                        if tracked_box is None:
                            tracked_box = detected_box.astype(float)
                        else:
                            tracked_box = (0.65 * tracked_box
                                           + 0.35 * detected_box)
                        tracked_box_time = now
                    elif now - tracked_box_time > 0.3:
                        tracked_box = None
                frame_index += 1
                boxes = [tracked_box] if tracked_box is not None else []
                keypoints, scores = pose_model(frame, bboxes=boxes)
                person = self._select_person(keypoints, scores)
                if person is not None:
                    coords, confidence = person
                    if self._pose_has_core(coords):
                        self._draw_pose(frame, coords, confidence)
                        self.pose_ready.emit({
                            "time": now,
                            "xy": coords,
                            "confidence": confidence,
                        })
                self.frame_ready.emit(frame.copy())
        except Exception as exc:  # noqa: BLE001
            if not self._stop_requested.is_set():
                self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if reader is not None:
                reader.stop()
            if cap is not None:
                cap.release()

    def _load_estimator(self, body_with_feet):
        """Prefer CUDA when both RTMPose sessions activate its provider."""
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                preload = getattr(ort, "preload_dlls", None)
                if preload is not None:
                    preload()
                estimator = body_with_feet(
                    mode="balanced", backend="onnxruntime", device="cuda")
                sessions = (estimator.det_model.session,
                            estimator.pose_model.session)
                if not all("CUDAExecutionProvider" in session.get_providers()
                           for session in sessions):
                    raise RuntimeError("ONNX Runtime 未启用 CUDA 提供器")
                return estimator, "NVIDIA GPU CUDA"
            except Exception:  # noqa: BLE001
                pass

        estimator = body_with_feet(
            mode="balanced", backend="openvino", device="cpu")
        return estimator, "CPU 回退"

    @staticmethod
    def _select_person(keypoints, scores):
        if keypoints is None or scores is None or len(keypoints) == 0:
            return None
        valid_indices = [index for index in _HALPE_INDEX.values()]
        means = np.nanmean(np.asarray(scores)[:, valid_indices], axis=1)
        if not np.isfinite(means).any():
            return None
        person_index = int(np.nanargmax(means))
        points = np.asarray(keypoints[person_index], dtype=np.float32)
        confidence = np.asarray(scores[person_index], dtype=np.float32)
        coords = {}
        likelihood = {}
        for name, index in _HALPE_INDEX.items():
            score = float(confidence[index])
            point = points[index].copy()
            if not np.isfinite(score) or score < _POSE_CONFIDENCE:
                point[:] = np.nan
            coords[name] = point
            likelihood[name] = score if np.isfinite(score) else 0.0
        return coords, likelihood

    @staticmethod
    def _pose_has_core(coords: dict) -> bool:
        visible = sum(
            point is not None and np.isfinite(point).all()
            for name in _CORE_JOINTS
            for point in (coords.get(name),)
        )
        return visible >= _MIN_POSE_JOINTS

    @staticmethod
    def _draw_pose(frame: np.ndarray, coords: dict, confidence: dict) -> None:
        for name_a, name_b in SKELETON_EDGES:
            a = coords.get(name_a)
            b = coords.get(name_b)
            if (a is None or b is None or not np.isfinite(a).all()
                    or not np.isfinite(b).all()):
                continue
            cv2.line(frame, tuple(np.rint(a).astype(int)),
                     tuple(np.rint(b).astype(int)), (80, 220, 100), 2,
                     cv2.LINE_AA)
        for name, point in coords.items():
            if point is not None and np.isfinite(point).all():
                cv2.circle(frame, tuple(np.rint(point).astype(int)), 3,
                           (60, 140, 255), -1, cv2.LINE_AA)


class LiveRetargetWorker(QThread):
    """Convert the newest camera window into a rolling robot motion reference."""

    reference_ready = Signal(object)
    update_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._condition = threading.Condition()
        self._samples = deque(maxlen=_LIVE_WINDOW_FRAMES)
        self._generation = 0
        self._stop_requested = False

    def submit_pose(self, sample: dict) -> None:
        with self._condition:
            self._samples.append(sample)
            self._generation += 1
            self._condition.notify()

    def stop(self) -> None:
        with self._condition:
            self._stop_requested = True
            self._condition.notify_all()

    def run(self) -> None:
        crab = None
        try:
            crab = CrabModel()
            last_generation = -1
            last_update = 0.0
            previous_table = None
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._stop_requested
                        or self._generation != last_generation,
                        timeout=0.25)
                    if self._stop_requested:
                        return
                    generation = self._generation
                    samples = list(self._samples)
                if generation == last_generation:
                    continue
                last_generation = generation
                if len(samples) < _LIVE_WINDOW_FRAMES:
                    continue
                if time.monotonic() - last_update < _RETARGET_INTERVAL_S:
                    continue
                try:
                    kps = self._keypoints(samples)
                    coverage = {
                        name: float(np.isfinite(kps.xy(name)[:, 0]).mean())
                        for name in _CORE_JOINTS
                    }
                    if min(coverage.values()) < _MIN_CORE_COVERAGE:
                        self.update_failed.emit(
                            "躯干或手臂关键点不稳定，请让上半身完整进入画面")
                        last_update = time.monotonic()
                        continue
                    channels = compute_human_channels(kps)
                    # Match the video pipeline's direction-tracking IK. The
                    # analytic shortcut puts the left claw at its outward
                    # stop on the supplied clip and visibly breaks symmetry.
                    initial_claw = None
                    if previous_table is not None:
                        initial_claw = {
                            name: float(values[-1])
                            for name, values in previous_table.claw.items()
                        }
                    table = build_crab_commands(
                        channels, crab, claw_ik=True, live=True,
                        initial_claw=initial_claw)
                    valid = float(np.nanmean(channels.quality))
                    if valid < _MIN_LIVE_QUALITY:
                        self.update_failed.emit(
                            "人体关键点置信度较低，请调整距离和光照后重试")
                        last_update = time.monotonic()
                        continue
                    update_time = time.monotonic()
                    elapsed = (update_time - last_update
                              if last_update else _RETARGET_INTERVAL_S)
                    table = self._smooth_live_table(
                        previous_table, table, elapsed)
                    previous_table = table
                    self.reference_ready.emit({
                        "kps": kps,
                        "channels": channels,
                        "table": table,
                        "valid_pct": 100.0 * valid,
                        "captured_at": samples[-1]["time"],
                    })
                    last_update = time.monotonic()
                except Exception as exc:  # noqa: BLE001
                    self.update_failed.emit(f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            self.update_failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if crab is not None:
                crab.close()

    @staticmethod
    def _keypoints(samples: list[dict]) -> Keypoints:
        sample_times = np.asarray([sample["time"] for sample in samples],
                                  dtype=float)
        times = sample_times - sample_times[0]
        conf = {
            name: np.asarray([sample["confidence"].get(name, 0.0)
                              for sample in samples], dtype=float)
            for name in KP_NAMES
        }
        xyz = {}
        for name in KP_NAMES:
            points = np.asarray([sample["xy"][name] for sample in samples],
                                dtype=float)
            points[conf[name] < _POSE_CONFIDENCE] = np.nan
            filtered = points.copy()
            for index in range(len(points)):
                start = max(0, index - 2)
                stop = min(len(points), index + 3)
                weights = conf[name][start:stop].copy()
                segment = points[start:stop]
                valid = np.isfinite(segment).all(axis=1)
                if not valid.any():
                    filtered[index] = np.nan
                    continue
                weights[~valid] = 0.0
                order = np.argsort(segment[:, 0])
                x = segment[order, 0]
                wx = weights[order]
                order = np.argsort(segment[:, 1])
                y = segment[order, 1]
                wy = weights[order]
                cutoff_x = wx.sum() / 2.0
                cutoff_y = wy.sum() / 2.0
                filtered[index, 0] = x[np.searchsorted(np.cumsum(wx), cutoff_x)]
                filtered[index, 1] = y[np.searchsorted(np.cumsum(wy), cutoff_y)]
            xyz[name] = filtered
        return Keypoints(xyz=xyz, conf=conf, times=times)

    @staticmethod
    def _smooth_live_table(previous, current, elapsed_s):
        if previous is None:
            return current
        dt = float(np.clip(elapsed_s, 1.0 / 120.0, 0.25))
        amount = min(
            _LIVE_COMMAND_ALPHA,
            1.0 - np.exp(-dt / _LIVE_FILTER_TIME_S),
        )
        for name in ("roll", "pitch"):
            old = getattr(previous, name, None)
            new = getattr(current, name, None)
            if old is not None and new is not None and old.shape == new.shape:
                setattr(current, name, new.copy())
                target = (1.0 - amount) * old[-1] + amount * new[-1]
                step = _LIVE_BODY_RATE_DEG_S * dt
                current_value = old[-1] + np.clip(
                    target - old[-1], -step, step)
                getattr(current, name)[-1] = current_value
        for name in ("base_z", "leg_sway", "jump", "raise_l", "raise_r"):
            old = getattr(previous, name, None)
            new = getattr(current, name, None)
            if old is not None and new is not None and old.shape == new.shape:
                setattr(current, name, new.copy())
                target = (1.0 - amount) * old[-1] + amount * new[-1]
                if name == "base_z":
                    max_step = _LIVE_HEIGHT_RATE_M_S * dt
                else:
                    max_step = 3.0 * dt
                getattr(current, name)[-1] = old[-1] + np.clip(
                    target - old[-1], -max_step, max_step)
        if previous.yaw.shape == current.yaw.shape:
            current.yaw = current.yaw.copy()
            delta = (current.yaw[-1] - previous.yaw[-1] + 180.0) % 360.0 - 180.0
            step = _LIVE_BODY_RATE_DEG_S * dt
            current.yaw[-1] = previous.yaw[-1] + np.clip(
                amount * delta, -step, step)
        for name, new in current.claw.items():
            old = previous.claw.get(name)
            if old is not None and old.shape == new.shape:
                target = (1.0 - amount) * old[-1] + amount * new[-1]
                step = _LIVE_CLAW_RATE_RAD_S * dt
                new[-1] = old[-1] + np.clip(target - old[-1], -step, step)
        for name, new in (current.foot_lift or {}).items():
            old = (previous.foot_lift or {}).get(name)
            if old is not None and old.shape == new.shape:
                target = (1.0 - amount) * old[-1] + amount * new[-1]
                max_step = _LIVE_HEIGHT_RATE_M_S * dt
                new[-1] = old[-1] + np.clip(
                    target - old[-1], -max_step, max_step)
        return current
