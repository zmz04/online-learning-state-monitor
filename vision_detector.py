import math
import os
import shutil
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from trained_expression import ExpressionRecognizer
from sequence_models import (
    ExpressionCnnLstmRuntime,
    PoseKeypointCnnRuntime,
    pose_landmark_features,
)


STATE_META = {
    "focused": {
        "label": "认真学习",
        "level": "normal",
        "summary": "面部与身体姿态稳定，注意力集中。",
        "feedback": "保持当前学习节奏。",
        "color": "#1f8a8a",
    },
    "distracted": {
        "label": "开小差",
        "level": "warning",
        "summary": "视线或姿态偏离学习区域，注意力下降。",
        "feedback": "建议轻提醒学生回到当前任务。",
        "color": "#d88924",
    },
    "confused": {
        "label": "困惑",
        "level": "warning",
        "summary": "表情紧张或皱眉特征增强，可能理解受阻。",
        "feedback": "建议推送提示、例题或安排教师课后查看。",
        "color": "#2d74da",
    },
    "anxious": {
        "label": "焦虑",
        "level": "warning",
        "summary": "头部运动和表情波动较大，疑似紧张。",
        "feedback": "建议放缓节奏，减少倒计时压力。",
        "color": "#d88924",
    },
    "cheating": {
        "label": "疑似异常",
        "level": "danger",
        "summary": "低头、离屏、手部靠近面部等异常组合增多。",
        "feedback": "建议教师重点关注并结合课堂规则复核。",
        "color": "#d94b45",
    },
}


def configure_mediapipe_resource_root():
    target_root = Path(os.environ.get("STUDY_MONITOR_MP_RESOURCE_ROOT", r"C:\Users\Public\study_monitor_mediapipe_resources"))
    target_modules = target_root / "mediapipe" / "modules"
    required_files = [
        target_modules / "face_landmark" / "face_landmark_front_cpu.binarypb",
        target_modules / "pose_landmark" / "pose_landmark_lite.tflite",
        target_modules / "pose_landmark" / "pose_landmark_cpu.binarypb",
    ]

    if not all(path.exists() for path in required_files):
        source_modules = Path(mp.__file__).resolve().parent / "modules"
        target_modules.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source_modules, target_modules, dirs_exist_ok=True)

    os.environ["MEDIAPIPE_RESOURCE_ROOT"] = str(target_root)
    return target_root


def clamp(value, low=0.0, high=100.0):
    return max(low, min(high, value))


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def average(points):
    if not points:
        return (0.0, 0.0)
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def landmark_xy(landmark):
    return (float(landmark.x), float(landmark.y))


class LearningStateDetector:
    """Realtime webcam analyzer based on MediaPipe face and pose landmarks."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.camera_index = 0
        self.latest_frame = self._placeholder_frame("Camera not started")
        self.latest_status = self._empty_status("未启动")
        self.history = deque(maxlen=80)
        self.alerts = deque(maxlen=16)
        self.face_positions = deque(maxlen=8)
        self.recent_states = deque(maxlen=6)
        self.no_face_frames = 0
        self.last_alert_key = None
        self.expression_recognizer = ExpressionRecognizer()
        self.expression_sequence = ExpressionCnnLstmRuntime()
        self.pose_cnn = PoseKeypointCnnRuntime()
        self.bad_frame_count = 0

    def start(self, camera_index=0):
        with self.lock:
            if self.running:
                self.camera_index = int(camera_index)
                return
            self.running = True
            self.camera_index = int(camera_index)
            self.latest_status = self._empty_status("正在启动摄像头")

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        with self.lock:
            self.running = False
            self.latest_status = self._empty_status("已停止")
            self.latest_frame = self._placeholder_frame("Camera stopped")

    def get_status(self):
        with self.lock:
            payload = dict(self.latest_status)
            payload["history"] = list(self.history)
            payload["alerts"] = list(self.alerts)
            return payload

    def get_jpeg(self):
        with self.lock:
            frame = self.latest_frame.copy()
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        if not ok:
            return b""
        return buffer.tobytes()

    def _run(self):
        try:
            configure_mediapipe_resource_root()
        except Exception as exc:
            self._set_error(f"MediaPipe 资源准备失败：{exc}")
            with self.lock:
                self.running = False
            return

        cap = self._open_camera(self.camera_index)

        if not cap.isOpened():
            self._set_error("摄像头打开失败，请检查是否被其他软件占用，或尝试摄像头编号 1。")
            with self.lock:
                self.running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        mp_face = mp.solutions.face_mesh
        mp_pose = mp.solutions.pose

        with mp_face.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        ) as face_mesh, mp_pose.Pose(
            model_complexity=0,
            smooth_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        ) as pose:
            while True:
                with self.lock:
                    if not self.running:
                        break

                ok, frame = cap.read()
                if not ok or frame is None or self._is_bad_frame(frame):
                    self.bad_frame_count += 1
                    if self.bad_frame_count >= 12:
                        cap.release()
                        time.sleep(0.35)
                        cap = self._open_camera(self.camera_index)
                        self.bad_frame_count = 0
                    with self.lock:
                        self.latest_status = self._empty_status("摄像头画面异常，正在尝试重新读取。")
                        self.latest_frame = self._placeholder_frame("Camera frame unstable, reconnecting...")
                    time.sleep(0.08)
                    continue
                self.bad_frame_count = 0

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False

                face_result = face_mesh.process(rgb)
                pose_result = pose.process(rgb)

                rgb.flags.writeable = True
                status, debug = self._analyze(face_result, pose_result, frame)
                annotated = self._draw(frame, face_result, pose_result, status, debug)

                with self.lock:
                    self.latest_status = status
                    self.latest_frame = annotated
                    self.history.append(
                        {
                            "time": status["time"],
                            "focus": status["focusScore"],
                            "state": status["stateKey"],
                            "label": status["stateLabel"],
                        }
                    )
                    self._maybe_alert(status)

                time.sleep(0.003)

        cap.release()

    def _open_camera(self, camera_index):
        cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(camera_index), cv2.CAP_MSMF)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(camera_index))
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _is_bad_frame(self, frame):
        if frame is None or frame.size == 0:
            return True
        if frame.ndim != 3 or frame.shape[0] < 120 or frame.shape[1] < 160:
            return True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(np.mean(gray))
        std = float(np.std(gray))
        if mean < 2 or mean > 253:
            return True
        small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        lap_std = float(cv2.Laplacian(small, cv2.CV_32F).std())
        row_std = float(np.std(np.mean(small, axis=1)))
        col_std = float(np.std(np.mean(small, axis=0)))
        return std > 62 and lap_std > 72 and (row_std > 18 or col_std > 18)

    def _analyze(self, face_result, pose_result, frame):
        face_landmarks = None
        if face_result.multi_face_landmarks:
            face_landmarks = face_result.multi_face_landmarks[0].landmark
            self.no_face_frames = 0
        else:
            self.no_face_frames += 1

        pose_landmarks = None
        if pose_result.pose_landmarks:
            pose_landmarks = pose_result.pose_landmarks.landmark

        face = self._face_metrics(face_landmarks)
        pose = self._pose_metrics(pose_landmarks, face)
        motion = self._motion_metrics(face)
        expression = self._expression_metrics(frame, face)
        pose_cnn = self.pose_cnn.predict(pose.get("keypointFeatures"))

        if face["present"]:
            attention = (
                face["centerScore"] * 0.22
                + face["eyeScore"] * 0.18
                + face["headScore"] * 0.28
                + pose["poseScore"] * 0.22
                + motion["stabilityScore"] * 0.10
            )
        else:
            attention = max(0, 35 - self.no_face_frames * 1.8)

        focused = clamp(attention)
        distracted = clamp(max(100 - attention, self.no_face_frames * 7, face["awayScore"]))
        confused = clamp(face["browFurrowScore"] * 0.55 + face["mouthOpenScore"] * 0.18 + (100 - face["headScore"]) * 0.20)
        anxious = clamp(motion["motionScore"] * 0.52 + face["mouthOpenScore"] * 0.20 + (100 - face["eyeScore"]) * 0.18)
        cheating = clamp(face["downScore"] * 0.45 + pose["handNearFaceScore"] * 0.30 + face["awayScore"] * 0.25)

        if pose_cnn and pose_cnn.get("ready"):
            pose_label = pose_cnn.get("label")
            pose_confidence = float(pose_cnn.get("confidence", 0))
            if pose_label == "cheating":
                cheating = max(cheating, pose_confidence * 0.88)
            elif pose_label == "distracted":
                distracted = max(distracted, pose_confidence * 0.82)
            elif pose_label == "focused":
                focused = max(focused, pose_confidence * 0.72)
        expression_sequence = expression.get("sequence") or {}
        if expression_sequence.get("ready"):
            expr_label = expression_sequence.get("label")
            expr_confidence = float(expression_sequence.get("confidence", 0))
            if expr_label in ["fear", "angry"]:
                anxious = max(anxious, expr_confidence * 0.72)
            elif expr_label in ["surprise", "sad"]:
                confused = max(confused, expr_confidence * 0.66)
            elif expr_label in ["happy", "neutral"]:
                focused = max(focused, min(82, expr_confidence * 0.55 + focused * 0.45))

        raw_scores = {
            "focused": focused,
            "distracted": distracted,
            "confused": confused,
            "anxious": anxious,
            "cheating": cheating,
        }

        state_key = self._choose_state(raw_scores, attention)
        self.recent_states.append(state_key)
        smoothed_key = Counter(self.recent_states).most_common(1)[0][0]
        if raw_scores[state_key] > raw_scores.get(smoothed_key, 0) + 18:
            smoothed_key = state_key

        meta = STATE_META[smoothed_key]
        probabilities = self._normalize(raw_scores)
        evidence = self._evidence(face, pose, motion, expression, attention, smoothed_key, pose_cnn)
        abnormal_signals = self._abnormal_signals(face, pose, motion, pose_cnn)

        timestamp = time.time()
        status = {
            "running": True,
            "cameraReady": True,
            "time": round(timestamp, 2),
            "timeText": time.strftime("%H:%M:%S"),
            "stateKey": smoothed_key,
            "stateLabel": meta["label"],
            "level": meta["level"],
            "summary": meta["summary"],
            "feedback": meta["feedback"],
            "focusScore": int(round(attention)),
            "confidence": int(round(max(probabilities.values()))),
            "probabilities": probabilities,
            "metrics": {
                "face": self._metric_payload(face["faceScore"], face["faceLabel"], face["faceNote"]),
                "head": self._metric_payload(face["headScore"], face["headLabel"], face["headNote"]),
                "pose": self._metric_payload(pose["poseScore"], pose["poseLabel"], pose["poseNote"]),
                "motion": self._metric_payload(motion["stabilityScore"], motion["motionLabel"], motion["motionNote"]),
                "expression": self._metric_payload(
                    expression["confidence"],
                    expression["labelZh"],
                    expression["note"],
                ),
                "poseCnn": self._metric_payload(
                    pose_cnn.get("confidence", 0) if pose_cnn else 0,
                    pose_cnn.get("labelZh", "等待") if pose_cnn else "等待",
                    self._pose_cnn_note(pose_cnn),
                ),
            },
            "evidence": evidence,
            "abnormalSignals": abnormal_signals,
            "expressionModel": expression,
            "poseCnnModel": pose_cnn,
            "raw": {
                "facePresent": face["present"],
                "eyeAspect": round(face["eyeAspect"], 3),
                "yaw": round(face["yaw"], 3),
                "pitchProxy": round(face["pitchProxy"], 3),
                "mouthOpen": round(face["mouthOpen"], 3),
                "browGap": round(face["browGap"], 3),
                "handNearFace": pose["handNearFace"],
                "noFaceFrames": self.no_face_frames,
                "expression": expression,
                "poseCnn": pose_cnn,
            },
        }
        debug = {"face": face, "pose": pose}
        return status, debug

    def _abnormal_signals(self, face, pose, motion, pose_cnn=None):
        signals = []
        if not face["present"]:
            signals.append(
                {
                    "type": "off_screen",
                    "level": "warning",
                    "text": "未稳定检测到人脸，可能离开屏幕或遮挡摄像头。",
                }
            )
        if face["downScore"] > 55 and pose["handNearFace"]:
            signals.append(
                {
                    "type": "phone_like",
                    "level": "danger",
                    "text": "低头且手部靠近面部，疑似查看手机、资料或其他屏外内容。",
                }
            )
        elif face["downScore"] > 65:
            signals.append(
                {
                    "type": "head_down",
                    "level": "warning",
                    "text": "低头趋势明显，需要关注是否在查看屏外内容。",
                }
            )
        if face["awayScore"] > 70:
            signals.append(
                {
                    "type": "away",
                    "level": "warning",
                    "text": "头部或视线明显偏离屏幕中心。",
                }
            )
        if pose["handNearFace"] and face["awayScore"] > 45:
            signals.append(
                {
                    "type": "hand_near_face",
                    "level": "warning",
                    "text": "手部靠近面部且视线偏离，建议教师复核是否存在手机/资料干扰。",
                }
            )
        if motion["motionScore"] > 70:
            signals.append(
                {
                    "type": "unstable_motion",
                    "level": "warning",
                    "text": "头部运动频繁，疑似注意力不稳定。",
                }
            )
        if pose_cnn and pose_cnn.get("ready") and pose_cnn.get("label") == "cheating" and pose_cnn.get("confidence", 0) >= 60:
            signals.append(
                {
                    "type": "pose_cnn_cheating",
                    "level": "danger",
                    "text": f"MediaPipe+CNN 肢体模型检测到疑似异常动作（{pose_cnn.get('confidence')}%），建议教师复核。",
                }
            )
        return signals[:5]

    def _face_metrics(self, landmarks):
        if not landmarks:
            return {
                "present": False,
                "faceScore": 0,
                "centerScore": 0,
                "eyeScore": 0,
                "headScore": 0,
                "awayScore": 100,
                "downScore": 0,
                "browFurrowScore": 0,
                "mouthOpenScore": 0,
                "faceLabel": "未检测",
                "faceNote": "摄像头画面中没有稳定检测到人脸。",
                "headLabel": "离屏",
                "headNote": "未检测到头部关键点。",
                "center": (0.5, 0.5),
                "bbox": None,
                "eyeAspect": 0,
                "yaw": 0,
                "pitchProxy": 0,
                "mouthOpen": 0,
                "browGap": 0,
            }

        points = [landmark_xy(landmark) for landmark in landmarks]
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        width = max(max_x - min_x, 1e-4)
        height = max(max_y - min_y, 1e-4)
        center = ((min_x + max_x) / 2, (min_y + max_y) / 2)

        eye_mid = average([points[33], points[263]])
        nose = points[1]
        chin = points[152]
        yaw = abs(nose[0] - eye_mid[0]) / max(distance(points[33], points[263]), 1e-4)
        pitch_proxy = (nose[1] - eye_mid[1]) / max(chin[1] - eye_mid[1], 1e-4)

        left_ear = self._eye_aspect(points, (33, 133), ((159, 145), (158, 153)))
        right_ear = self._eye_aspect(points, (362, 263), ((386, 374), (385, 380)))
        eye_aspect = (left_ear + right_ear) / 2
        eye_score = clamp((eye_aspect - 0.14) / 0.12 * 100)

        mouth_open = distance(points[13], points[14]) / max(distance(points[78], points[308]), 1e-4)
        mouth_open_score = clamp((mouth_open - 0.08) / 0.22 * 100)

        brow_gap = distance(points[55], points[285]) / width
        brow_furrow_score = clamp((0.58 - brow_gap) / 0.22 * 100)

        center_offset = math.hypot(center[0] - 0.5, center[1] - 0.48)
        center_score = clamp(100 - center_offset * 260)
        away_score = clamp(yaw * 170 + max(0, center_offset - 0.16) * 260)
        down_score = clamp((pitch_proxy - 0.52) * 260 + max(0, center[1] - 0.56) * 220)
        head_score = clamp(100 - away_score * 0.72 - down_score * 0.55)
        face_score = clamp(center_score * 0.36 + eye_score * 0.22 + head_score * 0.42)

        self.face_positions.append(center)

        face_label, face_note = self._face_label(face_score, eye_score, center_score)
        head_label, head_note = self._head_label(head_score, away_score, down_score)
        return {
            "present": True,
            "faceScore": face_score,
            "centerScore": center_score,
            "eyeScore": eye_score,
            "headScore": head_score,
            "awayScore": away_score,
            "downScore": down_score,
            "browFurrowScore": brow_furrow_score,
            "mouthOpenScore": mouth_open_score,
            "faceLabel": face_label,
            "faceNote": face_note,
            "headLabel": head_label,
            "headNote": head_note,
            "center": center,
            "bbox": (min_x, min_y, max_x, max_y),
            "eyeAspect": eye_aspect,
            "yaw": yaw,
            "pitchProxy": pitch_proxy,
            "mouthOpen": mouth_open,
            "browGap": brow_gap,
        }

    def _pose_metrics(self, landmarks, face):
        if not landmarks:
            return {
                "poseScore": 45 if face["present"] else 0,
                "poseLabel": "缺失",
                "poseNote": "未检测到完整身体姿态，仅参考面部状态。",
                "handNearFace": False,
                "handNearFaceScore": 0,
                "shoulders": None,
                "wrists": [],
                "keypointFeatures": None,
            }

        keypoint_features = pose_landmark_features(landmarks)
        points = [landmark_xy(landmark) for landmark in landmarks]
        left_shoulder = points[11]
        right_shoulder = points[12]
        shoulder_width = max(distance(left_shoulder, right_shoulder), 1e-4)
        shoulder_slope = abs(left_shoulder[1] - right_shoulder[1]) / shoulder_width
        shoulder_center = average([left_shoulder, right_shoulder])
        center_score = clamp(100 - abs(shoulder_center[0] - 0.5) * 260)
        slope_score = clamp(100 - shoulder_slope * 280)

        wrists = [points[15], points[16]]
        hand_near_face = False
        if face["present"] and face["bbox"]:
            face_center = face["center"]
            face_width = max(face["bbox"][2] - face["bbox"][0], 1e-4)
            for wrist in wrists:
                if distance(wrist, face_center) < face_width * 0.92:
                    hand_near_face = True
                    break
        hand_near_face_score = 100 if hand_near_face else 0
        pose_score = clamp(center_score * 0.48 + slope_score * 0.42 + (0 if hand_near_face else 10))

        if hand_near_face:
            label = "手部靠近"
            note = "检测到手部靠近面部，需要结合低头或偏头判断。"
        elif pose_score >= 72:
            label = "端正"
            note = "肩部和身体中心较稳定。"
        elif pose_score >= 48:
            label = "偏移"
            note = "身体中心或肩部姿态出现偏移。"
        else:
            label = "异常"
            note = "身体姿态明显偏离学习区域。"

        return {
            "poseScore": pose_score,
            "poseLabel": label,
            "poseNote": note,
            "handNearFace": hand_near_face,
            "handNearFaceScore": hand_near_face_score,
            "shoulders": (left_shoulder, right_shoulder),
            "wrists": wrists,
            "keypointFeatures": keypoint_features,
        }

    def _motion_metrics(self, face):
        if len(self.face_positions) < 3 or not face["present"]:
            return {
                "stabilityScore": 72 if face["present"] else 0,
                "motionScore": 0,
                "motionLabel": "待稳定",
                "motionNote": "正在积累运动轨迹。",
            }

        movements = [
            distance(self.face_positions[i], self.face_positions[i - 1])
            for i in range(1, len(self.face_positions))
        ]
        avg_motion = sum(movements) / len(movements)
        motion_score = clamp(avg_motion * 1800)
        stability = clamp(100 - motion_score)

        if stability >= 72:
            label = "稳定"
            note = "头部运动平稳。"
        elif stability >= 48:
            label = "波动"
            note = "头部运动有波动，可能在思考或查看资料。"
        else:
            label = "频繁"
            note = "头部运动较频繁，疑似紧张或分心。"

        return {
            "stabilityScore": stability,
            "motionScore": motion_score,
            "motionLabel": label,
            "motionNote": note,
        }

    def _choose_state(self, scores, attention):
        if scores["cheating"] >= 64:
            return "cheating"
        if self.no_face_frames >= 12 or scores["distracted"] >= 68:
            return "distracted"
        if scores["confused"] >= 58 and scores["confused"] >= scores["anxious"] - 8:
            return "confused"
        if scores["anxious"] >= 62:
            return "anxious"
        if attention >= 66:
            return "focused"
        return max(scores, key=scores.get)

    def _normalize(self, scores):
        total = sum(max(value, 1) for value in scores.values())
        return {key: int(round(max(value, 1) / total * 100)) for key, value in scores.items()}

    def _expression_metrics(self, frame, face):
        if frame is None or not face.get("present") or not face.get("bbox"):
            return {
                "ready": False,
                "label": "unknown",
                "labelZh": "未识别",
                "confidence": 0,
                "probabilities": {},
                "note": "等待稳定人脸后运行神经网络表情模型。",
            }

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = face["bbox"]
        pad_x = max((x2 - x1) * 0.20, 0.03)
        pad_y = max((y2 - y1) * 0.25, 0.04)
        left = int(max(0, (x1 - pad_x) * width))
        top = int(max(0, (y1 - pad_y) * height))
        right = int(min(width, (x2 + pad_x) * width))
        bottom = int(min(height, (y2 + pad_y) * height))
        if right - left < 24 or bottom - top < 24:
            return {
                "ready": False,
                "label": "unknown",
                "labelZh": "未识别",
                "confidence": 0,
                "probabilities": {},
                "note": "人脸区域太小，暂不运行表情模型。",
            }

        crop = frame[top:bottom, left:right]
        result = self.expression_recognizer.predict_bgr(crop)
        sequence = self.expression_sequence.predict(result)
        if sequence:
            result["sequence"] = sequence
        if result.get("ready"):
            if sequence and sequence.get("ready"):
                result["note"] = (
                    f"PyTorch FER CNN-LSTM：单帧{result['labelZh']}，"
                    f"时序{sequence['labelZh']}，置信度 {sequence['confidence']}%。"
                )
            else:
                result["note"] = f"PyTorch FER 表情CNN：{result['labelZh']}，置信度 {result['confidence']}%。"
        else:
            result["note"] = f"表情模型未就绪：{result.get('reason', 'unknown')}。"
        return result

    def _evidence(self, face, pose, motion, expression, attention, state_key, pose_cnn=None):
        evidence = []
        if not face["present"]:
            evidence.append("未检测到稳定人脸")
        if face["awayScore"] > 55:
            evidence.append("头部或视线偏离屏幕中心")
        if face["downScore"] > 55:
            evidence.append("低头趋势明显")
        if face["browFurrowScore"] > 55:
            evidence.append("疑似皱眉或表情紧张")
        if face["mouthOpenScore"] > 65:
            evidence.append("嘴部开合幅度偏大")
        if pose["handNearFace"]:
            evidence.append("手部靠近面部区域")
        if motion["motionScore"] > 55:
            evidence.append("头部运动频繁")
        if expression.get("ready") and expression.get("confidence", 0) >= 45:
            evidence.append(f"表情模型倾向：{expression['labelZh']}（{expression['confidence']}%）")
        expression_sequence = expression.get("sequence") or {}
        if expression_sequence.get("ready") and expression_sequence.get("confidence", 0) >= 45:
            evidence.append(
                f"表情CNN-LSTM时序倾向：{expression_sequence['labelZh']}（{expression_sequence['confidence']}%）"
            )
        if pose_cnn and pose_cnn.get("ready") and pose_cnn.get("confidence", 0) >= 50:
            evidence.append(f"肢体MediaPipe+CNN倾向：{pose_cnn['labelZh']}（{pose_cnn['confidence']}%）")
        if attention > 72 and state_key == "focused":
            evidence.append("面部居中、眼部睁开、姿态稳定")
        return evidence[:4] or ["当前证据较弱，建议继续观察"]

    def _draw(self, frame, face_result, pose_result, status, debug):
        height, width = frame.shape[:2]
        mp_draw = mp.solutions.drawing_utils
        mp_styles = mp.solutions.drawing_styles

        if pose_result.pose_landmarks:
            mp_draw.draw_landmarks(
                frame,
                pose_result.pose_landmarks,
                mp.solutions.pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
            )

        if face_result.multi_face_landmarks:
            for face_landmarks in face_result.multi_face_landmarks:
                mp_draw.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style(),
                )

        face = debug["face"]
        if face.get("bbox"):
            x1, y1, x2, y2 = face["bbox"]
            p1 = (int(x1 * width), int(y1 * height))
            p2 = (int(x2 * width), int(y2 * height))
            color = self._bgr_for_state(status["stateKey"])
            cv2.rectangle(frame, p1, p2, color, 2)

        label = f'{self._ascii_state_label(status["stateKey"])} | Focus {status["focusScore"]}'
        cv2.rectangle(frame, (14, 14), (430, 64), (18, 32, 38), -1)
        cv2.putText(frame, label, (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.78, self._bgr_for_state(status["stateKey"]), 2)
        return frame

    def _ascii_state_label(self, state_key):
        return {
            "waiting": "Waiting",
            "focused": "Focused",
            "distracted": "Distracted",
            "confused": "Confused",
            "anxious": "Anxious",
            "cheating": "Abnormal",
        }.get(state_key, "Unknown")

    def _maybe_alert(self, status):
        if status["stateKey"] == "focused":
            return
        alert_key = f'{status["stateKey"]}-{int(status["time"] // 4)}'
        if alert_key == self.last_alert_key:
            return
        self.last_alert_key = alert_key
        self.alerts.appendleft(
            {
                "time": status["timeText"],
                "type": status["level"],
                "title": status["stateLabel"],
                "message": status["feedback"],
                "evidence": status["evidence"],
            }
        )

    def _set_error(self, message):
        with self.lock:
            self.latest_status = self._empty_status(message)
            self.latest_status["error"] = message
            self.latest_frame = self._placeholder_frame("Camera error")

    def _empty_status(self, message):
        return {
            "running": False,
            "cameraReady": False,
            "time": round(time.time(), 2),
            "timeText": time.strftime("%H:%M:%S"),
            "stateKey": "distracted",
            "stateLabel": "等待检测",
            "level": "muted",
            "summary": message,
            "feedback": "点击启动真实检测。",
            "focusScore": 0,
            "confidence": 0,
            "probabilities": {key: 0 for key in STATE_META},
            "metrics": {
                "face": self._metric_payload(0, "等待", "等待摄像头启动。"),
                "head": self._metric_payload(0, "等待", "等待头部关键点。"),
                "pose": self._metric_payload(0, "等待", "等待身体姿态关键点。"),
                "poseCnn": self._metric_payload(0, "等待", "等待 MediaPipe+CNN 肢体模型。"),
                "motion": self._metric_payload(0, "等待", "等待运动轨迹。"),
                "expression": self._metric_payload(0, "等待", "等待 PyTorch CNN-LSTM 表情模型。"),
            },
            "evidence": [message],
            "abnormalSignals": [],
            "expressionModel": {
                "ready": False,
                "label": "unknown",
                "labelZh": "未识别",
                "confidence": 0,
                "probabilities": {},
                "sequence": None,
            },
            "poseCnnModel": None,
            "raw": {},
        }

    def _placeholder_frame(self, text):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frame[:] = (22, 36, 42)
        cv2.putText(frame, text, (260, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (215, 232, 235), 2)
        cv2.putText(frame, "Start Python camera detection from the web page", (230, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 175, 180), 1)
        return frame

    def _metric_payload(self, score, label, note):
        return {"score": int(round(clamp(score))), "label": label, "note": note}

    def _pose_cnn_note(self, pose_cnn):
        if not pose_cnn:
            return "等待 MediaPipe 姿态关键点后运行肢体 CNN。"
        if pose_cnn.get("ready"):
            return (
                f"MediaPipe+CNN 肢体动作模型：{pose_cnn.get('labelZh')}，"
                f"置信度 {pose_cnn.get('confidence')}%。"
            )
        return f"肢体 CNN 未就绪：{pose_cnn.get('reason', 'unknown')}。"

    def _eye_aspect(self, points, horizontal, vertical_pairs):
        horizontal_dist = max(distance(points[horizontal[0]], points[horizontal[1]]), 1e-4)
        vertical_dist = sum(distance(points[a], points[b]) for a, b in vertical_pairs) / len(vertical_pairs)
        return vertical_dist / horizontal_dist

    def _face_label(self, face_score, eye_score, center_score):
        if face_score >= 72:
            return "稳定", "人脸居中且眼部状态正常。"
        if eye_score < 42:
            return "疲劳", "眼部开合偏低，可能低头或闭眼。"
        if center_score < 52:
            return "偏离", "人脸位置偏离屏幕中心。"
        return "波动", "面部状态出现轻微波动。"

    def _head_label(self, head_score, away_score, down_score):
        if head_score >= 72:
            return "端正", "头部朝向较稳定。"
        if down_score > away_score:
            return "低头", "检测到低头趋势。"
        return "偏头", "检测到偏头或视线离开屏幕趋势。"

    def _bgr_for_state(self, key):
        colors = {
            "focused": (138, 138, 31),
            "distracted": (36, 137, 216),
            "confused": (218, 116, 45),
            "anxious": (36, 137, 216),
            "cheating": (69, 75, 217),
        }
        return colors.get(key, (180, 180, 180))


class BrowserFrameAnalyzer(LearningStateDetector):
    """Analyze frames captured by a visitor's browser camera."""

    def __init__(self):
        super().__init__()
        self.latest_status = self._empty_status("浏览器摄像头未启动")
        self.latest_frame = self._placeholder_frame("Browser camera not started")
        self.process_lock = threading.Lock()
        self.face_mesh = None
        self.pose = None

    def start_browser(self):
        with self.lock:
            self.running = True
            self.latest_status = self._empty_status("等待浏览器上传视频帧")

    def stop(self):
        with self.process_lock:
            if self.face_mesh:
                self.face_mesh.close()
                self.face_mesh = None
            if self.pose:
                self.pose.close()
                self.pose = None
        with self.lock:
            self.running = False
            self.latest_status = self._empty_status("浏览器检测已停止")
            self.latest_frame = self._placeholder_frame("Browser camera stopped")
            self.history.clear()
            self.alerts.clear()
            self.face_positions.clear()
            self.recent_states.clear()
            self.no_face_frames = 0

    def analyze_frame(self, frame):
        if frame is None or frame.size == 0:
            raise ValueError("empty frame")

        with self.process_lock:
            self._ensure_models()
            with self.lock:
                self.running = True

            frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            face_result = self.face_mesh.process(rgb)
            pose_result = self.pose.process(rgb)
            rgb.flags.writeable = True

            status, debug = self._analyze(face_result, pose_result, frame)
            status["source"] = "browser"
            status["summary"] = status["summary"] + " 当前画面来自访问者浏览器摄像头。"
            annotated = self._draw(frame.copy(), face_result, pose_result, status, debug)

            with self.lock:
                self.latest_status = status
                self.latest_frame = annotated
                self.history.append(
                    {
                        "time": status["time"],
                        "focus": status["focusScore"],
                        "state": status["stateKey"],
                        "label": status["stateLabel"],
                    }
                )
                self._maybe_alert(status)

            return self.get_status()

    def _ensure_models(self):
        if self.face_mesh and self.pose:
            return

        configure_mediapipe_resource_root()
        mp_face = mp.solutions.face_mesh
        mp_pose = mp.solutions.pose
        self.face_mesh = mp_face.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self.pose = mp_pose.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )
