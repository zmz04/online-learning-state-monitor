from collections import deque
from pathlib import Path

import numpy as np


EXPRESSION_LABELS_ZH = {
    "angry": "愤怒/紧张",
    "disgust": "厌恶",
    "fear": "害怕/焦虑",
    "happy": "积极",
    "neutral": "中性",
    "sad": "低落",
    "surprise": "惊讶/困惑",
}

POSE_LABELS_ZH = {
    "focused": "姿态稳定",
    "distracted": "姿态偏离",
    "cheating": "疑似异常",
}


class ExpressionCnnLstmRuntime:
    """LSTM temporal adapter over per-frame CNN expression probabilities."""

    def __init__(self, path="models/expression_cnn_lstm.pt"):
        self.path = Path(path)
        self.loaded = False
        self.model = None
        self.checkpoint = None
        self.error = ""
        self.torch = None
        self.sequence = deque(maxlen=12)

    def predict(self, expression_result):
        if not expression_result or not expression_result.get("ready"):
            return None
        if not self._ensure_loaded():
            return {
                "ready": False,
                "modelType": "CNN-LSTM",
                "reason": self.error or f"missing model: {self.path}",
            }

        try:
            vector = self._vector_from_expression(expression_result)
            self.sequence.append(vector)
            seq_len = int(self.checkpoint.get("sequence_len", 10))
            frames = list(self.sequence)[-seq_len:]
            if len(frames) < seq_len:
                frames = [frames[0]] * (seq_len - len(frames)) + frames
            x = np.stack(frames).astype(np.float32)

            mean = np.array(self.checkpoint.get("mean", 0), dtype=np.float32)
            std = np.array(self.checkpoint.get("std", 1), dtype=np.float32)
            x = (x - mean) / np.maximum(std, 1e-5)

            tensor = self.torch.tensor(x[None, :, :], dtype=self.torch.float32)
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(tensor), dim=1)[0]
            confidence, index = self.torch.max(probs, dim=0)
            class_names = list(self.checkpoint["class_names"])
            label = class_names[int(index)]
            probabilities = {
                name: round(float(probs[i].item()) * 100, 1)
                for i, name in enumerate(class_names)
            }
            return {
                "ready": True,
                "modelType": "CNN-LSTM",
                "label": label,
                "labelZh": EXPRESSION_LABELS_ZH.get(label, label),
                "confidence": round(float(confidence.item()) * 100, 1),
                "probabilities": probabilities,
                "sequenceLength": seq_len,
                "validationAccuracy": self.checkpoint.get("validation_accuracy"),
                "note": self.checkpoint.get("note", ""),
            }
        except Exception as exc:
            self.error = str(exc)
            return {"ready": False, "modelType": "CNN-LSTM", "reason": self.error}

    def _vector_from_expression(self, expression_result):
        probabilities = expression_result.get("probabilities", {}) or {}
        feature_names = self.checkpoint.get("feature_names") or []
        values = []
        for name in feature_names:
            if name == "confidence":
                values.append(float(expression_result.get("confidence", 0)) / 100.0)
            else:
                values.append(float(probabilities.get(name, 0)) / 100.0)
        return np.array(values, dtype=np.float32)

    def _ensure_loaded(self):
        if self.loaded:
            return self.model is not None
        self.loaded = True
        if not self.path.exists():
            self.error = f"missing model: {self.path}"
            return False
        try:
            import torch
            from torch import nn
        except Exception as exc:
            self.error = f"missing torch runtime: {exc}"
            return False

        try:
            self.checkpoint = torch.load(self.path, map_location="cpu", weights_only=False)
            input_size = len(self.checkpoint.get("feature_names", []))
            hidden_size = int(self.checkpoint.get("hidden_size", 32))
            num_classes = len(self.checkpoint["class_names"])
            self.model = _ExpressionSequenceLSTM(nn, input_size, hidden_size, num_classes)
            self.model.load_state_dict(self.checkpoint["model_state"])
            self.model.eval()
            self.torch = torch
            return True
        except Exception as exc:
            self.error = str(exc)
            self.model = None
            return False


class PoseKeypointCnnRuntime:
    """CNN classifier over normalized MediaPipe pose landmarks."""

    def __init__(self, path="models/pose_action_cnn.pt"):
        self.path = Path(path)
        self.loaded = False
        self.model = None
        self.checkpoint = None
        self.error = ""
        self.torch = None

    def predict(self, features):
        if features is None:
            return None
        if not self._ensure_loaded():
            return {
                "ready": False,
                "modelType": "MediaPipe+CNN",
                "reason": self.error or f"missing model: {self.path}",
            }

        try:
            vector = np.array(features, dtype=np.float32).reshape(-1)
            mean = np.array(self.checkpoint.get("mean", 0), dtype=np.float32)
            std = np.array(self.checkpoint.get("std", 1), dtype=np.float32)
            vector = (vector - mean) / np.maximum(std, 1e-5)
            points = int(self.checkpoint.get("num_points", 33))
            tensor = self.torch.tensor(vector.reshape(points, 3).T[None, :, :], dtype=self.torch.float32)
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(tensor), dim=1)[0]
            confidence, index = self.torch.max(probs, dim=0)
            class_names = list(self.checkpoint["class_names"])
            label = class_names[int(index)]
            probabilities = {
                name: round(float(probs[i].item()) * 100, 1)
                for i, name in enumerate(class_names)
            }
            return {
                "ready": True,
                "modelType": "MediaPipe+CNN",
                "label": label,
                "labelZh": POSE_LABELS_ZH.get(label, label),
                "confidence": round(float(confidence.item()) * 100, 1),
                "probabilities": probabilities,
                "validationAccuracy": self.checkpoint.get("validation_accuracy"),
                "note": self.checkpoint.get("note", ""),
            }
        except Exception as exc:
            self.error = str(exc)
            return {"ready": False, "modelType": "MediaPipe+CNN", "reason": self.error}

    def _ensure_loaded(self):
        if self.loaded:
            return self.model is not None
        self.loaded = True
        if not self.path.exists():
            self.error = f"missing model: {self.path}"
            return False
        try:
            import torch
            from torch import nn
        except Exception as exc:
            self.error = f"missing torch runtime: {exc}"
            return False

        try:
            self.checkpoint = torch.load(self.path, map_location="cpu", weights_only=False)
            num_points = int(self.checkpoint.get("num_points", 33))
            num_classes = len(self.checkpoint["class_names"])
            self.model = _PoseKeypointCNN(nn, num_points, num_classes)
            self.model.load_state_dict(self.checkpoint["model_state"])
            self.model.eval()
            self.torch = torch
            return True
        except Exception as exc:
            self.error = str(exc)
            self.model = None
            return False


def pose_landmark_features(landmarks):
    if not landmarks:
        return None
    rows = []
    for landmark in landmarks:
        visibility = float(getattr(landmark, "visibility", 1.0))
        rows.append([float(landmark.x), float(landmark.y), visibility])
    if len(rows) < 33:
        return None

    points = np.array(rows[:33], dtype=np.float32)
    left_shoulder = points[11, :2]
    right_shoulder = points[12, :2]
    center = (left_shoulder + right_shoulder) / 2.0
    shoulder_width = float(np.linalg.norm(left_shoulder - right_shoulder))
    scale = max(shoulder_width, 0.08)

    normalized = points.copy()
    normalized[:, 0] = (normalized[:, 0] - center[0]) / scale
    normalized[:, 1] = (normalized[:, 1] - center[1]) / scale
    normalized[:, 0:2] = np.clip(normalized[:, 0:2], -4.0, 4.0)
    normalized[:, 2] = np.clip(normalized[:, 2], 0.0, 1.0)
    return normalized.reshape(-1).astype(np.float32).tolist()


def _ExpressionSequenceLSTM(nn, input_size, hidden_size, num_classes):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
            self.classifier = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, num_classes),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.classifier(out[:, -1, :])

    return Model()


def _PoseKeypointCNN(nn, num_points, num_classes):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            return self.net(x)

    return Model()
