from pathlib import Path

import joblib
import numpy as np
import pandas as pd


STATE_KEYS = ["focused", "distracted", "confused", "anxious", "cheating"]


class SklearnRuntimeModel:
    def __init__(self, path):
        self.path = Path(path)
        self.bundle = None
        self.error = ""
        self.loaded = False

    def predict(self, features):
        if not self._ensure_loaded():
            return None
        try:
            feature_names = self.bundle["feature_names"]
            x = pd.DataFrame([[float(features.get(name, 0.0)) for name in feature_names]], columns=feature_names)
            model = self.bundle["model"]
            label = str(model.predict(x)[0])
            confidence = 0.0
            probabilities = {}
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(x)[0]
                classes = list(model.classes_)
                probabilities = {str(cls): round(float(value) * 100, 1) for cls, value in zip(classes, proba)}
                confidence = max(probabilities.values()) if probabilities else 0.0
            return {
                "ready": True,
                "label": label,
                "confidence": round(confidence, 1),
                "probabilities": probabilities,
                "modelPath": str(self.path),
                "validationAccuracy": self.bundle.get("validation_accuracy"),
                "note": self.bundle.get("note", ""),
            }
        except Exception as exc:
            self.error = str(exc)
            return None

    def _ensure_loaded(self):
        if self.loaded:
            return self.bundle is not None
        self.loaded = True
        if not self.path.exists():
            self.error = f"missing model: {self.path}"
            return False
        try:
            self.bundle = joblib.load(self.path)
            return True
        except Exception as exc:
            self.error = str(exc)
            self.bundle = None
            return False


def clamp(value, low=0.0, high=100.0):
    return max(low, min(high, value))


def build_learning_features(visual, voice, quiz):
    metrics = visual.get("metrics", {})
    raw = visual.get("raw", {})
    expression = visual.get("expressionModel", {}) or raw.get("expression", {}) or {}
    expr_probs = expression.get("probabilities", {}) or {}

    features = {
        "visual_focus": float(visual.get("focusScore", 0)),
        "visual_confidence": float(visual.get("confidence", 0)),
        "face_score": float(metrics.get("face", {}).get("score", 0)),
        "head_score": float(metrics.get("head", {}).get("score", 0)),
        "pose_score": float(metrics.get("pose", {}).get("score", 0)),
        "motion_score": float(metrics.get("motion", {}).get("score", 0)),
        "eye_aspect": float(raw.get("eyeAspect", 0)),
        "yaw": abs(float(raw.get("yaw", 0))),
        "pitch_proxy": float(raw.get("pitchProxy", 0)),
        "mouth_open": float(raw.get("mouthOpen", 0)),
        "brow_gap": float(raw.get("browGap", 0)),
        "hand_near_face": 1.0 if raw.get("handNearFace") else 0.0,
        "no_face_frames": float(raw.get("noFaceFrames", 0)),
        "expression_confidence": float(expression.get("confidence", 0)),
        "expr_angry": float(expr_probs.get("angry", 0)),
        "expr_disgust": float(expr_probs.get("disgust", 0)),
        "expr_fear": float(expr_probs.get("fear", 0)),
        "expr_happy": float(expr_probs.get("happy", 0)),
        "expr_neutral": float(expr_probs.get("neutral", 0)),
        "expr_sad": float(expr_probs.get("sad", 0)),
        "expr_surprise": float(expr_probs.get("surprise", 0)),
        "voice_score": float(voice.get("score", 0)),
        "voice_risk": float(voice.get("risk", 0)),
        "voice_energy": float(voice.get("energy", 0)),
        "voice_active_ratio": float(voice.get("activeRatio", 0)),
        "voice_variation": float(voice.get("variation", 0)),
        "quiz_score": float(quiz.get("score", 0)),
        "quiz_risk": float(quiz.get("risk", 0)),
        "quiz_accuracy": float(quiz.get("accuracy", 0)),
        "quiz_avg_response": float(quiz.get("avgResponse", 0)),
        "quiz_idle_seconds": float(quiz.get("idleSeconds", 0)),
        "quiz_count": float(quiz.get("count", 0)),
    }
    return features


def normalize_state_scores(probabilities):
    if not probabilities:
        return {}
    return {key: int(round(float(probabilities.get(key, 0)))) for key in STATE_KEYS}


class VoiceEventLSTMRuntime:
    def __init__(self, path="models/voice_state_lstm.pt"):
        self.path = Path(path)
        self.loaded = False
        self.model = None
        self.checkpoint = None
        self.error = ""
        self.torch = None

    def predict(self, voice_status):
        if not self._ensure_loaded():
            return None
        try:
            values = np.array(
                [
                    float(voice_status.get("score", 0)),
                    float(voice_status.get("risk", 0)),
                    float(voice_status.get("energy", 0)),
                    float(voice_status.get("activeRatio", 0)) * 100,
                    float(voice_status.get("variation", 0)),
                ],
                dtype=np.float32,
            )
            mean = np.array(self.checkpoint["mean"], dtype=np.float32)
            std = np.array(self.checkpoint["std"], dtype=np.float32)
            values = (values - mean) / np.maximum(std, 1e-4)
            seq = np.tile(values, (18, 1))[None, :, :]
            tensor = self.torch.tensor(seq, dtype=self.torch.float32)
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(tensor), dim=1)[0]
            confidence, index = self.torch.max(probs, dim=0)
            classes = list(self.checkpoint["class_names"])
            probabilities = {label: round(float(probs[i].item()) * 100, 1) for i, label in enumerate(classes)}
            return {
                "ready": True,
                "label": classes[int(index)],
                "confidence": round(float(confidence.item()) * 100, 1),
                "probabilities": probabilities,
                "validationAccuracy": self.checkpoint.get("validation_accuracy"),
                "note": self.checkpoint.get("note", ""),
            }
        except Exception as exc:
            self.error = str(exc)
            return None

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
            self.error = str(exc)
            return False
        try:
            self.checkpoint = torch.load(self.path, map_location="cpu", weights_only=False)
            input_size = len(self.checkpoint.get("feature_names", [])) or 5
            num_classes = len(self.checkpoint["class_names"])
            self.model = _VoiceLSTM(input_size=input_size, hidden_size=32, num_classes=num_classes)
            self.model.load_state_dict(self.checkpoint["model_state"])
            self.model.eval()
            self.torch = torch
            return True
        except Exception as exc:
            self.error = str(exc)
            self.model = None
            return False


class _VoiceLSTM:
    def __init__(self, input_size, hidden_size, num_classes):
        import torch
        from torch import nn

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
                self.classifier = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, num_classes))

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.classifier(out[:, -1, :])

        self._model = Model()

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, *args, **kwargs):
        return self._model(*args, **kwargs)
