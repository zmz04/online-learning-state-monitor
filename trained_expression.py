from pathlib import Path

import cv2
from PIL import Image


class ExpressionRecognizer:
    """Optional PyTorch facial-expression model used by the realtime detector."""

    LABELS_ZH = {
        "angry": "愤怒/紧张",
        "disgust": "厌恶",
        "fear": "害怕/焦虑",
        "happy": "积极",
        "neutral": "中性",
        "sad": "低落",
        "surprise": "惊讶/困惑",
    }

    def __init__(self, model_path="models/fer_expression_model.pt"):
        self.model_path = Path(model_path)
        self.model = None
        self.transform = None
        self.class_names = []
        self.error = ""
        self.loaded = False
        self.torch = None

    def predict_bgr(self, frame_bgr):
        if frame_bgr is None or frame_bgr.size == 0:
            return self._empty("no face crop")

        if not self._ensure_loaded():
            return self._empty(self.error or "expression model not loaded")

        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).convert("RGB")
            tensor = self.transform(image).unsqueeze(0)
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(tensor), dim=1)[0]
            confidence, index = self.torch.max(probs, dim=0)
            label = self.class_names[int(index)]
            probabilities = {
                name: round(float(probs[i].item()) * 100, 1)
                for i, name in enumerate(self.class_names)
            }
            return {
                "ready": True,
                "label": label,
                "labelZh": self.LABELS_ZH.get(label, label),
                "confidence": round(float(confidence.item()) * 100, 1),
                "probabilities": probabilities,
            }
        except Exception as exc:
            self.error = str(exc)
            return self._empty(self.error)

    def _ensure_loaded(self):
        if self.loaded:
            return self.model is not None

        self.loaded = True
        if not self.model_path.exists():
            self.error = f"missing model: {self.model_path}"
            return False

        try:
            import torch
            from torch import nn
            from torchvision import models, transforms
        except Exception as exc:
            self.error = f"missing torch runtime: {exc}"
            return False

        try:
            try:
                checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=False)
            except TypeError:
                checkpoint = torch.load(self.model_path, map_location="cpu")

            self.class_names = list(checkpoint["class_names"])
            model_name = checkpoint["model_name"]
            self.model = self._build_model(models, nn, model_name, len(self.class_names))
            self.model.load_state_dict(checkpoint["model_state"])
            self.model.eval()
            self.transform = transforms.Compose(
                [
                    transforms.Resize((int(checkpoint.get("image_size", 224)), int(checkpoint.get("image_size", 224)))),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        checkpoint.get("mean", [0.485, 0.456, 0.406]),
                        checkpoint.get("std", [0.229, 0.224, 0.225]),
                    ),
                ]
            )
            self.torch = torch
            self.error = ""
            return True
        except Exception as exc:
            self.model = None
            self.error = str(exc)
            return False

    def _build_model(self, models, nn, model_name, num_classes):
        if model_name == "mobilenet_v3_small":
            model = models.mobilenet_v3_small(weights=None)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
            return model
        if model_name == "resnet18":
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            return model
        if model_name == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
            return model
        if model_name == "tiny_cnn":
            return nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(64, num_classes),
            )
        raise ValueError(f"unsupported model: {model_name}")

    def _empty(self, reason):
        return {
            "ready": False,
            "label": "unknown",
            "labelZh": "未识别",
            "confidence": 0.0,
            "probabilities": {},
            "reason": reason,
        }
