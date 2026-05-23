import argparse
import json
import sys
from pathlib import Path

try:
    import torch
    from PIL import Image
    from torchvision import models, transforms
    from torch import nn
except ImportError as exc:
    print("Missing training dependency:", exc)
    print("Run install_torch_cpu.bat first.")
    sys.exit(2)


def parse_args():
    parser = argparse.ArgumentParser(description="Run one saved image classifier on an image.")
    parser.add_argument("--model-path", default="models/learning_state_model.pt")
    parser.add_argument("--image", required=True)
    parser.add_argument("--topk", type=int, default=5)
    return parser.parse_args()


def build_model(model_name, num_classes):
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
    raise ValueError(f"Unsupported model: {model_name}")


def main():
    args = parse_args()
    checkpoint = torch.load(args.model_path, map_location="cpu")
    class_names = checkpoint["class_names"]
    image_size = int(checkpoint.get("image_size", 224))
    model = build_model(checkpoint["model_name"], len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(checkpoint.get("mean", [0.485, 0.456, 0.406]), checkpoint.get("std", [0.229, 0.224, 0.225])),
        ]
    )
    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    topk = min(args.topk, len(class_names))
    values, indices = torch.topk(probs, topk)
    result = [
        {"label": class_names[int(index)], "probability": round(float(value), 5)}
        for value, index in zip(values, indices)
    ]
    print(json.dumps({"image": str(Path(args.image)), "predictions": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
