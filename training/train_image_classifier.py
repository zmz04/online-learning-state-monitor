import argparse
import json
import random
import sys
import time
from pathlib import Path

try:
    import torch
    from PIL import Image, ImageDraw
    from torch import nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, models, transforms
except ImportError as exc:
    print("Missing training dependency:", exc)
    print("Run install_torch_cpu.bat first.")
    sys.exit(2)


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SMOKE_CLASSES = ["focused", "distracted", "confused", "anxious", "cheating"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an image classifier for expression or learning-state recognition."
    )
    parser.add_argument("--data-dir", default="datasets/Learning_State_5Class")
    parser.add_argument("--output", default="models/learning_state_model.pt")
    parser.add_argument("--report", default="reports/image_classifier_training_report.json")
    parser.add_argument(
        "--model",
        choices=["mobilenet_v3_small", "resnet18", "efficientnet_b0", "tiny_cnn"],
        default="mobilenet_v3_small",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-ratio", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_smoke_dataset(root):
    root = Path(root)
    train_root = root / "train"
    val_root = root / "val"
    if train_root.exists() and val_root.exists():
        return root

    colors = {
        "focused": (35, 150, 135),
        "distracted": (210, 140, 40),
        "confused": (65, 120, 220),
        "anxious": (210, 80, 90),
        "cheating": (120, 80, 160),
    }
    for split, count in [("train", 32), ("val", 10)]:
        for label in SMOKE_CLASSES:
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                image = Image.new("RGB", (224, 224), (238, 242, 244))
                draw = ImageDraw.Draw(image)
                base = colors[label]
                jitter = tuple(max(0, min(255, channel + random.randint(-18, 18))) for channel in base)
                draw.rectangle([20, 20, 204, 204], outline=jitter, width=8)
                if label == "focused":
                    draw.ellipse([72, 62, 98, 88], fill=jitter)
                    draw.ellipse([126, 62, 152, 88], fill=jitter)
                    draw.arc([76, 92, 150, 160], 20, 160, fill=jitter, width=6)
                elif label == "distracted":
                    draw.line([55, 80, 105, 62, 155, 78], fill=jitter, width=8)
                    draw.line([132, 118, 188, 92], fill=jitter, width=9)
                elif label == "confused":
                    draw.line([65, 70, 102, 58], fill=jitter, width=7)
                    draw.line([122, 58, 160, 70], fill=jitter, width=7)
                    draw.arc([82, 118, 150, 164], 200, 340, fill=jitter, width=6)
                elif label == "anxious":
                    draw.polygon([(112, 42), (166, 150), (58, 150)], outline=jitter, width=8)
                    draw.line([112, 78, 112, 128], fill=jitter, width=8)
                else:
                    draw.rectangle([70, 72, 154, 156], outline=jitter, width=8)
                    draw.line([58, 50, 172, 170], fill=jitter, width=8)
                image.save(folder / f"{label}_{index:03d}.png")
    return root


def build_transforms(image_size):
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def split_roots(data_dir):
    data_dir = Path(data_dir)
    train_root = data_dir / "train"
    val_root = data_dir / "val"
    valid_root = data_dir / "valid"
    test_root = data_dir / "test"

    if train_root.exists():
        if val_root.exists():
            return train_root, val_root
        if valid_root.exists():
            return train_root, valid_root
        if test_root.exists():
            return train_root, test_root
    return None, None


def load_datasets(data_dir, image_size, val_ratio, seed):
    train_tf, eval_tf = build_transforms(image_size)
    train_root, val_root = split_roots(data_dir)

    if train_root and val_root:
        train_data = datasets.ImageFolder(train_root, transform=train_tf)
        val_data = datasets.ImageFolder(val_root, transform=eval_tf)
        if train_data.classes != val_data.classes:
            raise ValueError(
                f"Train and validation classes differ: {train_data.classes} vs {val_data.classes}"
            )
        return train_data, val_data, train_data.classes

    all_data_train = datasets.ImageFolder(data_dir, transform=train_tf)
    all_data_eval = datasets.ImageFolder(data_dir, transform=eval_tf)
    if len(all_data_train) < 10:
        raise ValueError("Dataset is too small. Put images into class folders or use --smoke-test.")

    val_count = max(1, int(len(all_data_train) * val_ratio))
    train_count = len(all_data_train) - val_count
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        range(len(all_data_train)), [train_count, val_count], generator=generator
    )
    train_data = torch.utils.data.Subset(all_data_train, train_subset.indices)
    val_data = torch.utils.data.Subset(all_data_eval, val_subset.indices)
    return train_data, val_data, all_data_train.classes


def build_model(model_name, num_classes, pretrained):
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
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model: {model_name}")


def safe_build_model(model_name, num_classes, pretrained):
    if not pretrained:
        return build_model(model_name, num_classes, pretrained=False)
    try:
        return build_model(model_name, num_classes, pretrained=True)
    except Exception as exc:
        print(f"Could not load pretrained weights: {exc}")
        print("Falling back to random initialization.")
        return build_model(model_name, num_classes, pretrained=False)


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    total = 0
    correct = 0
    loss_sum = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch = labels.size(0)
        loss_sum += float(loss.item()) * batch
        total += batch
        correct += int((logits.argmax(dim=1) == labels).sum().item())

    if total == 0:
        return {"loss": 0.0, "accuracy": 0.0}
    return {"loss": loss_sum / total, "accuracy": correct / total}


def confusion_matrix(model, loader, device, num_classes):
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu()
            for target, pred in zip(labels.cpu(), preds):
                matrix[int(target), int(pred)] += 1
    return matrix.tolist()


def save_checkpoint(path, model, args, class_names, best_val_acc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_name": args.model,
            "class_names": class_names,
            "image_size": args.image_size,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "best_val_accuracy": best_val_acc,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        path,
    )


def main():
    args = parse_args()
    seed_everything(args.seed)

    data_dir = Path(args.data_dir)
    if args.smoke_test:
        data_dir = create_smoke_dataset("datasets/_smoke_image_classifier")

    if not data_dir.exists():
        print(f"Dataset not found: {data_dir}")
        print("Expected structure:")
        print("  datasets/Learning_State_5Class/train/focused/*.jpg")
        print("  datasets/Learning_State_5Class/train/distracted/*.jpg")
        print("  datasets/Learning_State_5Class/train/confused/*.jpg")
        print("  datasets/Learning_State_5Class/train/anxious/*.jpg")
        print("  datasets/Learning_State_5Class/train/cheating/*.jpg")
        print("  datasets/Learning_State_5Class/val/focused/*.jpg")
        print("Run train_smoke_test.bat if you only want to verify the training pipeline.")
        return 2

    train_data, val_data, class_names = load_datasets(data_dir, args.image_size, args.val_ratio, args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Dataset: {data_dir}")
    print(f"Classes: {class_names}")
    print(f"Train samples: {len(train_data)} | Val samples: {len(val_data)}")

    model = safe_build_model(args.model, len(class_names), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val_acc = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_metrics = run_epoch(model, val_loader, criterion, None, device, train=False)
        scheduler.step()
        elapsed = time.time() - started

        record = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 5),
            "train_accuracy": round(train_metrics["accuracy"], 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_accuracy": round(val_metrics["accuracy"], 5),
            "seconds": round(elapsed, 2),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_acc={record['train_accuracy']:.3f} "
            f"val_acc={record['val_accuracy']:.3f} "
            f"val_loss={record['val_loss']:.4f} "
            f"time={record['seconds']}s"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            save_checkpoint(args.output, model, args, class_names, best_val_acc)
            print(f"Saved best checkpoint: {args.output}")

    matrix = confusion_matrix(model, val_loader, device, len(class_names))
    report = {
        "dataset": str(data_dir),
        "output": str(args.output),
        "model": args.model,
        "class_names": class_names,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "best_val_accuracy": round(best_val_acc, 5),
        "history": history,
        "confusion_matrix": matrix,
        "note": "Smoke-test metrics only verify the pipeline and are not real model quality." if args.smoke_test else "",
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Training report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
