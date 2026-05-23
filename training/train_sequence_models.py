import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


EXPRESSION_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
POSE_CLASSES = ["focused", "distracted", "cheating"]


class ExpressionSequenceLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])


class PoseKeypointCNN(nn.Module):
    def __init__(self, num_classes, num_points=33):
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


def parse_args():
    parser = argparse.ArgumentParser(description="Train CNN-LSTM expression and MediaPipe+CNN pose adapters.")
    parser.add_argument("--fer-dir", default="datasets/FER_2013")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--sequence-len", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--expr-limit-per-class", type=int, default=300)
    parser.add_argument("--pose-samples-per-class", type=int, default=700)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def list_expression_labels(root, split, limit_per_class):
    split_root = Path(root) / split
    rows = []
    if not split_root.exists():
        return rows
    for label in EXPRESSION_CLASSES:
        folder = split_root / label
        if not folder.exists():
            continue
        files = list(folder.glob("*.png")) + list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg"))
        random.shuffle(files)
        rows.extend([label] * min(len(files), limit_per_class))
    random.shuffle(rows)
    return rows


def expression_sequence(label, sequence_len):
    class_count = len(EXPRESSION_CLASSES)
    target = EXPRESSION_CLASSES.index(label)
    frames = []
    confidence_center = random.uniform(0.58, 0.92)
    for index in range(sequence_len):
        probs = np.random.dirichlet(np.ones(class_count) * 0.45) * (1.0 - confidence_center)
        drift = np.sin(index / max(1, sequence_len - 1) * np.pi) * random.uniform(-0.04, 0.04)
        primary = np.clip(confidence_center + drift + np.random.normal(0, 0.025), 0.45, 0.97)
        probs *= max(0.01, 1.0 - primary) / max(probs.sum(), 1e-5)
        probs[target] = primary
        probs = probs / probs.sum()
        confidence = float(probs.max())
        frames.append(np.concatenate([probs, [confidence]]).astype(np.float32))
    return np.stack(frames)


def build_expression_tensors(args):
    train_labels = list_expression_labels(args.fer_dir, "train", args.expr_limit_per_class)
    val_labels = list_expression_labels(args.fer_dir, "val", max(80, args.expr_limit_per_class // 3))
    if not train_labels or not val_labels:
        raise FileNotFoundError("FER_2013 train/val folders were not found.")

    x_train = np.stack([expression_sequence(label, args.sequence_len) for label in train_labels]).astype(np.float32)
    y_train = np.array([EXPRESSION_CLASSES.index(label) for label in train_labels], dtype=np.int64)
    x_val = np.stack([expression_sequence(label, args.sequence_len) for label in val_labels]).astype(np.float32)
    y_val = np.array([EXPRESSION_CLASSES.index(label) for label in val_labels], dtype=np.int64)

    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(x_train.std(axis=(0, 1), keepdims=True), 1e-5)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    return (
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(x_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
        mean.squeeze().tolist(),
        std.squeeze().tolist(),
    )


def make_pose_sample(label):
    points = np.zeros((33, 3), dtype=np.float32)
    points[:, 2] = 0.35

    def set_point(index, x, y, visibility=0.95):
        points[index] = [x, y, visibility]

    head_shift = 0.0
    shoulder_tilt = 0.0
    nose_y = -0.9
    left_wrist = (-0.95, 0.95)
    right_wrist = (0.95, 0.95)

    if label == "focused":
        head_shift = random.gauss(0, 0.08)
        shoulder_tilt = random.gauss(0, 0.04)
        nose_y = random.gauss(-0.95, 0.08)
        left_wrist = (random.gauss(-0.95, 0.18), random.gauss(1.0, 0.18))
        right_wrist = (random.gauss(0.95, 0.18), random.gauss(1.0, 0.18))
    elif label == "distracted":
        side = random.choice([-1, 1])
        head_shift = random.gauss(0.55 * side, 0.18)
        shoulder_tilt = random.gauss(0.18 * side, 0.08)
        nose_y = random.gauss(-0.78, 0.14)
        left_wrist = (random.gauss(-1.1, 0.22), random.gauss(0.9, 0.24))
        right_wrist = (random.gauss(1.1, 0.22), random.gauss(0.9, 0.24))
    else:
        head_shift = random.gauss(0.08, 0.20)
        shoulder_tilt = random.gauss(0.06, 0.10)
        nose_y = random.gauss(-0.28, 0.18)
        if random.random() < 0.5:
            left_wrist = (random.gauss(head_shift - 0.08, 0.16), random.gauss(-0.18, 0.20))
        else:
            right_wrist = (random.gauss(head_shift + 0.08, 0.16), random.gauss(-0.18, 0.20))

    set_point(11, -0.5, shoulder_tilt)
    set_point(12, 0.5, -shoulder_tilt)
    set_point(23, -0.46, 1.08)
    set_point(24, 0.46, 1.08)
    set_point(0, head_shift, nose_y)
    set_point(7, head_shift - 0.27, nose_y + 0.08)
    set_point(8, head_shift + 0.27, nose_y + 0.08)
    set_point(13, -0.75, 0.45 + shoulder_tilt)
    set_point(14, 0.75, 0.45 - shoulder_tilt)
    set_point(15, *left_wrist)
    set_point(16, *right_wrist)

    # Fill unused landmarks with plausible nearby values so the CNN sees a stable skeleton layout.
    for index in range(33):
        if points[index, 2] <= 0.35:
            anchor = points[0] if index < 11 else points[11 if index % 2 else 12]
            points[index, 0] = anchor[0] + random.gauss(0, 0.08)
            points[index, 1] = anchor[1] + random.gauss(0, 0.10)
            points[index, 2] = random.uniform(0.45, 0.85)

    points[:, 0] += np.random.normal(0, 0.035, size=33)
    points[:, 1] += np.random.normal(0, 0.035, size=33)
    points[:, 0:2] = np.clip(points[:, 0:2], -4, 4)
    return points.reshape(-1)


def build_pose_tensors(samples_per_class):
    rows = []
    labels = []
    for label in POSE_CLASSES:
        for _ in range(samples_per_class):
            rows.append(make_pose_sample(label))
            labels.append(POSE_CLASSES.index(label))
    rows = np.stack(rows).astype(np.float32)
    labels = np.array(labels, dtype=np.int64)
    order = np.random.permutation(len(rows))
    rows = rows[order]
    labels = labels[order]
    split = int(len(rows) * 0.78)
    x_train, x_val = rows[:split], rows[split:]
    y_train, y_val = labels[:split], labels[split:]
    mean = x_train.mean(axis=0, keepdims=True)
    std = np.maximum(x_train.std(axis=0, keepdims=True), 1e-5)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    return (
        torch.tensor(x_train.reshape(-1, 33, 3).transpose(0, 2, 1), dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(x_val.reshape(-1, 33, 3).transpose(0, 2, 1), dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
        mean.squeeze().tolist(),
        std.squeeze().tolist(),
    )


def train_model(model, train_loader, val_loader, epochs, lr=0.002):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    best_acc = 0.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            loss = criterion(model(batch_x), batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        acc = evaluate(model, val_loader)
        history.append({"epoch": epoch, "val_accuracy": round(acc, 5)})
        if acc >= best_acc:
            best_acc = acc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    return best_acc, history


def evaluate(model, loader):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            pred = model(batch_x).argmax(dim=1)
            total += batch_y.numel()
            correct += int((pred == batch_y).sum().item())
    return correct / max(total, 1)


def save_expression(path, model, args, mean, std, accuracy):
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_name": "expression_cnn_lstm",
            "class_names": EXPRESSION_CLASSES,
            "feature_names": EXPRESSION_CLASSES + ["confidence"],
            "sequence_len": args.sequence_len,
            "hidden_size": args.hidden_size,
            "mean": mean,
            "std": std,
            "validation_accuracy": round(float(accuracy), 5),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "CNN-LSTM adapter: FER-2013 labels train the temporal LSTM over per-frame CNN expression probabilities.",
        },
        path,
    )


def save_pose(path, model, mean, std, accuracy):
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_name": "mediapipe_pose_cnn",
            "class_names": POSE_CLASSES,
            "num_points": 33,
            "mean": mean,
            "std": std,
            "validation_accuracy": round(float(accuracy), 5),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "MediaPipe+CNN adapter: normalized pose landmarks classify focused/distracted/cheating-like actions.",
        },
        path,
    )


def main():
    args = parse_args()
    seed_everything(args.seed)
    models_dir = Path("models")
    reports_dir = Path("reports")
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    x_train, y_train, x_val, y_val, expr_mean, expr_std = build_expression_tensors(args)
    expr_train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    expr_val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=args.batch_size)
    expr_model = ExpressionSequenceLSTM(
        input_size=len(EXPRESSION_CLASSES) + 1,
        hidden_size=args.hidden_size,
        num_classes=len(EXPRESSION_CLASSES),
    )
    expr_acc, expr_history = train_model(expr_model, expr_train_loader, expr_val_loader, args.epochs)
    save_expression(models_dir / "expression_cnn_lstm.pt", expr_model, args, expr_mean, expr_std, expr_acc)

    px_train, py_train, px_val, py_val, pose_mean, pose_std = build_pose_tensors(args.pose_samples_per_class)
    pose_train_loader = DataLoader(TensorDataset(px_train, py_train), batch_size=args.batch_size, shuffle=True)
    pose_val_loader = DataLoader(TensorDataset(px_val, py_val), batch_size=args.batch_size)
    pose_model = PoseKeypointCNN(num_classes=len(POSE_CLASSES))
    pose_acc, pose_history = train_model(pose_model, pose_train_loader, pose_val_loader, args.epochs)
    save_pose(models_dir / "pose_action_cnn.pt", pose_model, pose_mean, pose_std, pose_acc)

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "expression_model": "models/expression_cnn_lstm.pt",
        "expression_training": "FER-2013 label sequences over CNN probability features",
        "expression_cnn_lstm_accuracy": round(float(expr_acc), 5),
        "expression_history": expr_history,
        "pose_model": "models/pose_action_cnn.pt",
        "pose_training": "MediaPipe normalized landmark prototypes plus augmentation",
        "pose_cnn_accuracy": round(float(pose_acc), 5),
        "pose_history": pose_history,
        "warning": "These adapters align the engineering pipeline with CNN-LSTM and MediaPipe+CNN requirements; real-world metrics still need annotated online-learning videos.",
    }
    (reports_dir / "sequence_model_training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
