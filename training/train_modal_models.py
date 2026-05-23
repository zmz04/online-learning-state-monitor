import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


STATE_KEYS = ["focused", "distracted", "confused", "anxious", "cheating"]
FUSION_FEATURES = [
    "visual_focus",
    "visual_confidence",
    "face_score",
    "head_score",
    "pose_score",
    "motion_score",
    "eye_aspect",
    "yaw",
    "pitch_proxy",
    "mouth_open",
    "brow_gap",
    "hand_near_face",
    "no_face_frames",
    "expression_confidence",
    "expr_angry",
    "expr_disgust",
    "expr_fear",
    "expr_happy",
    "expr_neutral",
    "expr_sad",
    "expr_surprise",
    "voice_score",
    "voice_risk",
    "voice_energy",
    "voice_active_ratio",
    "voice_variation",
    "quiz_score",
    "quiz_risk",
    "quiz_accuracy",
    "quiz_avg_response",
    "quiz_idle_seconds",
    "quiz_count",
]

POSE_FEATURES = [
    "face_score",
    "head_score",
    "pose_score",
    "motion_score",
    "eye_aspect",
    "yaw",
    "pitch_proxy",
    "mouth_open",
    "brow_gap",
    "hand_near_face",
    "no_face_frames",
]

QUIZ_FEATURES = [
    "quiz_score",
    "quiz_risk",
    "quiz_accuracy",
    "quiz_avg_response",
    "quiz_idle_seconds",
    "quiz_count",
]


class VoiceLSTM(nn.Module):
    def __init__(self, input_size=5, hidden_size=32, num_classes=5):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])


def clamp(value, low=0.0, high=100.0):
    return max(low, min(high, value))


def sample_for_state(state):
    if state == "focused":
        visual_focus = random.gauss(82, 7)
        face_score = random.gauss(84, 7)
        head_score = random.gauss(83, 8)
        pose_score = random.gauss(82, 8)
        motion_score = random.gauss(78, 9)
        eye = random.gauss(0.30, 0.04)
        yaw = abs(random.gauss(0.06, 0.04))
        pitch = random.gauss(0.01, 0.04)
        mouth = abs(random.gauss(0.025, 0.015))
        brow = random.gauss(0.075, 0.012)
        hand = random.random() < 0.04
        no_face = 0
        expr = expression_probs("neutral", confidence=random.uniform(45, 75))
        voice = voice_features("sigh")
        quiz = quiz_features("stable")
    elif state == "distracted":
        visual_focus = random.gauss(42, 13)
        face_score = random.gauss(52, 18)
        head_score = random.gauss(45, 18)
        pose_score = random.gauss(55, 18)
        motion_score = random.gauss(48, 18)
        eye = random.gauss(0.25, 0.06)
        yaw = abs(random.gauss(0.26, 0.12))
        pitch = random.gauss(0.10, 0.12)
        mouth = abs(random.gauss(0.035, 0.025))
        brow = random.gauss(0.075, 0.018)
        hand = random.random() < 0.18
        no_face = random.choice([0, 0, 2, 5, 10])
        expr = expression_probs("neutral", confidence=random.uniform(30, 60))
        voice = voice_features("quiet")
        quiz = quiz_features("idle")
    elif state == "confused":
        visual_focus = random.gauss(60, 12)
        face_score = random.gauss(68, 12)
        head_score = random.gauss(62, 14)
        pose_score = random.gauss(72, 12)
        motion_score = random.gauss(62, 14)
        eye = random.gauss(0.27, 0.04)
        yaw = abs(random.gauss(0.10, 0.08))
        pitch = random.gauss(0.04, 0.08)
        mouth = abs(random.gauss(0.060, 0.030))
        brow = random.gauss(0.052, 0.015)
        hand = random.random() < 0.12
        no_face = 0
        expr = expression_probs(random.choice(["surprise", "sad"]), confidence=random.uniform(42, 72))
        voice = voice_features("quiet")
        quiz = quiz_features("blocked")
    elif state == "anxious":
        visual_focus = random.gauss(55, 15)
        face_score = random.gauss(62, 15)
        head_score = random.gauss(58, 15)
        pose_score = random.gauss(65, 15)
        motion_score = random.gauss(42, 18)
        eye = random.gauss(0.23, 0.055)
        yaw = abs(random.gauss(0.15, 0.10))
        pitch = random.gauss(0.05, 0.10)
        mouth = abs(random.gauss(0.070, 0.035))
        brow = random.gauss(0.048, 0.018)
        hand = random.random() < 0.16
        no_face = random.choice([0, 0, 1, 2])
        expr = expression_probs(random.choice(["fear", "angry", "sad"]), confidence=random.uniform(45, 78))
        voice = voice_features("anxious")
        quiz = quiz_features("blocked")
    else:
        visual_focus = random.gauss(35, 15)
        face_score = random.gauss(48, 20)
        head_score = random.gauss(35, 18)
        pose_score = random.gauss(45, 18)
        motion_score = random.gauss(45, 20)
        eye = random.gauss(0.23, 0.07)
        yaw = abs(random.gauss(0.28, 0.14))
        pitch = random.gauss(0.24, 0.13)
        mouth = abs(random.gauss(0.045, 0.030))
        brow = random.gauss(0.070, 0.020)
        hand = random.random() < 0.58
        no_face = random.choice([0, 2, 6, 12])
        expr = expression_probs("neutral", confidence=random.uniform(25, 55))
        voice = voice_features("talking")
        quiz = quiz_features("suspicious")

    row = {
        "state": state,
        "visual_focus": clamp(visual_focus),
        "visual_confidence": clamp(random.gauss(62, 14)),
        "face_score": clamp(face_score),
        "head_score": clamp(head_score),
        "pose_score": clamp(pose_score),
        "motion_score": clamp(motion_score),
        "eye_aspect": max(0, eye),
        "yaw": abs(yaw),
        "pitch_proxy": pitch,
        "mouth_open": max(0, mouth),
        "brow_gap": max(0, brow),
        "hand_near_face": 1.0 if hand else 0.0,
        "no_face_frames": float(no_face),
    }
    row.update(expr)
    row.update(voice)
    row.update(quiz)
    return row


def expression_probs(primary, confidence):
    labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    remaining = max(0, 100 - confidence)
    values = {f"expr_{label}": remaining / (len(labels) - 1) for label in labels}
    values[f"expr_{primary}"] = confidence
    values["expression_confidence"] = confidence
    return values


def voice_features(kind):
    if kind == "quiet":
        energy = random.uniform(2, 15)
        active = random.uniform(0.0, 0.16)
        variation = random.uniform(1, 12)
        score = random.uniform(70, 90)
        risk = random.uniform(5, 25)
    elif kind == "talking":
        energy = random.uniform(35, 75)
        active = random.uniform(0.45, 0.95)
        variation = random.uniform(15, 42)
        score = random.uniform(22, 58)
        risk = random.uniform(55, 90)
    elif kind == "sigh":
        energy = random.uniform(12, 36)
        active = random.uniform(0.10, 0.35)
        variation = random.uniform(18, 36)
        score = random.uniform(45, 72)
        risk = random.uniform(35, 66)
    else:
        energy = random.uniform(18, 55)
        active = random.uniform(0.22, 0.70)
        variation = random.uniform(24, 60)
        score = random.uniform(30, 62)
        risk = random.uniform(50, 86)
    return {
        "voice_score": score,
        "voice_risk": risk,
        "voice_energy": energy,
        "voice_active_ratio": active,
        "voice_variation": variation,
        "voice_label": kind,
    }


def quiz_features(kind):
    if kind == "stable":
        accuracy = random.uniform(0.72, 0.98)
        avg = random.uniform(4, 16)
        idle = random.uniform(0, 15)
        count = random.uniform(8, 40)
    elif kind == "idle":
        accuracy = random.uniform(0.55, 0.90)
        avg = random.uniform(8, 24)
        idle = random.uniform(35, 120)
        count = random.uniform(0, 25)
    elif kind == "blocked":
        accuracy = random.uniform(0.10, 0.55)
        avg = random.uniform(18, 45)
        idle = random.uniform(5, 35)
        count = random.uniform(8, 35)
    else:
        accuracy = random.uniform(0.55, 1.0)
        avg = random.choice([random.uniform(0.5, 2.0), random.uniform(32, 60)])
        idle = random.uniform(10, 90)
        count = random.uniform(2, 30)
    score = clamp(accuracy * 72 + max(0, 28 - avg) * 1.1 - min(idle, 90) * 0.18)
    risk = clamp((1 - accuracy) * 55 + max(0, avg - 16) * 2.0 + min(idle, 90) * 0.4)
    return {
        "quiz_score": score,
        "quiz_risk": risk,
        "quiz_accuracy": accuracy,
        "quiz_avg_response": avg,
        "quiz_idle_seconds": idle,
        "quiz_count": count,
    }


def generate_weak_dataset(samples_per_class=360, seed=42):
    random.seed(seed)
    rows = []
    for state in STATE_KEYS:
        for _ in range(samples_per_class):
            rows.append(sample_for_state(state))
    random.shuffle(rows)
    return pd.DataFrame(rows)


def load_training_dataset():
    subset_path = Path("datasets/Minimal_1200/fusion/learning_state_features.csv")
    if subset_path.exists():
        df = pd.read_csv(subset_path)
        return df, subset_path, "minimal_1200_subset"
    df = generate_weak_dataset(samples_per_class=360)
    return df, Path("datasets/weak_learning_state_features.csv"), "generated_weak_features"


def train_sklearn_model(df, features, target, model, path, note):
    x_train, x_val, y_train, y_val = train_test_split(
        df[features], df[target], test_size=0.22, random_state=42, stratify=df[target]
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_val)
    acc = float(accuracy_score(y_val, pred))
    bundle = {
        "model": model,
        "feature_names": features,
        "class_names": sorted(list(df[target].unique())),
        "validation_accuracy": round(acc, 5),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": note,
        "classification_report": classification_report(y_val, pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_val, pred, labels=sorted(list(df[target].unique()))).tolist(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def build_voice_sequences(df, sequence_len=18):
    xs = []
    ys = []
    class_names = ["quiet", "talking", "sigh", "anxious"]
    label_to_index = {label: i for i, label in enumerate(class_names)}
    for _, row in df.iterrows():
        label = row["voice_label"]
        base = np.array(
            [
                row["voice_score"],
                row["voice_risk"],
                row["voice_energy"],
                row["voice_active_ratio"] * 100,
                row["voice_variation"],
            ],
            dtype=np.float32,
        )
        noise_scale = np.array([5, 5, 6, 8, 5], dtype=np.float32)
        seq = np.stack([base + np.random.normal(0, noise_scale) for _ in range(sequence_len)]).astype(np.float32)
        xs.append(seq)
        ys.append(label_to_index[label])
    x = torch.tensor(np.stack(xs), dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.long)
    mean = x.mean(dim=(0, 1), keepdim=True)
    std = x.std(dim=(0, 1), keepdim=True).clamp_min(1e-4)
    x = (x - mean) / std
    return x, y, mean.squeeze().numpy().tolist(), std.squeeze().numpy().tolist(), class_names


def train_voice_lstm(df, path, report_path):
    torch.manual_seed(42)
    x, y, mean, std, class_names = build_voice_sequences(df)
    indices = torch.randperm(len(x))
    split = int(len(x) * 0.78)
    train_idx, val_idx = indices[:split], indices[split:]
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]), batch_size=128)
    model = VoiceLSTM(num_classes=len(class_names))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_acc = 0.0
    best_state = None
    for epoch in range(1, 12):
        model.train()
        for batch_x, batch_y in train_loader:
            loss = criterion(model(batch_x), batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        acc = evaluate_torch(model, val_loader)
        history.append({"epoch": epoch, "val_accuracy": round(acc, 5)})
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "class_names": class_names,
            "feature_names": ["voice_score", "voice_risk", "voice_energy", "voice_active_ratio_x100", "voice_variation"],
            "mean": mean,
            "std": std,
            "validation_accuracy": round(best_acc, 5),
            "note": "Weak-label LSTM baseline for voice events: quiet/talking/sigh/anxious. Replace with TED-LIUM/real online-learning audio labels for real metrics.",
        },
        path,
    )
    report = {"best_val_accuracy": round(best_acc, 5), "history": history}
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def evaluate_torch(model, loader):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            pred = model(batch_x).argmax(dim=1)
            total += batch_y.numel()
            correct += int((pred == batch_y).sum().item())
    return correct / max(total, 1)


def main():
    reports_dir = Path("reports")
    models_dir = Path("models")
    datasets_dir = Path("datasets")
    reports_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    datasets_dir.mkdir(exist_ok=True)

    df, dataset_path, dataset_mode = load_training_dataset()
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dataset_path, index=False, encoding="utf-8-sig")

    pose_bundle = train_sklearn_model(
        df,
        POSE_FEATURES,
        "state",
        Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=4.0, gamma="scale", probability=True))]),
        models_dir / "pose_action_svm.joblib",
        "Weak-label MediaPipe feature model. Use real MPII/online-learning pose labels for publishable metrics.",
    )
    quiz_bundle = train_sklearn_model(
        df,
        QUIZ_FEATURES,
        "state",
        Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=3.0, gamma="scale", probability=True))]),
        models_dir / "quiz_behavior_svm.joblib",
        "Weak-label answer-behavior SVM. Replace with KDD Cup 2010 adapted features for real metrics.",
    )
    fusion_bundle = train_sklearn_model(
        df,
        FUSION_FEATURES,
        "state",
        RandomForestClassifier(n_estimators=260, max_depth=12, random_state=42, class_weight="balanced"),
        models_dir / "fusion_state_model.joblib",
        "Weak-label feature-level + decision-level fusion baseline. Validate on real annotated online-learning sessions.",
    )
    voice_report = train_voice_lstm(
        df,
        models_dir / "voice_state_lstm.pt",
        reports_dir / "voice_lstm_training_report.json",
    )
    summary = {
        "dataset": str(dataset_path),
        "dataset_mode": dataset_mode,
        "samples": int(len(df)),
        "samples_per_class": df["state"].value_counts().to_dict(),
        "pose_action_svm_accuracy": pose_bundle["validation_accuracy"],
        "quiz_behavior_svm_accuracy": quiz_bundle["validation_accuracy"],
        "fusion_state_model_accuracy": fusion_bundle["validation_accuracy"],
        "voice_lstm_accuracy": voice_report["best_val_accuracy"],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "warning": "These are weak-label baseline metrics generated from engineered distributions, not proof of real-world accuracy.",
    }
    (reports_dir / "modal_model_training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
