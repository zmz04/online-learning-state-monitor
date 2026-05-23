import random
import threading
import time
from collections import deque

import numpy as np

from runtime_models import SklearnRuntimeModel, VoiceEventLSTMRuntime, build_learning_features, normalize_state_scores

try:
    import sounddevice as sd
except Exception:
    sd = None


STATE_LABELS = {
    "waiting": "等待检测",
    "focused": "认真学习",
    "distracted": "开小差",
    "confused": "困惑",
    "anxious": "焦虑",
    "cheating": "疑似异常",
}


def clamp(value, low=0, high=100):
    return max(low, min(high, value))


class VoiceAnalyzer:
    """Lightweight microphone feature analyzer.

    This is not speech recognition. It measures energy, silence ratio and
    short-term variation as a real-time auxiliary signal.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.samples = deque(maxlen=80)
        self.status = self._empty("未启动")
        self.error = None
        self.voice_model = VoiceEventLSTMRuntime()

    def start(self):
        if sd is None:
            with self.lock:
                self.status = self._empty("sounddevice 不可用，无法启动麦克风")
                self.error = "sounddevice unavailable"
            return False

        with self.lock:
            if self.running:
                return True
            self.running = True
            self.status = self._empty("正在采集麦克风")
            self.error = None

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        with self.lock:
            self.running = False
            self.status = self._empty("已停止")
            self.samples.clear()

    def get_status(self):
        with self.lock:
            payload = dict(self.status)
            payload["history"] = list(self.samples)
            payload["error"] = self.error
            return payload

    def _run(self):
        sample_rate = 16000
        block_size = 1600
        try:
            with sd.InputStream(channels=1, samplerate=sample_rate, blocksize=block_size, dtype="float32") as stream:
                while True:
                    with self.lock:
                        if not self.running:
                            break

                    block, _ = stream.read(block_size)
                    mono = block[:, 0]
                    rms = float(np.sqrt(np.mean(np.square(mono))) + 1e-8)
                    peak = float(np.max(np.abs(mono)) + 1e-8)
                    energy = clamp(rms * 900)
                    active = energy > 8
                    now = time.time()

                    self.samples.append(
                        {
                            "time": round(now, 2),
                            "energy": round(energy, 2),
                            "peak": round(clamp(peak * 180), 2),
                            "active": active,
                        }
                    )
                    with self.lock:
                        self.status = self._summarize()
        except Exception as exc:
            with self.lock:
                self.running = False
                self.error = str(exc)
                self.status = self._empty(f"麦克风启动失败：{exc}")

    def _summarize(self):
        items = list(self.samples)
        if len(items) < 4:
            return self._empty("正在积累语音特征")

        energies = np.array([item["energy"] for item in items[-30:]], dtype=np.float32)
        active_ratio = float(np.mean([item["active"] for item in items[-30:]]))
        mean_energy = float(np.mean(energies))
        variation = float(np.std(energies))

        if active_ratio < 0.12:
            label = "安静"
            note = "语音活动较少，适合自学/答题场景。"
            score = 75
            risk = 18
        elif variation > 20 or mean_energy > 42:
            label = "波动"
            note = "音量或语音节奏波动较大，可能在焦虑、交谈或求助。"
            score = clamp(72 - variation * 0.8)
            risk = clamp(variation * 1.6 + mean_energy * 0.7)
        else:
            label = "正常"
            note = "语音活动处于正常范围。"
            score = 82
            risk = 20

        status = {
            "running": True,
            "label": label,
            "score": int(round(score)),
            "risk": int(round(risk)),
            "energy": round(mean_energy, 2),
            "activeRatio": round(active_ratio, 2),
            "variation": round(variation, 2),
            "note": note,
        }
        prediction = self.voice_model.predict(status)
        if prediction:
            status["lstm"] = prediction
            status["note"] = f"{note} LSTM语音事件：{prediction['label']}（{prediction['confidence']}%）。"
        return status

    def _empty(self, message):
        return {
            "running": False,
            "label": "等待",
            "score": 0,
            "risk": 0,
            "energy": 0,
            "activeRatio": 0,
            "variation": 0,
            "note": message,
            "lstm": None,
        }


class QuizBehaviorAnalyzer:
    """Analyze learning-platform answer behavior."""

    def __init__(self):
        self.lock = threading.Lock()
        self.events = deque(maxlen=120)
        self.last_event_time = None

    def add_event(self, correct=True, response_time=None):
        now = time.time()
        if response_time is None:
            response_time = random.uniform(3.0, 18.0)
        event = {
            "time": round(now, 2),
            "correct": bool(correct),
            "responseTime": float(response_time),
        }
        with self.lock:
            self.events.append(event)
            self.last_event_time = now
        return self.get_status()

    def simulate(self):
        correct = random.random() > 0.28
        response_time = random.choice([random.uniform(4, 9), random.uniform(10, 24), random.uniform(25, 45)])
        return self.add_event(correct=correct, response_time=response_time)

    def reset(self):
        with self.lock:
            self.events.clear()
            self.last_event_time = None

    def get_status(self):
        with self.lock:
            events = list(self.events)
            last_event_time = self.last_event_time

        now = time.time()
        if not events:
            idle = int(now - last_event_time) if last_event_time else 0
            return {
                "label": "等待",
                "score": 0,
                "risk": 0,
                "accuracy": 0,
                "avgResponse": 0,
                "idleSeconds": idle,
                "count": 0,
                "note": "尚未收到答题行为数据，可用按钮模拟学习平台事件。",
                "events": events,
            }

        window = events[-20:]
        accuracy = sum(1 for event in window if event["correct"]) / len(window)
        avg_response = sum(event["responseTime"] for event in window) / len(window)
        idle = int(now - events[-1]["time"])
        repeated_wrong = self._recent_wrong_streak(window)

        score = clamp(accuracy * 72 + max(0, 28 - avg_response) * 1.1 - repeated_wrong * 8 - min(idle, 90) * 0.18)
        risk = clamp((1 - accuracy) * 55 + max(0, avg_response - 16) * 2.0 + repeated_wrong * 12 + min(idle, 90) * 0.4)

        if idle > 45:
            label = "停滞"
            note = "较长时间没有答题事件，可能离开学习任务。"
        elif repeated_wrong >= 3:
            label = "受阻"
            note = "连续错误较多，建议推送提示或例题。"
        elif accuracy < 0.55:
            label = "错误偏多"
            note = "近期正确率偏低，疑似困惑。"
        elif avg_response > 24:
            label = "答题放缓"
            note = "答题耗时偏长，需要结合视觉/语音判断。"
        else:
            label = "稳定"
            note = "答题速度和正确率整体稳定。"

        return {
            "label": label,
            "score": int(round(score)),
            "risk": int(round(risk)),
            "accuracy": round(accuracy, 2),
            "avgResponse": round(avg_response, 2),
            "idleSeconds": idle,
            "count": len(events),
            "note": note,
            "events": events,
        }

    def _recent_wrong_streak(self, events):
        streak = 0
        for event in reversed(events):
            if event["correct"]:
                break
            streak += 1
        return streak


class MultiModalFusionEngine:
    """Feature-level + decision-level fusion for the demo system."""

    def __init__(self):
        self.pose_model = SklearnRuntimeModel("models/pose_action_svm.joblib")
        self.quiz_model = SklearnRuntimeModel("models/quiz_behavior_svm.joblib")
        self.fusion_model = SklearnRuntimeModel("models/fusion_state_model.joblib")

    def fuse(self, visual, voice, quiz):
        visual_focus = int(visual.get("focusScore", 0))
        visual_state = visual.get("stateKey", "distracted")
        voice_score = int(voice.get("score", 0))
        quiz_score = int(quiz.get("score", 0))
        voice_risk = int(voice.get("risk", 0))
        quiz_risk = int(quiz.get("risk", 0))
        abnormal_signals = self._abnormal_signals(visual, voice, quiz)

        if not visual.get("cameraReady") and not voice.get("running") and not quiz.get("count", 0):
            return {
                "stateKey": "waiting",
                "stateLabel": STATE_LABELS["waiting"],
                "focusScore": 0,
                "confidence": 0,
                "probabilities": {key: 0 for key in ["focused", "distracted", "confused", "anxious", "cheating"]},
                "evidence": ["等待摄像头、语音或答题行为数据"],
                "weights": {"vision": 0.56, "voice": 0.0, "quiz": 0.0},
                "modelPredictions": {},
                "fusionMode": "waiting",
                "abnormalSignals": [],
            }

        features = build_learning_features(visual, voice, quiz)
        pose_prediction = self.pose_model.predict(features)
        quiz_prediction = self.quiz_model.predict(features)
        fusion_prediction = self.fusion_model.predict(features)

        weights = {
            "vision": 0.56,
            "voice": 0.16 if voice_score else 0.0,
            "quiz": 0.28 if quiz_score else 0.0,
        }
        total_weight = sum(weights.values()) or 1
        focus = (
            visual_focus * weights["vision"]
            + voice_score * weights["voice"]
            + quiz_score * weights["quiz"]
        ) / total_weight

        phone_risk = 38 if any(signal.get("type") == "phone_like" for signal in abnormal_signals) else 0
        talking_risk = 34 if any(signal.get("type") == "talking" for signal in abnormal_signals) else 0
        offscreen_risk = 20 if any(signal.get("type") in ["off_screen", "away"] for signal in abnormal_signals) else 0
        pose_cnn_risk = 32 if any(signal.get("type") == "pose_cnn_cheating" for signal in abnormal_signals) else 0

        scores = {
            "focused": clamp(focus),
            "distracted": clamp((100 - visual_focus) * 0.65 + quiz_risk * 0.28),
            "confused": clamp(quiz_risk * 0.62 + (30 if visual_state == "confused" else 0)),
            "anxious": clamp(voice_risk * 0.68 + (26 if visual_state == "anxious" else 0)),
            "cheating": clamp(
                (45 if visual_state == "cheating" else 0)
                + (22 if visual_state == "distracted" and quiz.get("idleSeconds", 0) > 35 else 0)
                + phone_risk
                + talking_risk
                + offscreen_risk
                + pose_cnn_risk
            ),
        }

        if focus >= 72 and max(scores["confused"], scores["anxious"], scores["cheating"]) < 48:
            state_key = "focused"
        else:
            state_key = max(scores, key=scores.get)

        probabilities = self._normalize(scores)
        evidence = self._evidence(visual, voice, quiz, state_key)
        fusion_mode = "rule"
        confidence = int(round(max(probabilities.values())))

        if fusion_prediction and fusion_prediction.get("label") in STATE_LABELS:
            model_scores = normalize_state_scores(fusion_prediction.get("probabilities", {}))
            if model_scores:
                probabilities = model_scores
            state_key = fusion_prediction["label"]
            confidence = int(round(float(fusion_prediction.get("confidence", confidence))))
            evidence.insert(0, f"训练式融合模型输出：{STATE_LABELS[state_key]}（{confidence}%）")
            fusion_mode = "trained"

        danger_abnormal = any(signal.get("level") == "danger" for signal in abnormal_signals)
        if danger_abnormal and scores["cheating"] >= 50 and state_key != "cheating":
            state_key = "cheating"
            confidence = max(confidence, int(round(scores["cheating"])))
            probabilities["cheating"] = max(probabilities.get("cheating", 0), int(round(scores["cheating"])))
            evidence.insert(0, "疑似异常复核规则触发：低头看手机/交谈等线索优先提醒教师复核。")
            fusion_mode = f"{fusion_mode}+abnormal_review"

        for signal in abnormal_signals:
            if signal.get("level") == "danger" or state_key == "cheating":
                text = signal.get("text")
                if text and text not in evidence:
                    evidence.append(text)

        return {
            "stateKey": state_key,
            "stateLabel": STATE_LABELS[state_key],
            "focusScore": int(round(focus)),
            "confidence": confidence,
            "probabilities": probabilities,
            "evidence": evidence,
            "weights": weights,
            "fusionMode": fusion_mode,
            "abnormalSignals": abnormal_signals,
            "modelPredictions": {
                "pose": pose_prediction,
                "poseCnn": visual.get("poseCnnModel"),
                "expressionCnnLstm": (visual.get("expressionModel") or {}).get("sequence"),
                "quiz": quiz_prediction,
                "fusion": fusion_prediction,
            },
        }

    def _normalize(self, scores):
        total = sum(max(value, 1) for value in scores.values())
        return {key: int(round(max(value, 1) / total * 100)) for key, value in scores.items()}

    def _evidence(self, visual, voice, quiz, state_key):
        evidence = []
        evidence.extend(visual.get("evidence", [])[:2])
        if voice.get("running") and voice.get("risk", 0) > 45:
            evidence.append(f"语音状态{voice.get('label')}，波动风险较高")
        if quiz.get("count", 0) > 0 and quiz.get("risk", 0) > 45:
            evidence.append(f"答题行为{quiz.get('label')}，正确率/耗时异常")
        if state_key == "focused" and not evidence:
            evidence.append("视觉、语音、答题行为整体稳定")
        return evidence[:4] or ["当前证据较弱，建议继续观察"]

    def _abnormal_signals(self, visual, voice, quiz):
        signals = list(visual.get("abnormalSignals", []) or [])
        lstm = voice.get("lstm") or {}
        if voice.get("running") and lstm.get("label") == "talking" and lstm.get("confidence", 0) >= 55:
            signals.append(
                {
                    "type": "talking",
                    "level": "danger",
                    "text": f"语音 LSTM 检测到交谈事件（{lstm.get('confidence')}%），与他人交流存在疑似异常风险。",
                }
            )
        elif voice.get("running") and voice.get("activeRatio", 0) > 0.45 and voice.get("risk", 0) > 55:
            signals.append(
                {
                    "type": "voice_active",
                    "level": "warning",
                    "text": "麦克风检测到持续语音活动，建议确认是否在与他人交谈。",
                }
            )

        if quiz.get("count", 0) > 0 and quiz.get("avgResponse", 0) < 2.0:
            signals.append(
                {
                    "type": "fast_answer",
                    "level": "warning",
                    "text": "答题耗时异常偏短，建议结合题目难度复核。",
                }
            )
        return signals[:6]
