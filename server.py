import os
import sys
import base64

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from multimodal_fusion import MultiModalFusionEngine, QuizBehaviorAnalyzer, VoiceAnalyzer
from vision_detector import BrowserFrameAnalyzer, LearningStateDetector


app = Flask(__name__, static_folder=".", static_url_path="")
detector = LearningStateDetector()
browser_analyzer = BrowserFrameAnalyzer()
voice_analyzer = VoiceAnalyzer()
quiz_analyzer = QuizBehaviorAnalyzer()
student_quiz_analyzers = {}
fusion_engine = MultiModalFusionEngine()


@app.get("/")
def index():
    return send_from_directory(".", "index.html")


@app.get("/health")
def health():
    return jsonify({"ok": True})


@app.post("/api/start")
def start_camera():
    data = request.get_json(silent=True) or {}
    camera_index = int(data.get("cameraIndex", 0))
    browser_analyzer.stop()
    detector.start(camera_index)
    return jsonify({"ok": True, "cameraIndex": camera_index})


@app.post("/api/stop")
def stop_camera():
    detector.stop()
    return jsonify({"ok": True})


@app.post("/api/audio/start")
def start_audio():
    ok = voice_analyzer.start()
    return jsonify({"ok": ok, "voice": voice_analyzer.get_status()})


@app.post("/api/audio/stop")
def stop_audio():
    voice_analyzer.stop()
    return jsonify({"ok": True, "voice": voice_analyzer.get_status()})


@app.post("/api/quiz/event")
def quiz_event():
    data = request.get_json(silent=True) or {}
    correct = bool(data.get("correct", True))
    response_time = data.get("responseTime")
    if response_time is not None:
        response_time = float(response_time)
    return jsonify({"ok": True, "quiz": quiz_analyzer.add_event(correct=correct, response_time=response_time)})


@app.post("/api/quiz/simulate")
def quiz_simulate():
    return jsonify({"ok": True, "quiz": quiz_analyzer.simulate()})


@app.post("/api/quiz/reset")
def quiz_reset():
    quiz_analyzer.reset()
    return jsonify({"ok": True, "quiz": quiz_analyzer.get_status()})


@app.post("/api/platform/event")
def platform_event():
    data = request.get_json(silent=True) or {}
    student_id = normalize_student_id(data)
    analyzer = get_student_quiz_analyzer(student_id)
    correct = parse_correct(data)
    response_time = data.get("responseTime", data.get("response_time"))
    if response_time is not None:
        response_time = float(response_time)
    quiz_status = analyzer.add_event(correct=correct, response_time=response_time)

    if student_id in {"default", "local"}:
        quiz_analyzer.add_event(correct=correct, response_time=response_time)

    return jsonify(
        {
            "ok": True,
            "studentId": student_id,
            "quiz": quiz_status,
            "acceptedFields": ["studentId", "problemId", "correct", "responseTime", "timestamp"],
        }
    )


@app.post("/api/platform/events/batch")
def platform_events_batch():
    data = request.get_json(silent=True) or {}
    events = data.get("events", [])
    accepted = []
    for event in events:
        student_id = normalize_student_id(event)
        analyzer = get_student_quiz_analyzer(student_id)
        correct = parse_correct(event)
        response_time = event.get("responseTime", event.get("response_time"))
        if response_time is not None:
            response_time = float(response_time)
        analyzer.add_event(correct=correct, response_time=response_time)
        accepted.append(student_id)
    return jsonify({"ok": True, "accepted": len(accepted), "studentIds": sorted(set(accepted))})


@app.get("/api/students/status")
def students_status():
    visual = detector.get_status()
    voice = voice_analyzer.get_status()
    students = []
    for student_id, analyzer in sorted(student_quiz_analyzers.items()):
        quiz = analyzer.get_status()
        fusion = fusion_engine.fuse(visual, voice, quiz)
        students.append(
            {
                "studentId": student_id,
                "stateKey": fusion.get("stateKey"),
                "stateLabel": fusion.get("stateLabel"),
                "focusScore": fusion.get("focusScore"),
                "confidence": fusion.get("confidence"),
                "quiz": quiz,
                "evidence": fusion.get("evidence", []),
                "abnormalSignals": fusion.get("abnormalSignals", []),
                "visualSource": "shared_single_camera_or_browser_session",
            }
        )
    return jsonify(
        {
            "ok": True,
            "count": len(students),
            "note": "当前接口支持多学生答题行为与状态汇总；多路摄像头/多浏览器视频会话仍需在部署时按 studentId 分配视频源。",
            "students": students,
        }
    )


@app.post("/api/browser/start")
def start_browser_camera():
    browser_analyzer.start_browser()
    return jsonify({"ok": True})


@app.post("/api/browser/stop")
def stop_browser_camera():
    browser_analyzer.stop()
    return jsonify({"ok": True})


@app.post("/api/analyze_frame")
def analyze_browser_frame():
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    if not image_data:
        return jsonify({"ok": False, "error": "missing image"}), 400

    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    try:
        raw = base64.b64decode(image_data)
        frame_array = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
        status_payload = browser_analyzer.analyze_frame(frame)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    status_payload["ok"] = True
    return jsonify(status_payload)


@app.get("/api/browser/status")
def browser_status():
    return jsonify(browser_analyzer.get_status())


@app.get("/api/status")
def status():
    return jsonify(build_multimodal_status())


@app.get("/api/report")
def report():
    return jsonify(build_multimodal_status())


@app.get("/video_feed")
def video_feed():
    def generate():
        while True:
            frame = detector.get_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


def normalize_student_id(data):
    value = data.get("studentId", data.get("student_id", data.get("userId", data.get("user_id", "default"))))
    value = str(value or "default").strip()
    return value[:64] or "default"


def get_student_quiz_analyzer(student_id):
    if student_id not in student_quiz_analyzers:
        student_quiz_analyzers[student_id] = QuizBehaviorAnalyzer()
    return student_quiz_analyzers[student_id]


def parse_correct(data):
    if "correct" in data:
        value = data.get("correct")
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "correct", "right"}
        return bool(value)
    if "score" in data and "maxScore" in data:
        try:
            return float(data.get("score", 0)) >= float(data.get("maxScore", 1)) * 0.6
        except Exception:
            return True
    if "isCorrect" in data:
        return bool(data.get("isCorrect"))
    return True


def build_multimodal_status():
    visual = detector.get_status()
    voice = voice_analyzer.get_status()
    quiz = quiz_analyzer.get_status()
    fusion = fusion_engine.fuse(visual, voice, quiz)
    payload = dict(visual)
    payload["visualStateKey"] = visual.get("stateKey")
    payload["visualStateLabel"] = visual.get("stateLabel")
    payload["stateKey"] = fusion["stateKey"]
    payload["stateLabel"] = fusion["stateLabel"]
    payload["focusScore"] = fusion["focusScore"]
    payload["confidence"] = fusion["confidence"]
    payload["probabilities"] = fusion["probabilities"]
    payload["evidence"] = fusion["evidence"]
    payload["fusion"] = fusion
    payload["abnormalSignals"] = fusion.get("abnormalSignals", [])
    payload["modalities"] = {
        "vision": {
            "label": visual.get("stateLabel", "等待"),
            "score": visual.get("focusScore", 0),
            "ready": visual.get("cameraReady", False),
            "note": "摄像头人脸/姿态关键点",
        },
        "voice": voice,
        "quiz": quiz,
    }
    payload["summary"] = summary_for_state(fusion["stateKey"])
    payload["feedback"] = feedback_for_status(fusion["stateKey"], voice, quiz, fusion.get("abnormalSignals", []))
    payload["alerts"] = build_alerts(payload, fusion)
    payload["report"] = build_report(payload, visual, voice, quiz, fusion)
    return payload


def summary_for_state(state_key):
    return {
        "waiting": "等待摄像头、语音或答题行为数据。",
        "focused": "多模态融合结果稳定，学生处于较认真学习状态。",
        "distracted": "视觉或答题行为显示注意力下降，建议轻提醒。",
        "confused": "答题行为或表情线索显示理解受阻，建议推送提示。",
        "anxious": "语音或表情波动较明显，建议降低压力并观察。",
        "cheating": "出现疑似异常组合行为，建议教师复核。",
    }.get(state_key, "正在融合多模态状态。")


def feedback_for_status(state_key, voice, quiz, abnormal_signals=None):
    abnormal_signals = abnormal_signals or []
    if state_key == "focused":
        return "保持当前学习节奏，可继续推送拓展练习。"
    if state_key == "waiting":
        return "请启动摄像头、语音或导入答题行为数据。"
    if state_key == "confused":
        return "建议推送知识点提示、错题讲解或例题。"
    if state_key == "anxious":
        return "建议暂停强提醒，使用舒缓提示并降低倒计时压力。"
    if state_key == "cheating":
        if any(signal.get("type") == "phone_like" for signal in abnormal_signals):
            return "检测到低头且手部靠近面部，疑似查看手机/资料。建议温和提醒学生回到屏幕，并由教师复核。"
        if any(signal.get("type") == "talking" for signal in abnormal_signals):
            return "检测到交谈语音事件，疑似与他人交流。建议提醒保持独立学习环境，并同步教师复核。"
        return "建议记录异常片段，由教师结合课堂规则复核。"
    if quiz.get("idleSeconds", 0) > 45:
        return "建议提醒学生回到当前题目，避免打断式强干预。"
    if voice.get("risk", 0) > 55:
        return "建议提醒学生保持安静学习环境。"
    return "建议轻量提醒学生专注当前学习任务。"


def build_alerts(payload, fusion):
    alerts = list(payload.get("alerts", []) or [])
    state_key = fusion.get("stateKey")
    if state_key in {"waiting", "focused"}:
        return alerts

    alert = {
        "time": payload.get("timeText"),
        "type": "danger" if state_key == "cheating" else "warning",
        "title": fusion.get("stateLabel", payload.get("stateLabel")),
        "message": payload.get("feedback"),
        "evidence": fusion.get("evidence", [])[:5],
        "abnormalSignals": fusion.get("abnormalSignals", []),
    }
    return [alert] + alerts[:8]


def build_report(payload, visual, voice, quiz, fusion):
    abnormal_signals = fusion.get("abnormalSignals", [])
    return {
        "generatedAt": payload.get("timeText"),
        "state": {
            "key": fusion.get("stateKey"),
            "label": fusion.get("stateLabel"),
            "focusScore": fusion.get("focusScore"),
            "confidence": fusion.get("confidence"),
            "fusionMode": fusion.get("fusionMode"),
        },
        "teacherReminder": payload.get("feedback"),
        "studentReminder": student_reminder_for_state(fusion.get("stateKey"), abnormal_signals),
        "evidence": fusion.get("evidence", []),
        "abnormalReview": {
            "needed": bool(abnormal_signals) or fusion.get("stateKey") == "cheating",
            "signals": abnormal_signals,
            "policy": "系统只做疑似异常提醒，不直接判定作弊；最终由教师结合课堂规则复核。",
        },
        "modalities": {
            "visual": {
                "state": visual.get("stateLabel"),
                "focusScore": visual.get("focusScore"),
                "abnormalSignals": visual.get("abnormalSignals", []),
                "expressionCnnLstm": (visual.get("expressionModel") or {}).get("sequence"),
                "poseMediaPipeCnn": visual.get("poseCnnModel"),
            },
            "voice": voice,
            "quiz": quiz,
        },
    }


def student_reminder_for_state(state_key, abnormal_signals):
    if state_key == "cheating":
        if any(signal.get("type") == "phone_like" for signal in abnormal_signals):
            return "请将注意力回到屏幕，避免查看手机或屏外资料。"
        if any(signal.get("type") == "talking" for signal in abnormal_signals):
            return "请保持独立、安静的学习环境，避免与他人交谈。"
        return "请规范线上学习行为，保持摄像头画面稳定。"
    if state_key == "distracted":
        return "请回到当前学习任务，保持视线在屏幕区域。"
    if state_key == "confused":
        return "可以查看提示、例题或向老师请求帮助。"
    if state_key == "anxious":
        return "请放慢节奏，先完成当前小步骤。"
    return "保持当前学习节奏。"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
