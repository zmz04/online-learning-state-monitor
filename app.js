const STATE_META = {
  waiting: { label: "等待检测", className: "muted", color: "#68747b" },
  focused: { label: "认真学习", className: "focus", color: "#1f8a8a" },
  distracted: { label: "开小差", className: "distracted", color: "#d88924" },
  confused: { label: "困惑", className: "confused", color: "#2d74da" },
  anxious: { label: "焦虑", className: "anxious", color: "#d88924" },
  cheating: { label: "疑似异常", className: "cheating", color: "#d94b45" }
};

const ORDER = ["focused", "distracted", "confused", "anxious", "cheating"];

const el = {
  cameraState: document.getElementById("camera-state"),
  cameraIndex: document.getElementById("camera-index"),
  startCamera: document.getElementById("start-camera"),
  stopCamera: document.getElementById("stop-camera"),
  startAudio: document.getElementById("start-audio"),
  stopAudio: document.getElementById("stop-audio"),
  audioNote: document.getElementById("audio-note"),
  quizCorrect: document.getElementById("quiz-correct"),
  quizWrong: document.getElementById("quiz-wrong"),
  quizSimulate: document.getElementById("quiz-simulate"),
  quizReset: document.getElementById("quiz-reset"),
  exportReport: document.getElementById("export-report"),
  clearAlerts: document.getElementById("clear-alerts"),
  statusLabel: document.getElementById("status-label"),
  statusSummary: document.getElementById("status-summary"),
  statusDetail: document.getElementById("status-detail"),
  focusScore: document.getElementById("focus-score"),
  focusScoreMini: document.getElementById("focus-score-mini"),
  confidenceMini: document.getElementById("confidence-mini"),
  ringProgress: document.getElementById("ring-progress"),
  sampleTime: document.getElementById("sample-time"),
  levelText: document.getElementById("level-text"),
  evidenceList: document.getElementById("evidence-list"),
  abnormalStatus: document.getElementById("abnormal-status"),
  abnormalNote: document.getElementById("abnormal-note"),
  abnormalList: document.getElementById("abnormal-list"),
  intentBars: document.getElementById("intent-bars"),
  alertFeed: document.getElementById("alert-feed"),
  rawJson: document.getElementById("raw-json"),
  chart: document.getElementById("trend-chart"),
  toast: document.getElementById("toast"),
  videoFeed: document.getElementById("video-feed"),
  cameraMessage: document.getElementById("camera-message")
};

const metricEls = {
  face: {
    value: document.getElementById("face-value"),
    meter: document.getElementById("face-meter"),
    note: document.getElementById("face-note")
  },
  head: {
    value: document.getElementById("head-value"),
    meter: document.getElementById("head-meter"),
    note: document.getElementById("head-note")
  },
  pose: {
    value: document.getElementById("pose-value"),
    meter: document.getElementById("pose-meter"),
    note: document.getElementById("pose-note")
  },
  poseCnn: {
    value: document.getElementById("pose-cnn-value"),
    meter: document.getElementById("pose-cnn-meter"),
    note: document.getElementById("pose-cnn-note")
  },
  motion: {
    value: document.getElementById("motion-value"),
    meter: document.getElementById("motion-meter"),
    note: document.getElementById("motion-note")
  },
  expression: {
    value: document.getElementById("expression-value"),
    meter: document.getElementById("expression-meter"),
    note: document.getElementById("expression-note")
  },
  voice: {
    value: document.getElementById("voice-value"),
    meter: document.getElementById("voice-meter"),
    note: document.getElementById("voice-note")
  },
  quiz: {
    value: document.getElementById("quiz-value"),
    meter: document.getElementById("quiz-meter"),
    note: document.getElementById("quiz-note")
  },
  fusion: {
    value: document.getElementById("fusion-value"),
    meter: document.getElementById("fusion-meter"),
    note: document.getElementById("fusion-note")
  },
  dataset: {
    value: document.getElementById("dataset-value"),
    meter: document.getElementById("dataset-meter"),
    note: document.getElementById("dataset-note")
  }
};

let latestStatus = null;
let localAlertsHidden = false;
let statusTimer = null;

function showToast(message) {
  el.toast.textContent = message;
  el.toast.classList.add("show");
  window.setTimeout(() => el.toast.classList.remove("show"), 2400);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options
  });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return response.json();
}

async function startCamera() {
  localAlertsHidden = false;
  const cameraIndex = Number(el.cameraIndex.value || 0);
  await api("/api/start", {
    method: "POST",
    body: JSON.stringify({ cameraIndex })
  });
  el.videoFeed.src = `/video_feed?ts=${Date.now()}`;
  el.cameraMessage.textContent = "正在启动摄像头并生成关键点标注...";
  el.cameraMessage.classList.remove("hide");
  el.startCamera.textContent = "检测中";
  startStatusPolling();
  showToast("Python 摄像头检测已启动。");
}

async function stopCamera() {
  await api("/api/stop", { method: "POST" });
  el.startCamera.textContent = "启动真实检测";
  el.cameraMessage.textContent = "点击“启动真实检测”后显示标注画面";
  el.cameraMessage.classList.remove("hide");
  await refreshStatus();
  showToast("检测已停止。");
}

async function startAudio() {
  const result = await api("/api/audio/start", { method: "POST", body: "{}" });
  el.audioNote.textContent = result.ok ? "麦克风采集中，正在计算语音能量和波动。" : "麦克风启动失败，可继续用视觉和答题行为演示。";
  showToast(result.ok ? "语音采集已启动。" : "语音采集不可用。");
  await refreshStatus();
}

async function stopAudio() {
  await api("/api/audio/stop", { method: "POST", body: "{}" });
  el.audioNote.textContent = "语音采集已停止。";
  showToast("语音采集已停止。");
  await refreshStatus();
}

async function sendQuiz(correct) {
  const responseTime = Math.round((3 + Math.random() * 28) * 10) / 10;
  await api("/api/quiz/event", {
    method: "POST",
    body: JSON.stringify({ correct, responseTime })
  });
  showToast(correct ? "已记录答对事件。" : "已记录答错事件。");
  await refreshStatus();
}

async function simulateQuiz() {
  await api("/api/quiz/simulate", { method: "POST", body: "{}" });
  showToast("已模拟一条答题行为。");
  await refreshStatus();
}

async function resetQuiz() {
  await api("/api/quiz/reset", { method: "POST", body: "{}" });
  showToast("答题行为已重置。");
  await refreshStatus();
}

function startStatusPolling() {
  if (statusTimer) {
    window.clearInterval(statusTimer);
  }
  refreshStatus();
  statusTimer = window.setInterval(refreshStatus, 420);
}

async function refreshStatus() {
  try {
    latestStatus = await api("/api/status");
    renderStatus(latestStatus);
  } catch (error) {
    showToast("无法连接 Python 服务，请确认 run.bat 正在运行。");
  }
}

function renderStatus(status) {
  const meta = STATE_META[status.stateKey] || STATE_META.distracted;
  const focus = Number(status.focusScore || 0);

  el.cameraState.textContent = status.cameraReady ? "运行中" : "未启动";
  el.cameraState.className = `status-pill ${status.cameraReady ? "steady" : "muted"}`;
  el.statusLabel.textContent = status.stateLabel || "等待检测";
  el.statusLabel.className = `status-badge ${meta.className}`;
  el.statusSummary.textContent = status.summary || "等待检测。";
  el.statusDetail.textContent = status.feedback || "点击启动真实检测。";
  el.focusScore.textContent = String(focus);
  el.focusScoreMini.textContent = String(focus);
  el.confidenceMini.textContent = String(status.confidence || 0);
  el.sampleTime.textContent = status.timeText || "--:--:--";
  el.levelText.textContent = levelText(status.level);

  if (status.cameraReady) {
    el.cameraMessage.classList.add("hide");
  }

  const dash = 302 - (302 * focus) / 100;
  el.ringProgress.style.strokeDashoffset = String(dash);
  el.ringProgress.style.stroke = meta.color;

  renderMetrics(status.metrics || {});
  renderAuxModalities(status);
  renderEvidence(status.evidence || []);
  renderAbnormalReview(status);
  renderIntents(status.probabilities || {});
  renderAlerts(localAlertsHidden ? [] : status.alerts || []);
  renderChart(status.history || []);
  el.rawJson.textContent = JSON.stringify(status.raw || {}, null, 2);
}

function renderAuxModalities(status) {
  const modalities = status.modalities || {};
  const voice = modalities.voice || { label: "等待", score: 0, note: "等待麦克风启动。" };
  const quiz = modalities.quiz || { label: "等待", score: 0, note: "等待学习平台事件。", accuracy: 0, avgResponse: 0 };
  const fusion = status.fusion || { weights: { vision: 0.56, voice: 0, quiz: 0 }, confidence: status.confidence || 0 };
  const completed = [
    modalities.vision && modalities.vision.ready,
    voice.running,
    quiz.count > 0,
    true
  ].filter(Boolean).length;

  setMetric("voice", voice.label, voice.score || 0, `${voice.note} 能量 ${voice.energy || 0}，活跃比例 ${voice.activeRatio || 0}。`);
  setMetric("quiz", quiz.label, quiz.score || 0, `${quiz.note} 正确率 ${Math.round((quiz.accuracy || 0) * 100)}%，平均耗时 ${quiz.avgResponse || 0}s。`);
  setMetric("fusion", `${Math.round((fusion.confidence || 0))}%`, fusion.confidence || 0, `视觉 ${Math.round((fusion.weights.vision || 0) * 100)}%，语音 ${Math.round((fusion.weights.voice || 0) * 100)}%，答题 ${Math.round((fusion.weights.quiz || 0) * 100)}%。`);
  setMetric("dataset", `${completed}/4`, completed * 25, `已接入视觉、语音、答题行为和融合逻辑；公开数据集训练作为后续扩展。`);
}

function renderMetrics(metrics) {
  Object.keys(metricEls).forEach((key) => {
    const metric = metrics[key] || { score: 0, label: "等待", note: "等待数据。" };
    const target = metricEls[key];
    target.value.textContent = metric.label;
    target.note.textContent = metric.note;
    target.meter.style.width = `${metric.score}%`;
    target.meter.style.background = metricColor(metric.score);
  });
}

function setMetric(key, label, score, note) {
  const target = metricEls[key];
  if (!target) return;
  target.value.textContent = label;
  target.note.textContent = note;
  target.meter.style.width = `${Math.max(0, Math.min(100, score))}%`;
  target.meter.style.background = metricColor(score);
}

function renderEvidence(items) {
  el.evidenceList.innerHTML = "";
  const evidence = items.length ? items : ["暂无判断依据"];
  evidence.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    el.evidenceList.appendChild(li);
  });
}

function renderAbnormalReview(status) {
  const signals = status.abnormalSignals || (status.fusion && status.fusion.abnormalSignals) || [];
  const report = status.report || {};
  const review = report.abnormalReview || {};
  const needed = review.needed || status.stateKey === "cheating" || signals.length > 0;

  el.abnormalStatus.textContent = needed ? "需复核" : "暂无";
  el.abnormalStatus.className = `status-pill ${needed ? "risk" : "muted"}`;
  el.abnormalNote.textContent = needed
    ? (report.teacherReminder || status.feedback || "检测到疑似异常线索，建议教师结合课堂规则复核。")
    : "低头看手机、与他人交谈等线索会在这里提示教师复核。";

  el.abnormalList.innerHTML = "";
  const items = signals.length
    ? signals.map((signal) => signal.text || String(signal))
    : ["暂无低头看手机、离屏或交谈等疑似异常线索。"];
  items.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    el.abnormalList.appendChild(li);
  });
}

function renderIntents(probabilities) {
  el.intentBars.innerHTML = "";
  ORDER.forEach((key) => {
    const meta = STATE_META[key];
    const value = probabilities[key] || 0;
    const row = document.createElement("div");
    row.className = "intent-row";
    row.innerHTML = `
      <span>${meta.label}</span>
      <div class="intent-track"><span style="width:${value}%; background:${meta.color}"></span></div>
      <strong>${value}%</strong>
    `;
    el.intentBars.appendChild(row);
  });
}

function renderAlerts(alerts) {
  if (!alerts.length) {
    el.alertFeed.innerHTML = `
      <div class="alert-item">
        <strong>暂无提醒</strong>
        <p>检测到异常学习状态后，这里会显示教师端反馈。</p>
      </div>
    `;
    return;
  }

  el.alertFeed.innerHTML = alerts
    .map((alert) => `
      <div class="alert-item ${alert.type === "danger" ? "danger" : "warning"}">
        <strong>${alert.time} · ${alert.title}</strong>
        <p>${alert.message}</p>
        <p>${(alert.evidence || []).join("；")}</p>
      </div>
    `)
    .join("");
}

function renderChart(history) {
  const canvas = el.chart;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const pad = 34;
  const points = history.slice(-40);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#f6f8f8";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "#dce4e7";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#68747b";
  ctx.font = "22px Microsoft YaHei, Arial";

  [25, 50, 75].forEach((level) => {
    const y = height - pad - ((height - pad * 2) * level) / 100;
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(width - pad, y);
    ctx.stroke();
    ctx.fillText(String(level), 8, y + 7);
  });

  if (!points.length) return;
  const step = points.length === 1 ? 0 : (width - pad * 2) / (points.length - 1);
  const coords = points.map((point, index) => ({
    x: pad + index * step,
    y: height - pad - ((height - pad * 2) * point.focus) / 100,
    color: (STATE_META[point.state] || STATE_META.distracted).color
  }));

  ctx.strokeStyle = "#1f8a8a";
  ctx.lineWidth = 4;
  ctx.beginPath();
  coords.forEach((point, index) => {
    if (index === 0) ctx.moveTo(point.x, point.y);
    else ctx.lineTo(point.x, point.y);
  });
  ctx.stroke();

  coords.forEach((point) => {
    ctx.beginPath();
    ctx.fillStyle = point.color;
    ctx.arc(point.x, point.y, 6, 0, Math.PI * 2);
    ctx.fill();
  });
}

function exportReport() {
  if (!latestStatus) return;
  const blob = new Blob([JSON.stringify(latestStatus, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `真实学习状态报告-${latestStatus.timeText || "now"}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  showToast("报告已导出。");
}

function metricColor(score) {
  if (score >= 72) return "var(--teal)";
  if (score >= 48) return "var(--amber)";
  return "var(--red)";
}

function levelText(level) {
  if (level === "normal") return "正常";
  if (level === "warning") return "需关注";
  if (level === "danger") return "高风险";
  return "等待";
}

el.startCamera.addEventListener("click", () => startCamera().catch(() => showToast("启动失败，请查看命令行窗口提示。")));
el.stopCamera.addEventListener("click", () => stopCamera().catch(() => showToast("停止失败。")));
el.startAudio.addEventListener("click", () => startAudio().catch(() => showToast("语音启动失败。")));
el.stopAudio.addEventListener("click", () => stopAudio().catch(() => showToast("语音停止失败。")));
el.quizCorrect.addEventListener("click", () => sendQuiz(true).catch(() => showToast("答题事件发送失败。")));
el.quizWrong.addEventListener("click", () => sendQuiz(false).catch(() => showToast("答题事件发送失败。")));
el.quizSimulate.addEventListener("click", () => simulateQuiz().catch(() => showToast("模拟答题失败。")));
el.quizReset.addEventListener("click", () => resetQuiz().catch(() => showToast("重置失败。")));
el.exportReport.addEventListener("click", exportReport);
el.clearAlerts.addEventListener("click", () => {
  localAlertsHidden = true;
  renderAlerts([]);
});

refreshStatus();
startStatusPolling();
