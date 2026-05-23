# 数据集适配说明

本项目当前 **不下载完整 MPII、TED-LIUM 3 或 KDD Cup 2010**。工程演示使用 `datasets/Minimal_1200` 中的 1200 组弱标注多模态子集，目标是把“数据采集-预处理-训练-推理-反馈报表”链路跑通，并保留后续替换真实数据的入口。

## 当前使用的数据

| 模态 | 本地路径 | 样本数 | 数据来源/生成方式 | 当前用途 |
|---|---:|---:|---|---|
| 表情 | `datasets/Minimal_1200/expression/expression_manifest.csv` | 300 | FER-2013 Enhanced 子集，清洗后复制/增强 | 表情 CNN 与 CNN-LSTM 时序适配 |
| 肢体动作 | `datasets/Minimal_1200/pose/pose_mpii_features.csv` | 300 | MPII 官方标注包中提取关键点几何特征，不需要完整图片包 | MediaPipe+CNN/SVM 肢体动作训练 |
| 语音 | `datasets/Minimal_1200/voice/voice_features.csv` | 300 | TED-LIUM 兼容字段 + 在线学习代理音频生成 | LSTM 语音事件识别链路验证 |
| 答题行为 | `datasets/Minimal_1200/quiz/kdd_behavior_subset.csv` | 300 | KDD Cup 兼容字段的弱标注行为数据 | SVM 答题行为分析与平台接口演示 |
| 融合特征 | `datasets/Minimal_1200/fusion/learning_state_features.csv` | 约 1800 | 由弱标注分布生成的五类学习状态特征 | 多模态融合模型训练 |

总计四个核心模态不少于 1200 组有效数据，满足实验演示所需的“每类模态 300 组”底线。

## 数据清洗

`training/build_minimal_1200_dataset.py` 已加入清洗逻辑：

- 表情：去除不可读取图片、重复 hash 图片、近似空白图片、尺寸过小图片。
- 肢体：去除关键点数量不足、肩宽/躯干长度异常、几何特征非数值或超范围样本。
- 语音：去除时长异常、RMS/ZCR 非数值或超范围样本。
- 答题行为：去除正确率、平均耗时、空闲时间、尝试次数等字段越界样本。
- 融合特征：检查视觉、语音、答题行为核心数值范围，去除异常行。

清洗统计输出在：

```text
reports/minimal_1200_cleaning_summary.json
reports/minimal_1200_expression_stats.json
reports/minimal_1200_pose_stats.json
reports/minimal_1200_voice_stats.json
reports/minimal_1200_quiz_stats.json
reports/minimal_1200_fusion_stats.json
```

## 数据增强

为了在不下载完整数据集的前提下提高弱标注子集的可用性，当前脚本加入了轻量增强：

- 表情：随机水平翻转、轻微高斯噪声，统一保存为 48x48 RGB PNG。
- 肢体：关键点几何特征轻微 jitter、水平翻转等价增强，并尽量平衡 focused / distracted / cheating-like 标签。
- 语音：噪声注入、时间平移、音量增益，统一 16kHz mono。
- 答题行为：按稳定、停滞、受阻、疑似异常四类行为分布生成带抖动样本。
- 融合特征：对部分数值特征注入轻微噪声，避免模型只记住固定规则边界。

## 标准化处理

所有数值型 manifest 都会保留原始可解释字段，并额外生成 `*_z` 标准化字段：

```text
标准化值 = (原始值 - 均值) / 标准差
```

这样做的好处是：

- 原始字段方便展示、调试和写报告。
- 标准化字段方便后续 SVM、LSTM、小型神经网络训练。
- 训练脚本可以逐步从原始弱标注特征切换到真实标准化特征。

## 数据适配器

`dataset_adapters.py` 已支持：

- 扫描 `datasets` 下的公开数据集目录。
- 识别 `FER_2013`、`MPII_Human_Pose`、`TED_LIUM_3`、`KDD_Cup_2010`、`Minimal_1200`。
- 对 CSV/TXT/TSV 使用分批读取，避免大文件一次性加载。
- 将扫描结果缓存到 `.cache/dataset_adapters`，重复运行更快。

运行：

```text
.tools\python310\python.exe dataset_adapters.py --batch-size 5000
```

输出：

```text
reports/dataset_manifest.json
```

## 标注流程

后续如果采集真实线上学习视频或平台日志，应按下面文档标注：

```text
datasets/annotation_guide.md
```

质检工具：

```text
.tools\python310\python.exe tools\annotation_checker.py --path datasets\annotations
```

输出：

```text
reports/annotation_quality_report.json
```

## 多学生同时监测

当前状态：

- 本机 Python 摄像头模式仍然是单摄像头输入，适合单人演示。
- 后端已新增多学生答题行为接口，可按 `studentId` 汇总多个学生的平台行为状态。
- `/api/students/status` 会返回多学生状态列表，但视觉源目前仍标记为 `shared_single_camera_or_browser_session`。

新增接口：

```text
POST /api/platform/event
POST /api/platform/events/batch
GET  /api/students/status
```

示例：

```json
{
  "studentId": "S001",
  "problemId": "P003",
  "correct": false,
  "responseTime": 28.5,
  "timestamp": "2026-05-14T10:00:00+08:00"
}
```

后续要做到真正多学生视频监测，需要每个学生浏览器会话上传自己的摄像头帧，并在后端按 `studentId/sessionId` 维护独立的 `BrowserFrameAnalyzer`。

## 学习平台接口

当前页面按钮仍保留“答对/答错/模拟一题”，用于课堂演示。真实平台可以通过 `/api/platform/event` 或 `/api/platform/events/batch` 推送答题行为，字段兼容：

- `studentId` / `student_id`
- `problemId`
- `correct` / `isCorrect`
- `score` + `maxScore`
- `responseTime` / `response_time`
- `timestamp`

这已经比纯模拟更进一步，但还没有对接具体平台的鉴权、课程 ID、题目难度、班级名单和数据库持久化。正式部署时建议增加：

- API Token 或 OAuth 鉴权。
- 课程、班级、学生、题目四类主键。
- 原始行为日志落库。
- 离线报表按课程/班级聚合。

## 仍需诚实说明的限制

- 当前 1200 组是弱标注和代理数据，不能声称等同完整 FER/MPII/TED/KDD 训练。
- 当前准确率主要证明训练链路和融合链路可运行，不等于真实线上学习场景的最终准确率。
- “疑似异常/作弊预警”只做复核提醒，最终判断应由教师结合课堂规则完成。
