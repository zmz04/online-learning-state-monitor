# 线上学习情感与意图监测系统

这是一个面向线上学习场景的多模态状态监测原型系统。项目通过摄像头、麦克风和答题行为数据，辅助判断学生的学习状态，并在前端展示提醒、证据和报表。

系统当前支持五类状态：

- 认真学习
- 开小差
- 困惑
- 焦虑
- 疑似异常/需教师复核

> 说明：本项目用于课程实验、开放性创新实验和简历展示。“焦虑”“困惑”“疑似异常”是基于表情、姿态、语音和答题行为的辅助线索，不等同医学心理诊断，也不能直接作为作弊判定证据。

## 功能亮点

- 使用 Flask 提供 Web 页面、REST API 和实时视频流。
- 使用 OpenCV 读取摄像头画面并绘制检测结果。
- 使用 MediaPipe 提取人脸、头部、身体姿态和手部关键点。
- 使用 PyTorch 表情模型、CNN-LSTM 表情时序模型、MediaPipe+CNN 肢体动作模型参与辅助判断。
- 使用 sounddevice、librosa 风格特征和 LSTM 思路分析语音事件。
- 使用 scikit-learn SVM 分析答题正确率、答题耗时、停顿时间等行为。
- 支持多模态融合，输出状态、置信度、证据、提醒和学习状态报表。
- 保留多学生平台行为接口，支持按 `studentId` 接收答题事件。
- 提供 1200 组弱标注实验数据、数据清洗、数据增强、缓存加载和标注质检工具。

## 技术栈

| 模块 | 技术 |
|---|---|
| 后端服务 | Python, Flask |
| 实时视觉 | OpenCV, MediaPipe |
| 模型训练/推理 | PyTorch, torchvision |
| 行为建模 | scikit-learn, joblib |
| 数据处理 | Pandas, NumPy, SciPy |
| 语音特征 | sounddevice, librosa, soundfile |
| 前端页面 | HTML, CSS, JavaScript |

## 项目结构

```text
.
├─ server.py                         # Flask 后端与 API
├─ vision_detector.py                # 摄像头、关键点和视觉状态检测
├─ multimodal_fusion.py              # 语音、答题行为和多模态融合
├─ runtime_models.py                 # sklearn/PyTorch 运行时模型适配
├─ sequence_models.py                # 表情时序、姿态 CNN、语音 LSTM 运行时
├─ trained_expression.py             # FER 表情模型推理
├─ dataset_adapters.py               # 数据集扫描、缓存和分批加载
├─ index.html                        # 前端页面
├─ styles.css                        # 前端样式
├─ app.js                            # 前端交互和图表
├─ training/                         # 数据构建与训练脚本
├─ tools/                            # 标注质检工具
├─ datasets/
│  ├─ Minimal_1200/                  # 1200 组弱标注演示数据
│  └─ annotation_guide.md            # 标注规范
├─ models/                           # 小型训练模型
├─ reports/                          # 训练和数据处理报告
├─ DATASETS.md                       # 数据集说明
├─ TRAINING.md                       # 训练说明
├─ PROJECT_EXPLANATION.md            # 项目讲解
└─ run.bat                           # Windows 一键启动
```

## 快速运行

Windows 下双击：

```text
run.bat
```

脚本会自动准备项目内置 Python 环境并安装基础依赖。启动后浏览器会打开：

```text
http://127.0.0.1:5000
```

如果需要启用 PyTorch 相关模型，先运行：

```text
install_torch_cpu.bat
```

然后重新运行：

```text
run.bat
```

## 手动运行

如果已经安装 Python 3.10，可以使用下面的方式运行：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-training.txt
python server.py
```

访问：

```text
http://127.0.0.1:5000
```

## 常用脚本

| 脚本 | 作用 |
|---|---|
| `run.bat` | 启动系统 |
| `stop_server.bat` | 停止占用 5000 端口的服务 |
| `test_camera.bat` | 探测本机摄像头编号 |
| `install_torch_cpu.bat` | 安装 PyTorch CPU 版本 |
| `build_minimal_1200_dataset.bat` | 重新构建 1200 组弱标注数据 |
| `train_modal_models.bat` | 训练语音、答题、姿态、融合模型 |
| `train_sequence_models.bat` | 训练 CNN-LSTM/姿态 CNN 等模型 |
| `prepare_datasets.bat` | 扫描数据集并生成 manifest |
| `make_release_lite.bat` | 生成轻量发布包 |
| `make_release_full.bat` | 生成包含 Python 环境的完整发布包 |

## API 示例

启动摄像头：

```http
POST /api/start
```

获取当前状态：

```http
GET /api/status
```

获取实时视频流：

```http
GET /video_feed
```

提交单个学生答题行为：

```http
POST /api/platform/event
Content-Type: application/json

{
  "studentId": "S001",
  "problemId": "P003",
  "correct": false,
  "responseTime": 28.5,
  "timestamp": "2026-05-14T10:00:00+08:00"
}
```

查看多学生状态：

```http
GET /api/students/status
```

## 数据集说明

项目当前不强制下载完整 MPII、TED-LIUM 3 或 KDD Cup 2010。为了让工程链路可以运行，仓库保留了 `datasets/Minimal_1200` 中的弱标注演示数据：

- 表情：300 组
- 肢体动作：300 组
- 语音：300 组
- 答题行为：300 组

这些数据用于演示数据清洗、增强、标准化、训练和推理流程。详细说明见：

```text
DATASETS.md
```

## 当前限制

- 当前 1200 组数据是弱标注/代理数据，不能声称等同完整公开数据集训练结果。
- 当前模型和规则更适合原型演示，真实准确率需要依赖真实线上学习场景数据重新评估。
- 本机 Python 摄像头模式默认读取运行服务这台电脑的摄像头。
- 多学生接口目前主要支持多学生答题行为汇总，多路视频会话仍需继续扩展。
- 疑似异常只作为教师复核线索，不直接判定作弊。

## 上传 GitHub 时的文件说明

已通过 `.gitignore` 排除不适合上传的内容：

- `.tools/`：本地 Python 环境，体积很大。
- `downloads/`：下载缓存和数据压缩包。
- `release/`：打包产物，可重新生成。
- `.cache/`、`__pycache__/`：运行缓存。
- 原始公开数据集目录：只保留 `datasets/Minimal_1200` 和标注说明。

推荐上传：

- 核心代码
- 训练脚本
- 小型模型
- 1200 组弱标注演示数据
- 项目文档
- 训练和数据处理报告

## 简历表述建议

可以写成：

```text
线上学习情感与意图监测系统 | Python / Flask / OpenCV / MediaPipe / PyTorch

- 设计并实现面向线上学习场景的多模态状态监测原型，融合摄像头、语音和答题行为数据。
- 使用 OpenCV + MediaPipe 提取人脸、头部姿态、身体姿态和手部关键点，实现实时可视化检测。
- 基于 PyTorch 搭建表情 CNN-LSTM、姿态 CNN 和语音 LSTM 训练/推理链路，结合 SVM 与融合模型输出五类学习状态。
- 设计提醒反馈和教师复核报表，支持疑似手机查看、交谈、离屏等异常线索展示。
```
