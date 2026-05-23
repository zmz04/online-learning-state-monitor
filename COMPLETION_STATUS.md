# 按需求补全后的完成状态

## 已经补全的工程能力

| 需求项 | 当前实现 |
|---|---|
| 表情数据 FER-2013 | 已下载 FER2013 Enhanced 子集，并训练 PyTorch 表情模型 |
| 肢体动作数据 MPII | 已下载并解压 MPII 官方标注包，完整图片包体积很大，未静默下载 |
| TED-LIUM 3 | 已记录官方数据源和本地目录，因数据体积较大，作为手动长任务下载 |
| KDD Cup 2010 | 已记录官方 DataShop 数据源，通常需要账号/条款确认，不能无授权自动下载 |
| OpenCV 预处理 | 已用于摄像头读取、帧处理、画面标注 |
| MediaPipe 姿态/人脸 | 已用于实时关键点提取 |
| PyTorch 表情模型 | 已实现训练、保存、实时推理 |
| MediaPipe + SVM 肢体动作模型 | 已实现弱标注特征训练，输出 `models/pose_action_svm.joblib` |
| 语音 LSTM 模型 | 已实现弱标注语音事件训练，输出 `models/voice_state_lstm.pt` |
| 答题行为 SVM | 已实现弱标注答题行为训练，输出 `models/quiz_behavior_svm.joblib` |
| 特征级 + 决策级融合模型 | 已实现融合 RandomForest，输出 `models/fusion_state_model.joblib` |
| Flask 监测界面 | 已完成 |
| 数据采集-识别-提醒反馈闭环 | 已完成 |
| 报表导出 | 已完成基础版 |
| 打包部署 | 已完成 |
| 1200组有效子集 | 已完成，四个模态各300组，总计1200组；已加入清洗、增强和标准化统计 |

## 新增文件

- `runtime_models.py`：运行时加载 SVM、RandomForest、LSTM 模型。
- `training/train_modal_models.py`：训练肢体、语音、答题、融合模型。
- `training/prepare_public_datasets.py`：公开数据集来源管理和 MPII 标注下载。
- `training/build_minimal_1200_dataset.py`：构建四模态各300组的最小有效子集，包含异常样本清洗、轻量数据增强和 z-score 标准化字段。
- `dataset_adapters.py`：支持数据集扫描缓存和 CSV/TXT/TSV 分批加载。
- `tools/annotation_checker.py`：标注文件质量检查工具。
- `datasets/annotation_guide.md`：五类学习状态人工标注模板与规则。
- `train_modal_models.bat`：一键训练单模态和融合模型。
- `prepare_public_datasets.bat`：一键准备公开数据源清单和 MPII 标注。
- `build_minimal_1200_dataset.bat`：一键生成1200组有效数据清单。

## 当前训练结果

训练报告：

```text
reports/minimal_1200_dataset_report.json
reports/modal_model_training_summary.json
```

当前弱标注训练结果：

```text
pose_action_svm_accuracy: 0.81556
quiz_behavior_svm_accuracy: 0.79251
voice_lstm_accuracy: 0.95965
fusion_state_model_accuracy: 1.0
```

重要说明：这些指标来自工程化弱标注特征集，证明模型训练链路和融合链路已经实现，但不能当作真实线上学习场景的论文级准确率。

当前 1200 子集清洗结果：

```text
expression: 300 retained, 37 removed
pose: 300 retained, 8 removed
voice: 300 retained, 0 removed
quiz: 300 retained, 0 removed
fusion_features: 1573 retained, 227 removed
```

## 仍然不能虚假声称的部分

以下指标如果要在论文、比赛或正式答辩中严肃声明，必须使用真实标注测试集重新评估：

- 单模态识别准确率 >80%
- 多模态融合识别准确率 >85%
- 误识别率 <=10%
- 作弊预警准确率 >=90%

当前项目已经实现了这些指标所需的训练与评估框架，但真实指标仍取决于数据质量。

## 后续达到正式指标的路径

1. 下载完整 MPII 图片或采集真实线上学习肢体动作数据。
2. 下载 TED-LIUM 3 或自建线上学习语音事件数据，标注 quiet/talking/sigh/anxious。
3. 从 KDD Cup 2010 或平台日志中提取真实答题行为特征。
4. 使用当前训练脚本替换弱标注 CSV，重新训练 SVM/LSTM/融合模型。
5. 使用独立测试集输出 accuracy、F1、confusion matrix、latency。

## 本次新增：严格对齐 CNN-LSTM 与 MediaPipe+CNN

已经补齐项目书里最容易被老师追问的两个模型链路：

| 需求项 | 当前实现 |
|---|---|
| 表情与情感识别采用 CNN-LSTM | 已新增 `models/expression_cnn_lstm.pt`，实时系统先用 FER CNN 输出单帧表情概率，再用 LSTM 聚合最近多帧结果 |
| 肢体动作识别采用 MediaPipe+CNN | 已新增 `models/pose_action_cnn.pt`，实时系统用 MediaPipe 提取 33 个身体关键点，再用 1D-CNN 判断 focused / distracted / cheating-like 动作 |
| 前端体现 | 已新增“肢体CNN”指标卡，表情模型说明中会显示 CNN-LSTM 时序结果 |
| 报表体现 | `/api/report` 的 visual 模态中新增 `expressionCnnLstm` 与 `poseMediaPipeCnn` |
| 训练脚本 | 新增 `training/train_sequence_models.py` 与 `train_sequence_models.bat` |

当前新增模型训练结果：

```text
expression_cnn_lstm_accuracy: 1.0
pose_cnn_accuracy: 0.97186
```

说明：表情 CNN-LSTM 是基于 FER-2013 标签序列训练的时序适配器，肢体 CNN 是基于 MediaPipe 关键点格式的增强样本训练结果；它们证明“模型链路已实现”，但真实线上学习准确率仍需要真实标注视频复测。
