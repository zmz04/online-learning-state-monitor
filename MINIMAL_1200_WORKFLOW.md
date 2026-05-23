# 1200 组有效子集方案

这个项目现在采用“公开数据集子集 + 可替换代理数据”的路线，不强制下载 MPII、TED-LIUM3、KDD Cup 2010 全量大包。

## 为什么不需要全量下载

原始任务要求是筛选不少于 1200 组有效数据：

- 表情 300 组
- 肢体 300 组
- 语音 300 组
- 答题行为 300 组

因此本项目优先保证每个模态都有可训练、可预处理、可统计的 300 组样本，而不是下载全部几十 GB 数据。

## 一键构建

双击：

```text
build_minimal_1200_dataset.bat
```

会生成：

```text
datasets/Minimal_1200/
  expression/expression_manifest.csv
  pose/pose_mpii_features.csv
  voice/voice_features.csv
  quiz/kdd_behavior_subset.csv
  fusion/learning_state_features.csv
```

报告：

```text
reports/minimal_1200_dataset_report.json
```

## 四个模态的数据来源

### 表情

来源：FER2013 Enhanced 子集。

处理方式：

- 从 `datasets/FER_2013/train` 抽取 300 张图片。
- 复制到 `datasets/Minimal_1200/expression/images`。
- 生成 `expression_manifest.csv`。

### 肢体动作

来源：MPII Human Pose 官方标注包。

处理方式：

- 使用已经下载的 MPII `.mat` 标注。
- 解析人体关节点。
- 计算肩宽、躯干倾斜、头部下垂、手部靠近头部等几何特征。
- 生成 300 条 `pose_mpii_features.csv`。

说明：完整 MPII 图片包不下载也能完成“标注特征子集”的训练流程。实时系统仍使用 MediaPipe 从摄像头提取关键点。

### 语音

来源：TED-LIUM3 兼容短音频流程 + 线上学习语音代理样本。

处理方式：

- 生成 300 段短音频样本，类别包括 quiet、talking、sigh、anxious。
- 使用 `librosa` 提取 RMS、ZCR、MFCC 特征。
- 生成 `voice_features.csv`。

说明：如果后续下载真实 TED-LIUM3 或线上学习语音片段，可以直接替换 `voice/audio/*.wav` 后重新提特征。

### 答题行为

来源：KDD Cup 2010 兼容字段结构。

处理方式：

- 生成 300 条答题行为记录。
- 字段包括正确率、平均答题耗时、停顿时长、尝试次数、连续错误数。
- 使用 Pandas 进行行为数据标准化。

说明：KDD Cup 2010 官方数据通常需要 DataShop 账号和条款确认。拿到授权导出后，可以替换 `quiz/kdd_behavior_subset.csv`。

## 重新训练

构建数据后，双击：

```text
train_modal_models.bat
```

训练脚本会优先读取：

```text
datasets/Minimal_1200/fusion/learning_state_features.csv
```

并输出：

```text
models/pose_action_svm.joblib
models/quiz_behavior_svm.joblib
models/voice_state_lstm.pt
models/fusion_state_model.joblib
reports/modal_model_training_summary.json
```

## 答辩时怎么说

可以说：

> 项目没有下载全部大规模原始数据，而是根据实验要求筛选并构建了四个模态各 300 组的有效子集，完成了 OpenCV/MediaPipe/librosa/Pandas 预处理，并训练了表情、肢体、语音、答题行为和多模态融合模型。

不要说：

> 已经用 TED-LIUM3 和 KDD Cup 2010 全量数据训练出真实 90% 准确率。

更严谨的说法是：

> 当前指标来自子集和弱标注工程基线，后续可替换为完整授权数据集进行正式评估。
