# PyTorch 训练说明

这个项目现在提供一条 PyTorch 迁移学习训练线。它能训练两类模型：

- 表情分类模型：例如 FER-2013 的 angry、happy、sad、neutral 等类别。
- 五类学习状态模型：focused、distracted、confused、anxious、cheating，更贴近项目截图里的目标。

## 先跑通训练环境

双击：

```text
train_smoke_test.bat
```

它会安装 PyTorch，并自动生成一小批自检图片来跑 2 轮训练。这个结果只说明训练代码能运行，不代表真实准确率。

## 训练五类学习状态

建议目录：

```text
datasets/
  Learning_State_5Class/
    train/
      focused/
      distracted/
      confused/
      anxious/
      cheating/
    val/
      focused/
      distracted/
      confused/
      anxious/
      cheating/
```

每个文件夹放对应类别的图片，图片可以是摄像头截图、视频抽帧或裁剪后的人脸/上半身画面。放好后双击：

```text
train_state_model.bat
```

训练输出：

```text
models/learning_state_model.pt
reports/learning_state_training_report.json
```

## 训练 FER 表情模型

FER-2013 常见目录：

```text
datasets/
  FER_2013/
    train/
      angry/
      disgust/
      fear/
      happy/
      neutral/
      sad/
      surprise/
    test/
      angry/
      disgust/
      fear/
      happy/
      neutral/
      sad/
      surprise/
```

放好后双击：

```text
train_expression.bat
```

训练输出：

```text
models/fer_expression_model.pt
reports/fer_expression_training_report.json
```

## 新手建议

不要一开始追求“大模型”。对这个课题更实际的做法是：

1. 先用 `mobilenet_v3_small` 跑通迁移学习。
2. 每类至少准备 300 张可用样本，先达到截图里“不少于 1200 组有效数据”的底线。
3. 看 `reports/*training_report.json` 里的验证集准确率和混淆矩阵。
4. 如果五类学习状态容易混淆，先把标签标准改清楚，再继续加数据。

`cheating` 建议在答辩和报告里叫“疑似异常”或“需教师复核”，不要表述成系统可以直接判定作弊。

## 训练 CNN-LSTM 表情时序模型与 MediaPipe+CNN 肢体模型

为了和项目书里的“表情与情感识别采用 CNN-LSTM、肢体动作识别采用 MediaPipe+CNN”对齐，项目新增了一键训练脚本：

```text
train_sequence_models.bat
```

它会训练并输出：

```text
models/expression_cnn_lstm.pt
models/pose_action_cnn.pt
reports/sequence_model_training_summary.json
```

当前实现方式：

1. 表情：先用已有 FER-2013 CNN 表情模型输出每帧 7 类表情概率，再用 LSTM 聚合最近多帧概率，形成 CNN-LSTM 时序判断。
2. 肢体：先用 MediaPipe 提取 33 个身体关键点，再把归一化关键点送入 1D-CNN，输出 focused / distracted / cheating-like 动作判断。
3. 实时系统会把这两个模型结果写入 `/api/status`：`expressionModel.sequence` 和 `poseCnnModel`。

注意：这两个新增模型已经让工程链路对齐项目书，但目前仍属于课程/演示级适配器。要把准确率写成正式论文级指标，还需要用真实线上学习视频进行人工标注并重新评估。
