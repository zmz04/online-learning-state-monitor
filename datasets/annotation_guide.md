# 线上学习状态多模态标注指南

本项目当前使用 `datasets/Minimal_1200` 弱标注子集完成工程演示。后续如果要提升真实准确率，需要采集或整理真实线上学习片段，并按本指南进行人工标注。

## 1. 总体原则

- 系统输出的是“学习状态线索”和“疑似异常复核”，不是医学心理诊断，也不是直接判定作弊。
- 每条样本至少由 2 名标注者独立标注；冲突样本由第 3 名标注者复核。
- 标注时只看当前证据，不根据学生身份、成绩、性别等无关信息做推断。
- 对“想作弊/疑似异常”只标记可观察行为，例如低头看手机、频繁看屏外、与他人交谈、长时间离开镜头。

## 2. 五类学习状态定义

| 标签 | 中文含义 | 可观察依据 |
|---|---|---|
| `focused` | 认真学习 | 面部朝向屏幕，姿态稳定，答题节奏正常，语音环境安静 |
| `distracted` | 开小差 | 长时间看向屏外、身体偏离、无答题行为或注意力下降 |
| `confused` | 困惑 | 皱眉、停顿、答题错误增多、耗时变长，可能伴随求助语音 |
| `anxious` | 焦虑 | 表情紧张、频繁小动作、语音波动大、答题节奏异常 |
| `cheating` | 疑似异常复核 | 低头看手机/资料、与他人交谈、离开镜头、异常快答等，需要教师复核 |

## 3. 推荐 CSV 标注模板

### 3.1 视觉/表情样本

```csv
sample_id,file_path,label,start_time,end_time,face_visible,annotator,quality,note
expr_0001,frames/student01_0001.jpg,focused,12.0,13.0,1,A,good,
```

### 3.2 肢体动作样本

```csv
sample_id,file_path,label,start_time,end_time,pose_visible,head_down,hand_near_face,off_screen,annotator,quality,note
pose_0001,frames/student01_0020.jpg,cheating,20.0,21.0,1,1,1,0,A,good,疑似低头看手机
```

### 3.3 语音样本

```csv
sample_id,file_path,label,start_time,end_time,voice_event,annotator,quality,note
voice_0001,audio/student01_003.wav,cheating,33.0,35.0,talking,A,good,疑似与他人交谈
```

### 3.4 答题行为样本

```csv
sample_id,student_id,problem_id,label,correct_rate,avg_response_time,idle_seconds,attempt_count,annotator,quality,note
quiz_0001,S001,P0003,confused,0.35,28.5,12,2,A,good,连续错误且耗时长
```

### 3.5 多模态融合样本

```csv
sample_id,student_id,label,visual_sample_id,voice_sample_id,quiz_sample_id,annotator,quality,note
fusion_0001,S001,focused,expr_0001,voice_0001,quiz_0001,A,good,
```

## 4. 质量等级

| quality | 含义 |
|---|---|
| `good` | 画面/语音/行为数据清晰，可直接训练 |
| `usable` | 有轻微遮挡、噪声或缺失，但主要信息可用 |
| `bad` | 画面严重模糊、音频不可听、字段缺失，不建议进入训练集 |

## 5. 质检要求

- `sample_id` 不能重复。
- `label` 必须属于 `focused/distracted/confused/anxious/cheating`。
- `quality=bad` 的样本默认不进入训练集。
- 文件路径存在时必须可访问。
- 同一学生连续视频切片要避免训练集和验证集泄漏，建议按学生或课程场次划分。
- `cheating` 类必须在 `note` 中写明可观察原因，例如“低头且手靠近面部”“检测到交谈”“长时间离开镜头”。

## 6. 运行质检工具

```text
.tools\python310\python.exe tools\annotation_checker.py --path datasets\annotations
```

输出：

```text
reports/annotation_quality_report.json
```
