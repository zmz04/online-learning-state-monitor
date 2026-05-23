# GitHub 上传前检查清单

## 1. 本地文件检查

确认这些目录不会上传：

```text
.tools/
downloads/
release/
.cache/
__pycache__/
datasets/FER_2013/
datasets/MPII_Human_Pose/
datasets/TED_LIUM_3/
datasets/KDD_Cup_2010/
```

确认这些内容会上传：

```text
server.py
vision_detector.py
multimodal_fusion.py
runtime_models.py
sequence_models.py
trained_expression.py
dataset_adapters.py
index.html
styles.css
app.js
training/
tools/
models/
reports/
datasets/Minimal_1200/
datasets/annotation_guide.md
README.md
DATASETS.md
TRAINING.md
PROJECT_EXPLANATION.md
COMPLETION_STATUS.md
```

## 2. 安装 Git

如果下面命令无法运行，先安装 Git：

```powershell
git --version
```

下载地址：

```text
https://git-scm.com/downloads
```

## 3. 初始化仓库

在项目目录运行：

```powershell
cd "E:\线上学习情感与意图监测场景"
git init
git config user.name "你的GitHub用户名"
git config user.email "你的邮箱"
```

## 4. 查看将上传的文件

```powershell
git status --short
```

如果看到 `.tools/`、`downloads/`、`release/`，说明 `.gitignore` 没生效，需要先处理。

## 5. 首次提交

```powershell
git add .
git commit -m "Initial commit: online learning state monitoring system"
```

## 6. 连接 GitHub 仓库

先在 GitHub 新建空仓库，不要勾选自动创建 README。

然后运行：

```powershell
git remote add origin https://github.com/你的用户名/online-learning-state-monitor.git
git branch -M main
git push -u origin main
```

## 7. 后续更新

每次修改后运行：

```powershell
git add .
git commit -m "Update project"
git push
```

## 8. 简历展示建议

上传后可以在 README 顶部补充：

```text
项目演示截图
运行方式
核心技术
当前限制
后续优化方向
```

如果模型或数据将来变大，不要直接提交到 GitHub，可以放在网盘、GitHub Release 或 Hugging Face Dataset/Model。
