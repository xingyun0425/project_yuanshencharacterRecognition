# 原神角色识别系统

这是一个面向 5 类原神角色的端到端图像识别项目，覆盖数据采集、数据清洗、模型训练、模型评估和图片/视频推理。项目使用 OpenCV DNN 进行人脸区域检测，使用 PyTorch CNN 完成角色分类，并在推理阶段支持多人场景、重复检测框去重和检测失败时的整图分类兜底。

当前仓库已包含训练好的模型权重 `character_best.pth`、最终权重 `character_final.pth`、评估图 `evaluation_report.png`、测试视频以及推理脚本，可直接运行识别流程；如果需要重新训练，也可以按数据管线重新生成 `selfpick/train` 和 `selfpick/validation` 数据集。

## 项目目标

识别以下 5 个角色类别：

| 类别编号 | 代码标签 | 中文名称 |
| --- | --- | --- |
| 0 | `nahita` / `nahida` | 纳西妲 |
| 1 | `xinhai` | 辛焱 |
| 2 | `zhongli` | 钟离 |
| 3 | `raiden_shogun` / `leidianjiangjun` | 雷电将军 |
| 4 | `venti` / `wendi` | 温迪 |

说明：部分脚本中的英文标签沿用了早期命名，例如 `nahita`、`xinhai`、`wendi`。训练、评估和推理时应以类别编号 `0-4` 的目录顺序为准。

## 功能特性

- 自动数据采集：`bug.py` 可从百度图片按角色关键词下载训练图片。
- 数据清洗与标准化：`pipeline.py` 和 `modify_data.py` 可基于 OpenCV DNN 人脸检测裁剪角色头像，并统一调整为 `240x320`。
- PyTorch 模型训练：`train_pytorch.py` 使用多层 CNN、BatchNorm、Dropout、数据增强、学习率调整和早停机制训练 5 分类模型。
- 模型评估可视化：`evaluate_model.py` 输出分类报告，并生成混淆矩阵和各类别准确率图表。
- 图片与视频推理：`recognizer.py` 支持批量图片识别和视频逐帧识别。
- 工程化推理处理：推理阶段包含 NMS 去重、置信度阈值过滤、多人识别和无人脸检测时的整图分类兜底。

## 技术路线

```text
数据采集
  -> 图片清洗与人脸裁剪
  -> 训练集/验证集划分
  -> CNN 模型训练
  -> 验证集评估与可视化
  -> 图片/视频推理应用
```

核心模块分工如下：

| 模块 | 文件 | 说明 |
| --- | --- | --- |
| 数据采集 | `bug.py` | 下载 5 类角色图片，保存到训练目录 |
| 数据处理 | `pipeline.py`、`modify_data.py` | 检测、裁剪、缩放人脸区域 |
| 数据划分 | `split_genshin_data.py` | 将数据按 8:2 划分为训练集和验证集 |
| 模型训练 | `train_pytorch.py` | 训练 CNN 分类模型并保存权重 |
| 模型评估 | `evaluate_model.py` | 输出准确率、分类报告和评估图 |
| 模型推理 | `recognizer.py` | 对图片文件夹或视频进行角色识别 |
| 视频检测 | `video_detector.py` | 视频检测相关扩展脚本 |
| 数据可视化 | `visualize_data.py` | 数据集可视化辅助脚本 |

## 模型结构

项目中的 `CharacterCNN` 是一个自定义卷积神经网络，输入为 RGB 图像，推理前统一缩放到 `320x240`。模型结构包含：

- 4 个卷积特征提取块，每个块由 `Conv2d -> BatchNorm -> ReLU -> Conv2d -> BatchNorm -> ReLU -> MaxPool -> Dropout` 组成。
- 3 层全连接分类器，包含 BatchNorm、ReLU 和 Dropout。
- 最后一层输出 5 个类别的 logits。

训练时使用的数据增强包括随机旋转、水平翻转、亮度和对比度扰动。验证和推理阶段只保留尺寸调整、Tensor 转换和归一化，以保持输入分布稳定。

## 项目结构

```text
project_yuanshencharacterRecognition/
├── README.md                         # 项目说明
├── 项目端到端流程说明.md              # 项目流程与实现细节说明
├── 原神识别-使用指南.txt              # 原始使用指南
├── requirements.txt                  # Python 依赖
├── bug.py                            # 网络图片采集脚本
├── pipeline.py                       # 数据处理流水线
├── modify_data.py                    # 图片人脸裁剪与标准化脚本
├── split_genshin_data.py             # 训练集/验证集划分脚本
├── train_pytorch.py                  # PyTorch 训练脚本
├── evaluate_model.py                 # 模型评估脚本
├── recognizer.py                     # 图片/视频推理脚本
├── video_detector.py                 # 视频检测扩展脚本
├── visualize_data.py                 # 数据可视化脚本
├── character_best.pth                # 当前最佳模型权重
├── character_final.pth               # 最终训练权重
├── evaluation_report.png             # 模型评估结果图
├── images/                           # 批量图片推理输入目录
├── output_images/                    # 批量图片推理输出目录
├── test.mp4, test2.mp4, test3.mp4    # 测试视频
└── models/models/face_detector/      # OpenCV DNN 人脸检测模型
```

重新采集或训练后，还会生成以下数据目录：

```text
selfpick/
├── train/
│   ├── 0/
│   ├── 1/
│   ├── 2/
│   ├── 3/
│   └── 4/
└── validation/
    ├── 0/
    ├── 1/
    ├── 2/
    ├── 3/
    └── 4/
```

## 环境准备

建议使用 Python 3.9 及以上版本。先安装基础依赖：

```bash
pip install -r requirements.txt
```

当前训练与推理脚本依赖 PyTorch 和 torchvision，如果本地环境尚未安装，需要额外安装：

```bash
pip install torch torchvision
```

项目中的训练脚本当前强制使用 CPU：

```python
device = torch.device('cpu')
```

这是因为脚本注释中记录了 RTX 5060 的 `sm_120` 架构暂未被当时的 PyTorch 官方版本支持。若你的 PyTorch 版本已经支持本机 GPU，可自行将设备选择逻辑改为 `cuda`。

## 快速运行推理

仓库中已经包含 `character_best.pth`，可直接运行推理。

### 批量图片识别

将待识别图片放入 `images/` 目录，然后运行：

```bash
python recognizer.py
```

如果存在 `images/` 目录，脚本会自动调用批量图片模式，并将标注后的结果保存到 `output_images/`。

### 视频识别

如果没有 `images/` 目录，`recognizer.py` 会进入视频识别逻辑，默认读取：

```python
cv2.VideoCapture('test.mp4')
```

如需使用摄像头，可在 `recognizer.py` 中切换为：

```python
cv2.VideoCapture(0)
```

运行后按空格键退出视频窗口。

## 重新训练流程

### 1. 采集数据

运行：

```bash
python bug.py
```

脚本会按 5 个角色的关键词下载图片，并保存到 `selfpick/train/0` 至 `selfpick/train/4`。下载结果质量会直接影响最终识别效果，建议训练前手动删除明显无关、模糊、重复或非角色主体图片。

### 2. 划分训练集和验证集

如果图片已经位于 `selfpick/train/`，运行：

```bash
python split_genshin_data.py
```

脚本会按约 `80% : 20%` 将每类图片移动到 `selfpick/train/` 和 `selfpick/validation/`。

如果原始图片位于 `data/0` 至 `data/4`，可以使用 `pipeline.py` 自动进行人脸检测、裁剪和数据划分：

```bash
python pipeline.py
```

### 3. 训练模型

```bash
python train_pytorch.py
```

训练输出：

- `character_best.pth`：验证集准确率最高的模型权重。
- `character_final.pth`：训练结束时的最终权重。

主要训练配置：

| 参数 | 当前设置 |
| --- | --- |
| 输入尺寸 | `320x240` |
| batch size | `32` |
| 优化器 | Adam |
| learning rate | `0.001` |
| 最大 epoch | `50` |
| early stopping patience | `5` |
| 运行设备 | CPU |

### 4. 评估模型

```bash
python evaluate_model.py
```

脚本会读取 `selfpick/validation` 和 `character_best.pth`，输出分类报告，并生成：

```text
evaluation_report.png
```

当前项目记录的评估结果约为 `70.10%` 总体准确率，正确分类 `1097/1565`。其中纳西妲类别表现最好，钟离、温迪等外观相近类别更容易混淆。重新采集数据或重新划分验证集后，实际结果会有所变化。

## 评估结果示例

![模型评估报告](evaluation_report.png)

评估图包含两部分：

- 混淆矩阵：用于观察哪些角色之间更容易被误判。
- 各类别准确率柱状图：用于比较不同角色的识别效果。

从当前结果看，绿色特征明显的纳西妲识别效果较好；钟离、温迪等服装色调和画面特征接近的类别更容易混淆。后续优化应优先补充弱类别数据，并提高数据质量。

## 推理流程细节

`recognizer.py` 的核心流程为：

```text
读取图片/视频帧
  -> OpenCV DNN 检测人脸
  -> NMS 去除重复检测框
  -> 裁剪检测区域
  -> PyTorch CNN 分类
  -> 按置信度输出角色名称或 unknown character
  -> 绘制检测框与识别结果
```

当人脸检测失败时，脚本会截取图像中央区域进行整图分类，避免系统没有任何输出。这种兜底方式的准确率通常低于人脸裁剪后的分类结果，但能提升实际使用时的鲁棒性。

## 常见问题

### 训练时报找不到 `selfpick/train`

需要先运行 `bug.py`、`split_genshin_data.py` 或 `pipeline.py` 生成数据集目录。仓库中的模型权重可以直接用于推理，但重新训练需要本地数据集。

### `recognizer.py` 报找不到模型文件

确认根目录下存在：

```text
character_best.pth
```

如果你刚重新训练过，也可以检查训练脚本是否成功保存了该文件。

### 人脸检测失败或检测框不准确

确认 OpenCV DNN 模型文件存在：

```text
models/models/face_detector/opencv_face_detector_uint8.pb
models/models/face_detector/opencv_face_detector.pbtxt
```

对于动漫角色图片，通用人脸检测器并不总是稳定。可以通过提升图片清晰度、使用更接近训练集风格的图像、调整置信度阈值等方式改善效果。

### 准确率不稳定

可能原因包括数据质量差、类别样本不均衡、训练集和验证集分布不同、角色外观相近等。优先建议：

- 每类补充更多清晰、正脸、主体明确的图片。
- 删除搜索结果中的无关图片。
- 对弱类别单独增加样本。
- 尝试使用 ResNet、MobileNet 等预训练模型做迁移学习。

## 后续改进方向

- 将 `CharacterCNN` 独立为公共模型模块，避免训练、评估、推理脚本中重复定义。
- 更新 `requirements.txt`，补充 `torch`、`torchvision` 等实际依赖。
- 使用更适合动漫角色的检测器或直接训练角色检测模型。
- 引入迁移学习，提高小数据集上的泛化能力。
- 增加命令行参数，支持选择输入视频、摄像头、图片目录、置信度阈值和输出目录。
- 修正历史英文标签命名，使数据目录、训练标签和展示名称保持一致。

## 项目总结

本项目实现了一个完整的深度学习识别系统：从原始图片收集、数据处理、CNN 训练，到模型评估和实际图片/视频识别均有对应脚本。虽然当前模型仍受数据质量和动漫人脸检测稳定性的限制，但项目已经具备端到端机器学习项目的基本工程闭环，适合作为课程拓展、模型训练实践和计算机视觉入门项目展示。
