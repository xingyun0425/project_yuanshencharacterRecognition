# 字符识别项目 - 完整重新训练指南

## 📋 项目概述

这是一个基于 CNN 的字符识别系统，支持5个字符的分类识别。

**当前问题：** 识别效果不好 → 原因是训练数据缺失

---

## 🚀 快速开始（4个步骤）

### 步骤1️⃣ 下载训练数据

编辑 `bug.py` 运行爬虫下载图像：

```bash
python bug.py
```

按照提示输入：
- **keyword**: 输入字符名称（如：`nahida`, `xinhai`, `zhongli` 等）
- **download sum**: 每个类别下载的图像数（推荐 **200-500** 张）
- **file name**: 保存文件夹名称（如：`0`, `1`, `2` 等）

```
keyword: nahida
download sum: 300
file name: 0
```

**重复此步骤5次**，为每个字符类别下载图像：
- `0`: nahida
- `1`: xinhai
- `2`: zhongli
- `3`: leidianjiangjun
- `4`: wendi

> ✅ **提示**: 每个类别下载 300-500 张效果最好，总共 1500-2500 张图像

---

### 步骤2️⃣ 数据处理与提取

运行数据处理脚本，自动：
- 检测人脸
- 裁剪人脸区域
- 分割为训练/验证集

```bash
python pipeline.py
```

输出示例：
```
✓ 文件夹结构初始化完成
处理类别 nahida (300 张图像)...
  已提取 256 张人脸...
✓ 成功提取 256 张人脸到 ./selfpick/train/0

...

数据统计：
==================================================
  train/0: 204 张
  train/1: 198 张
  train/2: 207 张
  train/3: 195 张
  train/4: 201 张
  train 总计: 1005 张
  validation/0: 52 张
  validation/1: 50 张
  validation/2: 53 张
  validation/3: 50 张
  validation/4: 51 张
  validation 总计: 256 张

✓ 数据处理完成！
```

---

### 步骤3️⃣ 训练模型

```bash
python train.py
```

该脚本会：
- 使用改进的深度卷积网络（增加了 BatchNormalization 和 Dropout）
- 使用数据增强（旋转、缩放、翻转等）
- 自动早停和学习率调整
- 训练50个epoch（通常在10-20个epoch后收敛）
- 生成 `training_history.png` 显示训练曲线
- 保存模型为 `character.h5` 和 `pb/model.pb`

**训练时间**：根据 GPU 而定（有 GPU 通常 5-15 分钟）

---

### 步骤4️⃣ 测试识别

```bash
python recognizer.py
```

该脚本会在视频中检测字符并进行识别。

---

## 📊 改进点总结

### ✅ 相比原始版本的改进

| 项目 | 原始版本 | 改进版本 |
|-----|--------|--------|
| **数据** | 训练集为空 | 新的爬虫+数据处理管道 |
| **模型深度** | 5层卷积 | 8层卷积（更深） |
| **批标准化** | ❌ | ✅ BatchNormalization |
| **正则化** | ❌ | ✅ Dropout (0.25-0.5) |
| **数据增强** | ❌ | ✅ 旋转、缩放、翻转 |
| **优化器** | Adam (固定LR) | Adam + 动态学习率调整 |
| **早停** | ❌ | ✅ EarlyStopping |
| **训练轮次** | 16 | 50 (有早停) |
| **路径兼容性** | Windows only | ✅ macOS/Linux/Windows |

---

## 🔍 故障排查

### ❌ 问题：爬虫下载失败

**原因**：Baidu 反爬虫机制变化

**解决**：
1. 检查网络连接
2. 增加 `time.sleep()` 延迟
3. 考虑使用其他数据源（Bing、Google 等）

### ❌ 问题：人脸检测失败

**原因**：
- 人脸检测模型路径错误
- 图像质量差

**解决**：
```bash
# 检查模型文件是否存在
ls -la ./models/models/face_detector/
```

### ❌ 问题：训练精度仍然不高

**可能原因 & 解决**：
1. **数据不足** → 增加下载数量到 500-1000 张/类
2. **数据质量差** → 手动清理有噪音的图像
3. **类别差异小** → 使用更有区别的字符
4. **模型欠拟合** → 增加 epochs（目前设为50）

---

## 📁 文件结构说明

```
project_characterRecognition/
├── bug.py              # 爬虫脚本（已改进）
├── pipeline.py         # 数据处理脚本（新建）
├── train.py            # 训练脚本（改进版）
├── recognizer.py       # 识别脚本
├── data/               # 爬虫下载的原始图像
│   ├── 0/
│   ├── 1/
│   └── ...
└── selfpick/
    ├── train/          # 训练集（处理后）
    │   ├── 0/
    │   ├── 1/
    │   └── ...
    └── validation/     # 验证集（处理后）
        ├── 0/
        ├── 1/
        └── ...
```

---

## 💡 高级优化建议

### 1. 数据增强进阶

在 `train.py` 中修改 `ImageDataGenerator`：
```python
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,      # 增加旋转角度
    width_shift_range=0.3,  # 增加位移范围
    height_shift_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,     # 添加垂直翻转
    zoom_range=0.3,         # 增加缩放范围
    shear_range=0.2,        # 添加剪切变换
    fill_mode='nearest'
)
```

### 2. 使用预训练模型迁移学习

```python
# 使用 MobileNetV2 作为基础
from tensorflow.keras.applications import MobileNetV2
base_model = MobileNetV2(input_shape=(320, 240, 3), include_top=False)
base_model.trainable = False
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(5, activation='softmax')
])
```

### 3. 交叉验证

使用 k-fold 交叉验证评估模型泛化能力。

---

## 📞 常见命令速查

```bash
# 清理旧的训练数据
rm -rf ./selfpick/train/* ./selfpick/validation/*

# 查看训练进度
tail -f training.log

# 测试单张图像
python test_single_image.py image.png

# 查看模型结构
python -c "from tensorflow.keras.models import load_model; load_model('./character.h5').summary()"
```

---

## ✨ 预期结果

执行完整流程后，你应该能得到：

✅ **训练集**：1000+ 张处理后的人脸图像
✅ **验证精度**：80-95%（取决于数据质量）
✅ **模型文件**：`character.h5` (推理用) 和 `pb/model.pb` (部署用)
✅ **训练曲线**：`training_history.png` (显示收敛情况)

---

祝你训练成功！🎉
