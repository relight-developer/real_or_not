# 使用指南

本文档提供详细的使用说明，帮助您快速上手AI图像鉴别系统。

## 目录

1. [环境配置](#环境配置)
2. [数据准备](#数据准备)
3. [模型训练](#模型训练)
4. [模型测试](#模型测试)
5. [Web应用使用](#web应用使用)
6. [常见问题](#常见问题)

## 环境配置

### 1. 安装依赖

```bash
# 克隆或下载项目后，进入项目目录
cd real_or_not

# 创建虚拟环境（推荐）
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 验证安装

```bash
# 检查PyTorch是否安装成功
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## 数据准备

### 方法1: 手动创建目录结构

```bash
# 运行数据准备脚本
python setup_data.py --action create

# 然后手动将图片放入对应目录：
# data/train/real/    - 训练集真实图片
# data/train/fake/    - 训练集AI生成图片
# data/val/real/      - 验证集真实图片
# data/val/fake/      - 验证集AI生成图片
# data/test/real/     - 测试集真实图片
# data/test/fake/     - 测试集AI生成图片
```

### 方法2: 自动组织数据集

如果您已经有两个目录分别存放真实图片和AI生成图片：

```bash
python setup_data.py --action organize --source_real /path/to/real/images --source_fake /path/to/fake/images --train_ratio 0.7 --val_ratio 0.15 --test_ratio 0.15
```

### 查看数据集信息

```bash
python setup_data.py --action info
```

### 推荐数据集

- **真实人脸**: CelebA, CelebA-HQ, FFHQ
- **AI生成人脸**: StyleGAN2生成的图片, ProGAN生成的图片
- **公开数据集**: 
  - [FaceForensics++](https://github.com/ondyari/FaceForensics)
  - [100K Faces](https://generated.photos/)

## 模型训练

### 基础CNN模型训练

```bash
# 使用ResNet-18训练
python train.py --model cnn --backbone resnet18 --epochs 50 --batch_size 32 --lr 0.001

# 使用ResNet-50训练（更强但更慢）
python train.py --model cnn --backbone resnet50 --epochs 50 --batch_size 16 --lr 0.001
```

### FFT增强模型训练（推荐）

```bash
# 使用concat融合方法
python train.py --model fft_enhanced --backbone resnet18 --fusion_method concat --epochs 50 --batch_size 32 --lr 0.001

# 使用attention融合方法（可能效果更好）
python train.py --model fft_enhanced --backbone resnet18 --fusion_method attention --epochs 50 --batch_size 32 --lr 0.001
```

### 训练参数说明

- `--model`: 模型类型 (`cnn` 或 `fft_enhanced`)
- `--backbone`: 骨干网络 (`resnet18`, `resnet34`, `resnet50`)
- `--fusion_method`: FFT模型融合方法 (`concat`, `add`, `attention`)
- `--epochs`: 训练轮数
- `--batch_size`: 批次大小（根据显存调整）
- `--lr`: 学习率
- `--optimizer`: 优化器 (`adam` 或 `sgd`)
- `--scheduler`: 学习率调度器 (`plateau`, `cosine`, `none`)

### 监控训练过程

训练过程中会自动保存：
- 最佳模型: `models/saved_models/best_*.pth`
- 检查点: `models/saved_models/checkpoint_epoch_*.pth`
- 训练历史: `results/training_history_*.json`
- 训练曲线: `results/training_curves_*.png`

## 模型测试

### 在测试集上评估

```bash
python test.py --model_path models/saved_models/best_cnn_resnet18.pth --plot --analyze_errors
```

### 自定义测试目录

```bash
python test.py --model_path models/saved_models/best_cnn_resnet18.pth --test_dir /path/to/test/images --plot
```

### 测试输出

测试会生成：
- 评估指标: `results/test_results.json`
- 混淆矩阵: `results/confusion_matrix.png`
- ROC曲线: `results/roc_curve.png`
- 错误分类分析（如果启用）

## 单张图片预测

### 预测单张图片

```bash
python predict.py --model_path models/saved_models/best_cnn_resnet18.pth --image /path/to/image.jpg
```

### 批量预测

```bash
python predict.py --model_path models/saved_models/best_cnn_resnet18.pth --image_dir /path/to/images/ --output results/predictions.json
```

## Web应用使用

### 启动Web服务

```bash
cd web_app
python app.py
```

### 访问界面

在浏览器中打开: `http://localhost:5000`

### 功能说明

1. **上传图片**: 点击上传区域或拖拽图片
2. **开始鉴别**: 点击"开始鉴别"按钮
3. **查看结果**: 显示预测类别、置信度和概率分布

### 修改模型路径

在 `web_app/app.py` 中修改默认模型路径：

```python
default_model_path = '../models/saved_models/best_cnn_resnet18.pth'
```

## 常见问题

### 1. CUDA内存不足

**错误**: `RuntimeError: CUDA out of memory`

**解决方案**:
- 减小 `batch_size`
- 使用更小的模型（如 `resnet18` 而不是 `resnet50`）
- 减小图片尺寸

```bash
python train.py --batch_size 16  # 或更小
```

### 2. 数据集太小

**建议**:
- 至少需要每类1000张图片
- 使用数据增强
- 使用预训练模型
- 考虑使用公开数据集

### 3. 模型过拟合

**症状**: 训练准确率高，验证准确率低

**解决方案**:
- 增加训练数据
- 使用更强的数据增强
- 增加Dropout比例
- 降低模型复杂度
- 使用早停（Early Stopping）

### 4. 训练速度慢

**优化方法**:
- 使用GPU训练
- 增大 `batch_size`（如果内存允许）
- 增加 `num_workers`
- 使用更小的模型
- 减小图片尺寸

### 5. Web应用无法访问

**检查项**:
- 防火墙设置
- 端口是否被占用
- 模型文件路径是否正确
- 依赖是否完整安装

## 进阶使用

### 1. 自定义数据增强

编辑 `utils/data_loader.py` 中的 `train_transform`。

### 2. 调整模型架构

编辑 `models/cnn_model.py` 或 `models/fft_enhanced_model.py`。

### 3. 使用TensorBoard监控

```bash
pip install tensorboard

# 在训练脚本中添加TensorBoard日志
# 然后运行:
tensorboard --logdir=logs
```

### 4. 模型集成

训练多个模型并集成预测结果以提高准确率。

## 项目结构参考

```
real_or_not/
├── data/                      # 数据集
├── models/                    # 模型定义
│   ├── cnn_model.py
│   ├── fft_enhanced_model.py
│   └── saved_models/         # 保存的模型权重
├── utils/                     # 工具函数
│   ├── data_loader.py
│   ├── fft_preprocessing.py
│   └── evaluation.py
├── web_app/                   # Web应用
│   ├── app.py
│   └── templates/
├── train.py                   # 训练脚本
├── test.py                    # 测试脚本
├── predict.py                 # 预测脚本
├── setup_data.py              # 数据准备脚本
└── requirements.txt           # 依赖列表
```

## 获取帮助

如遇到其他问题，请：
1. 查看代码注释
2. 检查错误日志
3. 参考PyTorch官方文档
4. 在项目Issues中提问

## 引用

如果本项目对您的研究有帮助，请考虑引用：

```
@misc{ai-image-detector,
  title={AI Generated Image Detection System},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/yourusername/real_or_not}}
}
```
