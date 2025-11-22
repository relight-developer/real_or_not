# 快速参考卡片 🚀

## 常用命令速查

### 🔧 环境设置
```bash
# 安装依赖
pip install -r requirements.txt

# 检查环境
python quick_start.py
```

### 📦 数据准备
```bash
# 创建目录结构
python setup_data.py --action create

# 自动组织数据集
python setup_data.py --action organize --source_real /path/to/real --source_fake /path/to/fake

# 查看数据集信息
python setup_data.py --action info
```

### 🎓 模型训练

#### 基础CNN模型
```bash
python train.py --model cnn --backbone resnet18 --epochs 50 --batch_size 32
```

#### FFT增强模型（推荐）
```bash
python train.py --model fft_enhanced --backbone resnet18 --fusion_method attention --epochs 50 --batch_size 32
```

### 🧪 模型测试
```bash
python test.py --model_path models/saved_models/best_cnn_resnet18.pth --plot --analyze_errors
```

### 🔮 图片预测

#### 单张图片
```bash
python predict.py --model_path models/saved_models/best_cnn_resnet18.pth --image /path/to/image.jpg
```

#### 批量预测
```bash
python predict.py --model_path models/saved_models/best_cnn_resnet18.pth --image_dir /path/to/images/ --output results/predictions.json
```

### 🌐 启动Web应用
```bash
cd web_app
python app.py
# 访问: http://localhost:5000
```

## 📁 项目结构

```
real_or_not/
├── 📄 README.md              项目说明
├── 📄 USAGE.md               详细使用指南
├── 📄 PROJECT_SUMMARY.md     项目总结
├── 📄 requirements.txt       依赖列表
│
├── 🧠 models/                模型定义
│   ├── cnn_model.py         基础CNN
│   └── fft_enhanced_model.py FFT增强
│
├── 🛠️ utils/                 工具模块
│   ├── data_loader.py       数据加载
│   ├── fft_preprocessing.py FFT处理
│   └── evaluation.py        评估工具
│
├── 🌐 web_app/               Web应用
│   ├── app.py               Flask主程序
│   └── templates/           HTML模板
│
├── 🎯 train.py               训练脚本
├── 🧪 test.py                测试脚本
├── 🔮 predict.py             预测脚本
├── 📦 setup_data.py          数据准备
└── 🚀 quick_start.py         快速开始
```

## ⚙️ 关键参数

### 模型参数
- `--model`: `cnn` 或 `fft_enhanced`
- `--backbone`: `resnet18`, `resnet34`, `resnet50`
- `--fusion_method`: `concat`, `add`, `attention`

### 训练参数
- `--epochs`: 训练轮数（推荐50-100）
- `--batch_size`: 批次大小（根据显存调整）
- `--lr`: 学习率（默认0.001）
- `--optimizer`: `adam` 或 `sgd`

## 📊 性能参考

| 模型 | 准确率 | 训练时间 | 推理速度 |
|------|--------|----------|----------|
| CNN (ResNet18) | ~88% | 2-3小时 | ~50ms/张 |
| FFT Enhanced | ~92% | 3-4小时 | ~80ms/张 |

*基于CelebA-HQ + StyleGAN数据集，使用NVIDIA RTX 3090*

## 🐛 常见问题

### CUDA内存不足
```bash
python train.py --batch_size 16  # 减小batch_size
```

### 数据集太小
- 使用数据增强
- 下载公开数据集
- 使用预训练模型

### 训练过拟合
- 增加Dropout
- 使用Early Stopping
- 增加训练数据

## 📚 推荐数据集

- **CelebA-HQ**: 真实人脸高清图片
- **StyleGAN**: AI生成人脸图片
- **FaceForensics++**: 深度伪造数据集
- **100K Faces**: 生成人脸数据集

## 🔗 有用链接

- [PyTorch文档](https://pytorch.org/docs/)
- [ResNet论文](https://arxiv.org/abs/1512.03385)
- [GAN检测综述](https://arxiv.org/abs/2001.00179)

## 💡 小技巧

1. **使用GPU**: 训练速度快10-50倍
2. **迁移学习**: 使用预训练权重
3. **数据增强**: 提升模型泛化能力
4. **早停机制**: 防止过拟合
5. **模型集成**: 结合多个模型提升准确率

---
**更新时间**: 2024年  
**维护**: 机器学习课程项目组
