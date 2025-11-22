# AI 生成图像鉴别系统

基于深度学习和频域分析的AI图像真伪鉴别系统。

## 项目简介

本项目实现了一个端到端的AI图像鉴别系统，能够识别图片是真实拍摄还是由AI（如GANs）生成。系统结合了：
- **深度学习方法**：使用ResNet等CNN架构进行端到端学习
- **频域分析**：通过FFT（快速傅里叶变换）提取频域特征，提升检测准确率

## 项目结构

```
real_or_not/
├── data/                      # 数据集目录
│   ├── train/                 # 训练集
│   │   ├── real/             # 真实图片
│   │   └── fake/             # AI生成图片
│   ├── val/                   # 验证集
│   │   ├── real/
│   │   └── fake/
│   └── test/                  # 测试集
│       ├── real/
│       └── fake/
├── models/                    # 模型定义
│   ├── cnn_model.py          # 基础CNN模型
│   ├── fft_enhanced_model.py # FFT增强模型
│   └── saved_models/         # 保存的模型权重
├── utils/                     # 工具函数
│   ├── data_loader.py        # 数据加载器
│   ├── fft_preprocessing.py  # FFT预处理
│   └── evaluation.py         # 评估工具
├── web_app/                   # Web应用
│   ├── app.py                # Flask应用主文件
│   ├── static/               # 静态资源
│   └── templates/            # HTML模板
├── train.py                   # 训练脚本
├── test.py                    # 测试脚本
├── predict.py                 # 预测脚本
└── requirements.txt           # 依赖包列表
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据集

将数据集按照以下结构组织：
- 真实图片放入 `data/train/real/` 和 `data/val/real/`
- AI生成图片放入 `data/train/fake/` 和 `data/val/fake/`

推荐数据集：
- CelebA-HQ（真实人脸）
- StyleGAN生成的人脸图片

### 3. 训练模型

```bash
# 训练基础CNN模型
python train.py --model cnn --epochs 50 --batch_size 32

# 训练FFT增强模型（推荐）
python train.py --model fft_enhanced --epochs 50 --batch_size 32
```

### 4. 测试模型

```bash
python test.py --model_path models/saved_models/best_model.pth --test_dir data/test
```

### 5. 启动Web应用

```bash
python web_app/app.py
```

然后在浏览器中访问 `http://localhost:5000`

## 模型说明

### 基础CNN模型
- 使用预训练的ResNet-18作为骨干网络
- 二分类输出（真实/生成）
- 使用迁移学习加速训练

### FFT增强模型
- 在RGB图像基础上增加FFT频域特征
- 通过频谱分析捕获GAN生成图像的伪影特征
- 双通道网络融合空域和频域信息

## 技术栈

- **深度学习框架**：PyTorch
- **图像处理**：OpenCV, PIL
- **Web框架**：Flask
- **前端**：HTML5, CSS3, JavaScript
- **数据处理**：NumPy, Pandas

## 性能指标

模型性能将在训练后更新：
- 准确率（Accuracy）
- 精确率（Precision）
- 召回率（Recall）
- F1分数（F1-Score）

## 作者

机器学习课程实践项目

## 许可证

MIT License
