"""
数据加载器模块
用于加载和预处理图像数据集
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


class ImageDataset(Dataset):
    """
    自定义图像数据集类
    支持加载真实图片和AI生成图片
    """
    
    def __init__(self, real_dir, fake_dir, transform=None, use_fft=False):
        """
        参数:
            real_dir: 真实图片目录
            fake_dir: AI生成图片目录
            transform: 图像变换
            use_fft: 是否使用FFT增强
        """
        self.transform = transform
        self.use_fft = use_fft
        
        # 加载真实图片路径
        self.real_images = []
        if os.path.exists(real_dir):
            self.real_images = [
                os.path.join(real_dir, img) 
                for img in os.listdir(real_dir) 
                if img.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]
        
        # 加载AI生成图片路径
        self.fake_images = []
        if os.path.exists(fake_dir):
            self.fake_images = [
                os.path.join(fake_dir, img) 
                for img in os.listdir(fake_dir) 
                if img.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]
        
        # 合并所有图片路径和标签
        self.all_images = self.real_images + self.fake_images
        # 标签: 0=真实, 1=生成
        self.labels = [0] * len(self.real_images) + [1] * len(self.fake_images)
        
        print(f"数据集加载完成:")
        print(f"  真实图片: {len(self.real_images)}")
        print(f"  生成图片: {len(self.fake_images)}")
        print(f"  总计: {len(self.all_images)}")
    
    def __len__(self):
        return len(self.all_images)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        返回: (image, label)
        """
        img_path = self.all_images[idx]
        label = self.labels[idx]
        
        # 加载图片
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"加载图片失败 {img_path}: {e}")
            # 返回一个空白图片
            image = Image.new('RGB', (224, 224), color='white')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_data_loaders(data_dir, batch_size=32, num_workers=4, use_fft=False):
    """
    创建训练集、验证集和测试集的数据加载器
    
    参数:
        data_dir: 数据根目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        use_fft: 是否使用FFT增强
    
    返回:
        train_loader, val_loader, test_loader
    """
    
    # 定义图像变换
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集
    train_dataset = ImageDataset(
        real_dir=os.path.join(data_dir, 'train', 'real'),
        fake_dir=os.path.join(data_dir, 'train', 'fake'),
        transform=train_transform,
        use_fft=use_fft
    )
    
    val_dataset = ImageDataset(
        real_dir=os.path.join(data_dir, 'val', 'real'),
        fake_dir=os.path.join(data_dir, 'val', 'fake'),
        transform=test_transform,
        use_fft=use_fft
    )
    
    test_dataset = ImageDataset(
        real_dir=os.path.join(data_dir, 'test', 'real'),
        fake_dir=os.path.join(data_dir, 'test', 'fake'),
        transform=test_transform,
        use_fft=use_fft
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def get_single_image_transform():
    """
    获取单张图片的预处理变换（用于预测）
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
