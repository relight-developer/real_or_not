"""
FFT频域预处理模块
用于提取图像的频域特征
"""

import numpy as np
import cv2
import torch
import torch.nn.functional as F


def compute_fft_spectrum(image):
    """
    计算图像的FFT频谱
    
    参数:
        image: PIL Image 或 numpy array (H, W, 3)
    
    返回:
        fft_spectrum: 频谱图 (H, W, 3)
    """
    # 转换为numpy数组
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    
    # 确保是RGB格式
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # 对每个通道分别进行FFT
    fft_channels = []
    for i in range(3):
        # 2D FFT
        fft = np.fft.fft2(image[:, :, i])
        fft_shift = np.fft.fftshift(fft)
        
        # 计算幅度谱
        magnitude_spectrum = np.abs(fft_shift)
        
        # 对数变换以便可视化
        magnitude_spectrum = np.log(magnitude_spectrum + 1)
        
        fft_channels.append(magnitude_spectrum)
    
    # 合并三个通道
    fft_spectrum = np.stack(fft_channels, axis=-1)
    
    # 归一化到[0, 255]
    fft_spectrum = (fft_spectrum - fft_spectrum.min()) / (fft_spectrum.max() - fft_spectrum.min() + 1e-8)
    fft_spectrum = (fft_spectrum * 255).astype(np.uint8)
    
    return fft_spectrum


def compute_fft_features(image_tensor):
    """
    从图像张量中提取FFT特征
    
    参数:
        image_tensor: torch.Tensor (B, C, H, W) 或 (C, H, W)
    
    返回:
        fft_features: torch.Tensor 相同形状
    """
    if image_tensor.dim() == 3:
        # 单张图片，添加batch维度
        image_tensor = image_tensor.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False
    
    # 转换到频域
    fft = torch.fft.fft2(image_tensor, dim=(-2, -1))
    fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
    
    # 计算幅度谱
    magnitude = torch.abs(fft_shift)
    
    # 对数变换
    magnitude = torch.log(magnitude + 1)
    
    # 归一化
    magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-8)
    
    if squeeze_output:
        magnitude = magnitude.squeeze(0)
    
    return magnitude


def extract_frequency_features(image_tensor):
    """
    提取频域统计特征
    
    参数:
        image_tensor: torch.Tensor (B, C, H, W)
    
    返回:
        features: dict 包含各种频域统计特征
    """
    # FFT
    fft = torch.fft.fft2(image_tensor, dim=(-2, -1))
    fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
    magnitude = torch.abs(fft_shift)
    
    # 提取统计特征
    features = {}
    
    # 1. 低频能量（中心区域）
    h, w = magnitude.shape[-2:]
    center_h, center_w = h // 2, w // 2
    low_freq_region = magnitude[:, :, 
                                 center_h - h//8:center_h + h//8, 
                                 center_w - w//8:center_w + w//8]
    features['low_freq_energy'] = low_freq_region.mean(dim=(-2, -1))
    
    # 2. 高频能量（边缘区域）
    high_freq_mask = torch.ones_like(magnitude)
    high_freq_mask[:, :, 
                   center_h - h//8:center_h + h//8, 
                   center_w - w//8:center_w + w//8] = 0
    high_freq_energy = (magnitude * high_freq_mask).sum(dim=(-2, -1))
    features['high_freq_energy'] = high_freq_energy / high_freq_mask.sum()
    
    # 3. 频率分布的熵
    magnitude_flat = magnitude.view(magnitude.shape[0], magnitude.shape[1], -1)
    prob = magnitude_flat / (magnitude_flat.sum(dim=-1, keepdim=True) + 1e-8)
    entropy = -(prob * torch.log(prob + 1e-8)).sum(dim=-1)
    features['frequency_entropy'] = entropy
    
    return features


def visualize_fft_spectrum(image):
    """
    可视化FFT频谱（用于调试和分析）
    
    参数:
        image: PIL Image 或 numpy array
    
    返回:
        visualization: numpy array 包含原图和频谱图的对比
    """
    import matplotlib.pyplot as plt
    
    # 计算FFT频谱
    spectrum = compute_fft_spectrum(image)
    
    # 创建对比图
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(spectrum)
    axes[1].set_title('FFT Magnitude Spectrum')
    axes[1].axis('off')
    
    plt.tight_layout()
    
    # 转换为numpy数组
    fig.canvas.draw()
    visualization = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    visualization = visualization.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    
    return visualization


def azimuthal_average(image):
    """
    计算频谱的方位角平均（径向剖面）
    用于分析频率分布
    
    参数:
        image: numpy array (H, W)
    
    返回:
        radial_profile: 1D array 径向剖面
    """
    # 计算FFT
    fft = np.fft.fft2(image)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)
    
    # 创建径向坐标
    h, w = image.shape
    center_h, center_w = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - center_w)**2 + (y - center_h)**2).astype(int)
    
    # 计算每个半径的平均值
    max_r = min(center_h, center_w)
    radial_profile = np.zeros(max_r)
    
    for radius in range(max_r):
        mask = (r == radius)
        if mask.sum() > 0:
            radial_profile[radius] = magnitude[mask].mean()
    
    return radial_profile
