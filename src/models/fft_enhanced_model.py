"""
FFT增强模型
结合空域和频域特征的深度学习模型
"""

import torch
import torch.nn as nn
import torchvision.models as models
from ..utils.fft_preprocessing import compute_fft_features


class FFTEnhancedClassifier(nn.Module):
    """
    FFT增强的分类器
    同时处理RGB图像和FFT频谱图
    """
    
    def __init__(self, model_name='resnet18', pretrained=True, num_classes=2, fusion_method='concat'):
        """
        参数:
            model_name: 骨干网络名称
            pretrained: 是否使用预训练权重
            num_classes: 分类类别数
            fusion_method: 特征融合方法 ('concat', 'add', 'attention')
        """
        super(FFTEnhancedClassifier, self).__init__()
        
        self.fusion_method = fusion_method
        
        # RGB分支（空域）
        if model_name == 'resnet18':
            self.rgb_branch = models.resnet18(pretrained=pretrained)
            feature_dim = 512
        elif model_name == 'resnet34':
            self.rgb_branch = models.resnet34(pretrained=pretrained)
            feature_dim = 512
        elif model_name == 'resnet50':
            self.rgb_branch = models.resnet50(pretrained=pretrained)
            feature_dim = 2048
        else:
            raise ValueError(f"不支持的模型: {model_name}")
        
        # 移除原始的全连接层
        self.rgb_branch.fc = nn.Identity()
        
        # FFT分支（频域）
        if model_name == 'resnet18':
            self.fft_branch = models.resnet18(pretrained=False)  # FFT分支不使用预训练
            fft_feature_dim = 512
        elif model_name == 'resnet34':
            self.fft_branch = models.resnet34(pretrained=False)
            fft_feature_dim = 512
        elif model_name == 'resnet50':
            self.fft_branch = models.resnet50(pretrained=False)
            fft_feature_dim = 2048
        
        self.fft_branch.fc = nn.Identity()
        
        # 特征融合
        if fusion_method == 'concat':
            # 拼接融合
            combined_dim = feature_dim + fft_feature_dim
        elif fusion_method == 'add':
            # 相加融合（要求维度相同）
            combined_dim = feature_dim
            assert feature_dim == fft_feature_dim, "相加融合要求两个分支特征维度相同"
        elif fusion_method == 'attention':
            # 注意力融合
            combined_dim = feature_dim
            self.attention = nn.Sequential(
                nn.Linear(feature_dim + fft_feature_dim, feature_dim),
                nn.Sigmoid()
            )
        else:
            raise ValueError(f"不支持的融合方法: {fusion_method}")
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        print(f"初始化 FFT增强模型 ({model_name}, 融合方法: {fusion_method})")
    
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入图像 (B, 3, H, W)
        
        返回:
            输出 (B, num_classes)
        """
        # RGB分支
        rgb_features = self.rgb_branch(x)
        
        # FFT分支
        # 计算FFT特征
        fft_input = compute_fft_features(x)
        fft_features = self.fft_branch(fft_input)
        
        # 特征融合
        if self.fusion_method == 'concat':
            # 拼接
            combined_features = torch.cat([rgb_features, fft_features], dim=1)
        elif self.fusion_method == 'add':
            # 相加
            combined_features = rgb_features + fft_features
        elif self.fusion_method == 'attention':
            # 注意力加权
            attention_weights = self.attention(torch.cat([rgb_features, fft_features], dim=1))
            combined_features = rgb_features * attention_weights + fft_features * (1 - attention_weights)
        
        # 分类
        output = self.classifier(combined_features)
        
        return output
    
    def get_features(self, x):
        """
        提取融合特征
        
        参数:
            x: 输入图像 (B, 3, H, W)
        
        返回:
            融合特征向量
        """
        with torch.no_grad():
            rgb_features = self.rgb_branch(x)
            fft_input = compute_fft_features(x)
            fft_features = self.fft_branch(fft_input)
            
            if self.fusion_method == 'concat':
                combined_features = torch.cat([rgb_features, fft_features], dim=1)
            elif self.fusion_method == 'add':
                combined_features = rgb_features + fft_features
            elif self.fusion_method == 'attention':
                attention_weights = self.attention(torch.cat([rgb_features, fft_features], dim=1))
                combined_features = rgb_features * attention_weights + fft_features * (1 - attention_weights)
        
        return combined_features


class DualStreamModel(nn.Module):
    """
    双流模型：独立处理空域和频域信息
    """
    
    def __init__(self, num_classes=2):
        super(DualStreamModel, self).__init__()
        
        # 空域流
        self.spatial_stream = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # 频域流
        self.frequency_stream = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # 融合和分类
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # 空域特征
        spatial_feat = self.spatial_stream(x)
        spatial_feat = spatial_feat.view(spatial_feat.size(0), -1)
        
        # 频域特征
        fft_input = compute_fft_features(x)
        freq_feat = self.frequency_stream(fft_input)
        freq_feat = freq_feat.view(freq_feat.size(0), -1)
        
        # 拼接
        combined = torch.cat([spatial_feat, freq_feat], dim=1)
        
        # 分类
        output = self.classifier(combined)
        
        return output


def get_fft_model(model_type='resnet18', pretrained=True, num_classes=2, fusion_method='concat'):
    """
    工厂函数：创建FFT增强模型
    
    参数:
        model_type: 模型类型
        pretrained: 是否使用预训练权重
        num_classes: 分类类别数
        fusion_method: 融合方法
    
    返回:
        model: 创建的模型
    """
    if model_type == 'dual_stream':
        return DualStreamModel(num_classes=num_classes)
    else:
        return FFTEnhancedClassifier(
            model_name=model_type, 
            pretrained=pretrained, 
            num_classes=num_classes,
            fusion_method=fusion_method
        )


if __name__ == '__main__':
    # 测试模型
    model = FFTEnhancedClassifier(model_name='resnet18', pretrained=False, fusion_method='attention')
    print(model)
    
    # 测试前向传播
    x = torch.randn(4, 3, 224, 224)
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
