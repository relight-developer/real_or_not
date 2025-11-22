"""
基础CNN模型
使用预训练的ResNet作为特征提取器
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CNNClassifier(nn.Module):
    """
    基于ResNet的二分类器
    """
    
    def __init__(self, model_name='resnet18', pretrained=True, num_classes=2):
        """
        参数:
            model_name: 预训练模型名称 ('resnet18', 'resnet34', 'resnet50')
            pretrained: 是否使用预训练权重
            num_classes: 分类类别数（默认2：真实/生成）
        """
        super(CNNClassifier, self).__init__()
        
        # 加载预训练模型
        if model_name == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            feature_dim = 512
        elif model_name == 'resnet34':
            self.backbone = models.resnet34(pretrained=pretrained)
            feature_dim = 512
        elif model_name == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            feature_dim = 2048
        else:
            raise ValueError(f"不支持的模型: {model_name}")
        
        # 替换最后的全连接层
        self.backbone.fc = nn.Identity()
        
        # 自定义分类头
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        print(f"初始化 {model_name} 模型 (预训练: {pretrained})")
    
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入图像 (B, 3, H, W)
        
        返回:
            输出 (B, num_classes)
        """
        # 特征提取
        features = self.backbone(x)
        
        # 分类
        output = self.classifier(features)
        
        return output
    
    def get_features(self, x):
        """
        提取特征（不经过分类头）
        
        参数:
            x: 输入图像 (B, 3, H, W)
        
        返回:
            特征向量 (B, feature_dim)
        """
        with torch.no_grad():
            features = self.backbone(x)
        return features


class EfficientNetClassifier(nn.Module):
    """
    基于EfficientNet的分类器（可选）
    """
    
    def __init__(self, model_name='efficientnet_b0', pretrained=True, num_classes=2):
        """
        参数:
            model_name: EfficientNet模型名称
            pretrained: 是否使用预训练权重
            num_classes: 分类类别数
        """
        super(EfficientNetClassifier, self).__init__()
        
        # 加载预训练模型
        if model_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            feature_dim = 1280
        elif model_name == 'efficientnet_b1':
            self.backbone = models.efficientnet_b1(pretrained=pretrained)
            feature_dim = 1280
        else:
            raise ValueError(f"不支持的模型: {model_name}")
        
        # 替换分类器
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_dim, num_classes)
        )
        
        print(f"初始化 {model_name} 模型 (预训练: {pretrained})")
    
    def forward(self, x):
        return self.backbone(x)


def get_model(model_type='resnet18', pretrained=True, num_classes=2):
    """
    工厂函数：根据模型类型创建模型
    
    参数:
        model_type: 模型类型
        pretrained: 是否使用预训练权重
        num_classes: 分类类别数
    
    返回:
        model: 创建的模型
    """
    if model_type in ['resnet18', 'resnet34', 'resnet50']:
        return CNNClassifier(model_name=model_type, pretrained=pretrained, num_classes=num_classes)
    elif model_type in ['efficientnet_b0', 'efficientnet_b1']:
        return EfficientNetClassifier(model_name=model_type, pretrained=pretrained, num_classes=num_classes)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


if __name__ == '__main__':
    # 测试模型
    model = CNNClassifier(model_name='resnet18', pretrained=False)
    print(model)
    
    # 测试前向传播
    x = torch.randn(4, 3, 224, 224)
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
