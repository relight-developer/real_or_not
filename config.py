"""
项目配置文件
集中管理所有配置参数
"""

import os

# 项目根目录
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据配置
DATA_CONFIG = {
    'data_dir': os.path.join(ROOT_DIR, 'data'),
    'train_dir': os.path.join(ROOT_DIR, 'data', 'train'),
    'val_dir': os.path.join(ROOT_DIR, 'data', 'val'),
    'test_dir': os.path.join(ROOT_DIR, 'data', 'test'),
    'image_size': 224,
    'batch_size': 32,
    'num_workers': 4,
}

# 模型配置
MODEL_CONFIG = {
    'model_type': 'cnn',  # 'cnn' 或 'fft_enhanced'
    'backbone': 'resnet18',  # 'resnet18', 'resnet34', 'resnet50', 'efficientnet_b0'
    'pretrained': True,
    'num_classes': 2,
    'fusion_method': 'concat',  # 'concat', 'add', 'attention' (仅用于FFT模型)
}

# 训练配置
TRAIN_CONFIG = {
    'epochs': 50,
    'learning_rate': 0.001,
    'optimizer': 'adam',  # 'adam' 或 'sgd'
    'weight_decay': 1e-4,
    'scheduler': 'plateau',  # 'plateau', 'cosine', 'none'
    'save_freq': 10,  # 保存检查点的频率（epoch）
    'early_stopping_patience': 10,  # 早停的耐心值
}

# 数据增强配置
AUGMENTATION_CONFIG = {
    'random_crop': True,
    'random_flip': True,
    'color_jitter': True,
    'rotation': False,
    'brightness': 0.2,
    'contrast': 0.2,
    'saturation': 0.2,
}

# 路径配置
PATHS = {
    'models_dir': os.path.join(ROOT_DIR, 'models'),
    'saved_models_dir': os.path.join(ROOT_DIR, 'models', 'saved_models'),
    'results_dir': os.path.join(ROOT_DIR, 'results'),
    'logs_dir': os.path.join(ROOT_DIR, 'logs'),
}

# 创建必要的目录
for path in PATHS.values():
    os.makedirs(path, exist_ok=True)

# Web应用配置
WEB_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': True,
    'max_content_length': 16 * 1024 * 1024,  # 16MB
    'upload_folder': os.path.join(ROOT_DIR, 'web_app', 'uploads'),
    'allowed_extensions': {'png', 'jpg', 'jpeg', 'bmp', 'gif'},
}

# 日志配置
LOG_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': os.path.join(PATHS['logs_dir'], 'training.log'),
}

# 设备配置
DEVICE = 'cuda'  # 'cuda' 或 'cpu'


def get_config(config_name='default'):
    """
    获取特定的配置
    
    参数:
        config_name: 配置名称
    
    返回:
        config: 配置字典
    """
    configs = {
        'default': {
            **DATA_CONFIG,
            **MODEL_CONFIG,
            **TRAIN_CONFIG,
            'device': DEVICE,
        },
        'fast_train': {
            **DATA_CONFIG,
            **MODEL_CONFIG,
            'epochs': 10,
            'learning_rate': 0.01,
            'batch_size': 64,
            'device': DEVICE,
        },
        'production': {
            **DATA_CONFIG,
            **MODEL_CONFIG,
            'epochs': 100,
            'learning_rate': 0.0001,
            'batch_size': 16,
            'device': DEVICE,
        },
    }
    
    return configs.get(config_name, configs['default'])


if __name__ == '__main__':
    # 打印配置
    import json
    print("默认配置:")
    print(json.dumps(get_config('default'), indent=4, ensure_ascii=False))
