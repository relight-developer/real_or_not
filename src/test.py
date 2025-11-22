"""
模型测试脚本
用于评估训练好的模型性能
"""

import argparse
import os
import torch
import json

from .models.cnn_model import get_model
from .models.fft_enhanced_model import get_fft_model
from .utils.data_loader import get_data_loaders
from .utils.evaluation import (
    evaluate_model,
    print_evaluation_report,
    plot_confusion_matrix,
    plot_roc_curve,
    analyze_misclassifications
)


def test_model(args):
    """
    测试模型
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载检查点
    print(f"\n加载模型: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # 获取训练参数
    train_args = checkpoint.get('args', {})
    model_type = train_args.get('model', 'cnn')
    backbone = train_args.get('backbone', 'resnet18')
    fusion_method = train_args.get('fusion_method', 'concat')
    
    print(f"模型类型: {model_type}")
    print(f"骨干网络: {backbone}")
    
    # 创建模型
    if model_type == 'fft_enhanced':
        model = get_fft_model(
            model_type=backbone,
            pretrained=False,
            num_classes=2,
            fusion_method=fusion_method
        )
    else:
        model = get_model(
            model_type=backbone,
            pretrained=False,
            num_classes=2
        )
    
    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"模型加载完成 (验证准确率: {checkpoint.get('val_acc', 'N/A')})")
    
    # 加载测试数据
    print("\n加载测试数据...")
    if args.test_dir:
        # 使用指定的测试目录
        from .utils.data_loader import ImageDataset, get_single_image_transform
        from torch.utils.data import DataLoader
        
        test_dataset = ImageDataset(
            real_dir=os.path.join(args.test_dir, 'real'),
            fake_dir=os.path.join(args.test_dir, 'fake'),
            transform=get_single_image_transform()
        )
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    else:
        # 使用默认的测试集
        _, _, test_loader = get_data_loaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_fft=(model_type == 'fft_enhanced')
        )
    
    # 评估模型
    print("\n评估模型...")
    metrics = evaluate_model(model, test_loader, device)
    
    # 打印评估报告
    print_evaluation_report(metrics)
    
    # 创建结果目录
    os.makedirs('results', exist_ok=True)
    
    # 保存评估结果
    results = {
        'accuracy': float(metrics['accuracy']),
        'precision': float(metrics['precision']),
        'recall': float(metrics['recall']),
        'f1': float(metrics['f1']),
        'model_path': args.model_path
    }
    
    result_file = 'results/test_results.json'
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\n评估结果已保存到: {result_file}")
    
    # 绘制混淆矩阵
    if args.plot:
        print("\n绘制混淆矩阵...")
        plot_confusion_matrix(metrics, save_path='results/confusion_matrix.png')
        
        print("绘制ROC曲线...")
        plot_roc_curve(metrics, save_path='results/roc_curve.png')
    
    # 分析错误分类
    if args.analyze_errors:
        print("\n分析错误分类...")
        analyze_misclassifications(model, test_loader, device, num_samples=args.num_error_samples)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='测试AI图像鉴别模型')
    
    # 模型参数
    parser.add_argument('--model_path', type=str, required=True, help='模型权重路径')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='data', help='数据集根目录')
    parser.add_argument('--test_dir', type=str, default=None, help='自定义测试数据目录')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    
    # 评估参数
    parser.add_argument('--plot', action='store_true', help='绘制可视化图表')
    parser.add_argument('--analyze_errors', action='store_true', help='分析错误分类')
    parser.add_argument('--num_error_samples', type=int, default=10, help='展示的错误样本数量')
    
    args = parser.parse_args()
    
    print("测试配置:")
    print(json.dumps(vars(args), indent=4, ensure_ascii=False))
    
    # 开始测试
    test_model(args)


if __name__ == '__main__':
    main()
