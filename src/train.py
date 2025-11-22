"""
模型训练脚本
支持训练基础CNN模型和FFT增强模型
"""

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from tqdm import tqdm
import json

from .models.cnn_model import get_model
from .models.fft_enhanced_model import get_fft_model
from .utils.data_loader import get_data_loaders
from .utils.evaluation import evaluate_model, print_evaluation_report, plot_training_history


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    训练一个epoch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # 更新进度条
        pbar.set_postfix({
            'loss': running_loss / (pbar.n + 1),
            'acc': 100. * correct / total
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """
    验证模型
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Validating'):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss = running_loss / len(val_loader)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc


def train(args):
    """
    主训练函数
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建保存目录
    os.makedirs('src/models/saved_models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # 加载数据
    print("\n加载数据集...")
    train_loader, val_loader, _ = get_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_fft=(args.model == 'fft_enhanced')
    )
    
    # 创建模型
    print("\n创建模型...")
    if args.model == 'fft_enhanced':
        model = get_fft_model(
            model_type=args.backbone,
            pretrained=args.pretrained,
            num_classes=2,
            fusion_method=args.fusion_method
        )
    else:
        model = get_model(
            model_type=args.backbone,
            pretrained=args.pretrained,
            num_classes=2
        )
    
    model = model.to(device)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    
    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"不支持的优化器: {args.optimizer}")
    
    # 学习率调度器
    if args.scheduler == 'plateau':
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    elif args.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    else:
        scheduler = None
    
    # 训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    best_model_path = f'src/models/saved_models/best_{args.model}_{args.backbone}.pth'
    
    print("\n开始训练...")
    print("="*60)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 60)
        
        # 训练
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # 更新学习率
        if scheduler:
            if args.scheduler == 'plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # 打印结果
        print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'args': vars(args)
            }, best_model_path)
            print(f"✓ 保存最佳模型 (Val Acc: {val_acc:.2f}%)")
        
        # 定期保存检查点
        if epoch % args.save_freq == 0:
            checkpoint_path = f'src/models/saved_models/checkpoint_epoch_{epoch}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, checkpoint_path)
    
    print("\n" + "="*60)
    print("训练完成！")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print(f"最佳模型保存在: {best_model_path}")
    
    # 保存训练历史
    history_path = f'results/training_history_{args.model}_{args.backbone}.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    
    # 绘制训练曲线
    plot_training_history(history, save_path=f'results/training_curves_{args.model}_{args.backbone}.png')
    
    return model, history


def main():
    parser = argparse.ArgumentParser(description='训练AI图像鉴别模型')
    
    # 数据参数
    parser.add_argument('--data_dir', type=str, default='data', help='数据集根目录')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'fft_enhanced'],
                        help='模型类型')
    parser.add_argument('--backbone', type=str, default='resnet18',
                        choices=['resnet18', 'resnet34', 'resnet50', 'efficientnet_b0'],
                        help='骨干网络')
    parser.add_argument('--pretrained', type=bool, default=True, help='是否使用预训练权重')
    parser.add_argument('--fusion_method', type=str, default='concat',
                        choices=['concat', 'add', 'attention'],
                        help='FFT模型的特征融合方法')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'],
                        help='优化器')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--scheduler', type=str, default='plateau',
                        choices=['plateau', 'cosine', 'none'],
                        help='学习率调度器')
    parser.add_argument('--save_freq', type=int, default=10, help='保存检查点的频率（epoch）')
    
    args = parser.parse_args()
    
    print("训练配置:")
    print(json.dumps(vars(args), indent=4, ensure_ascii=False))
    
    # 开始训练
    train(args)


if __name__ == '__main__':
    main()
