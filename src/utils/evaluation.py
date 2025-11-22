"""
模型评估模块
提供各种评估指标和可视化功能
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(model, data_loader, device='cuda'):
    """
    评估模型性能
    
    参数:
        model: 训练好的模型
        data_loader: 测试数据加载器
        device: 设备
    
    返回:
        metrics: dict 包含各种评估指标
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # 取类别1的概率
    
    # 计算各种指标
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds),
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }
    
    return metrics


def print_evaluation_report(metrics):
    """
    打印评估报告
    
    参数:
        metrics: evaluate_model返回的指标字典
    """
    print("\n" + "="*50)
    print("模型评估结果")
    print("="*50)
    print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall):    {metrics['recall']:.4f}")
    print(f"F1分数 (F1-Score):  {metrics['f1']:.4f}")
    print("="*50)
    
    # 详细分类报告
    print("\n详细分类报告:")
    try:
        print(classification_report(
            metrics['labels'],
            metrics['predictions'],
            target_names=['Real', 'Fake']
        ))
    except ValueError as e:
        print(f"无法生成分类报告: {e}")


def plot_confusion_matrix(metrics, save_path=None):
    """
    绘制混淆矩阵
    
    参数:
        metrics: 评估指标字典
        save_path: 保存路径
    """
    cm = confusion_matrix(metrics['labels'], metrics['predictions'])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_roc_curve(metrics, save_path=None):
    """
    绘制ROC曲线
    
    参数:
        metrics: 评估指标字典
        save_path: 保存路径
    """
    fpr, tpr, thresholds = roc_curve(metrics['labels'], metrics['probabilities'])
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_training_history(history, save_path=None):
    """
    绘制训练历史
    
    参数:
        history: dict 包含 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # 准确率曲线
    axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o')
    axes[1].plot(history['val_acc'], label='Val Accuracy', marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


def analyze_misclassifications(model, data_loader, device='cuda', num_samples=10):
    """
    分析错误分类的样本
    
    参数:
        model: 模型
        data_loader: 数据加载器
        device: 设备
        num_samples: 展示的样本数量
    """
    model.eval()
    misclassified = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            # 找出错误分类的样本
            wrong_indices = (preds != labels).nonzero(as_tuple=True)[0]
            
            for idx in wrong_indices:
                misclassified.append({
                    'image': images[idx].cpu(),
                    'true_label': labels[idx].item(),
                    'pred_label': preds[idx].item(),
                    'confidence': probs[idx].max().item()
                })
                
                if len(misclassified) >= num_samples:
                    break
            
            if len(misclassified) >= num_samples:
                break
    
    # 可视化错误分类
    if len(misclassified) > 0:
        cols = min(5, len(misclassified))
        rows = (len(misclassified) + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        label_names = ['Real', 'Fake']
        
        for i, sample in enumerate(misclassified):
            row = i // cols
            col = i % cols
            ax = axes[row, col]
            
            # 反归一化图像
            img = sample['image'].permute(1, 2, 0).numpy()
            img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img = np.clip(img, 0, 1)
            
            ax.imshow(img)
            ax.set_title(f"True: {label_names[sample['true_label']]}\n"
                        f"Pred: {label_names[sample['pred_label']]}\n"
                        f"Conf: {sample['confidence']:.2%}")
            ax.axis('off')
        
        # 隐藏多余的子图
        for i in range(len(misclassified), rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.show()
        plt.close()
    
    print(f"\n找到 {len(misclassified)} 个错误分类样本")
