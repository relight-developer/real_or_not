"""
单张图片预测脚本
用于对新图片进行真伪鉴别
"""

import argparse
import torch
from PIL import Image
import numpy as np
import os

from .models.cnn_model import get_model
from .models.fft_enhanced_model import get_fft_model
from .utils.data_loader import get_single_image_transform


def predict_single_image(model, image_path, device, transform):
    """
    对单张图片进行预测
    
    参数:
        model: 训练好的模型
        image_path: 图片路径
        device: 设备
        transform: 图像变换
    
    返回:
        prediction: 预测类别（0=真实, 1=生成）
        confidence: 置信度
        probabilities: 各类别概率
    """
    # 加载图片
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        raise ValueError(f"无法加载图片 {image_path}: {e}")
    
    # 预处理
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # 预测
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probs, 1)
    
    prediction = prediction.item()
    confidence = confidence.item()
    probabilities = probs[0].cpu().numpy()
    
    return prediction, confidence, probabilities


def predict_batch(model, image_dir, device, transform):
    """
    批量预测目录下的所有图片
    
    参数:
        model: 训练好的模型
        image_dir: 图片目录
        device: 设备
        transform: 图像变换
    
    返回:
        results: 预测结果列表
    """
    # 获取所有图片文件
    image_files = [
        f for f in os.listdir(image_dir) 
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ]
    
    if len(image_files) == 0:
        print(f"目录 {image_dir} 中没有找到图片文件")
        return []
    
    results = []
    label_names = ['Real (真实)', 'Fake (AI生成)']
    
    print(f"\n开始预测 {len(image_files)} 张图片...")
    print("="*60)
    
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        
        try:
            prediction, confidence, probs = predict_single_image(model, img_path, device, transform)
            
            result = {
                'filename': img_file,
                'prediction': label_names[prediction],
                'confidence': f"{confidence*100:.2f}%",
                'prob_real': f"{probs[0]*100:.2f}%",
                'prob_fake': f"{probs[1]*100:.2f}%"
            }
            results.append(result)
            
            print(f"\n文件: {img_file}")
            print(f"  预测: {label_names[prediction]}")
            print(f"  置信度: {confidence*100:.2f}%")
            print(f"  概率 [真实: {probs[0]*100:.2f}%, 生成: {probs[1]*100:.2f}%]")
            
        except Exception as e:
            print(f"\n处理 {img_file} 时出错: {e}")
            continue
    
    print("\n" + "="*60)
    print(f"预测完成！处理了 {len(results)}/{len(image_files)} 张图片")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='使用训练好的模型进行预测')
    
    # 模型参数
    parser.add_argument('--model_path', type=str, required=True, help='模型权重路径')
    
    # 输入参数
    parser.add_argument('--image', type=str, help='单张图片路径')
    parser.add_argument('--image_dir', type=str, help='图片目录（批量预测）')
    
    # 输出参数
    parser.add_argument('--output', type=str, help='输出结果文件（JSON格式）')
    
    args = parser.parse_args()
    
    # 检查输入
    if not args.image and not args.image_dir:
        parser.error("必须指定 --image 或 --image_dir 之一")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型
    print(f"\n加载模型: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # 获取训练参数
    train_args = checkpoint.get('args', {})
    model_type = train_args.get('model', 'cnn')
    backbone = train_args.get('backbone', 'resnet18')
    fusion_method = train_args.get('fusion_method', 'concat')
    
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
    
    print("模型加载完成！")
    
    # 获取图像变换
    transform = get_single_image_transform()
    
    # 预测
    label_names = ['Real (真实)', 'Fake (AI生成)']
    
    if args.image:
        # 单张图片预测
        print(f"\n预测图片: {args.image}")
        prediction, confidence, probs = predict_single_image(model, args.image, device, transform)
        
        print("\n" + "="*60)
        print("预测结果:")
        print("="*60)
        print(f"图片: {args.image}")
        print(f"预测: {label_names[prediction]}")
        print(f"置信度: {confidence*100:.2f}%")
        print(f"详细概率:")
        print(f"  - 真实图片: {probs[0]*100:.2f}%")
        print(f"  - AI生成: {probs[1]*100:.2f}%")
        print("="*60)
        
        # 保存结果
        if args.output:
            import json
            result = {
                'filename': os.path.basename(args.image),
                'prediction': label_names[prediction],
                'confidence': float(confidence),
                'probabilities': {
                    'real': float(probs[0]),
                    'fake': float(probs[1])
                }
            }
            with open(args.output, 'w') as f:
                json.dump(result, f, indent=4, ensure_ascii=False)
            print(f"\n结果已保存到: {args.output}")
    
    elif args.image_dir:
        # 批量预测
        results = predict_batch(model, args.image_dir, device, transform)
        
        # 保存结果
        if args.output and len(results) > 0:
            import json
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=4, ensure_ascii=False)
            print(f"\n结果已保存到: {args.output}")


if __name__ == '__main__':
    main()
