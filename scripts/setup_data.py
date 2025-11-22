"""
数据集准备脚本
帮助创建数据集目录结构
"""

import os
import argparse
import shutil
from pathlib import Path


def create_data_structure(data_dir='data'):
    """
    创建标准的数据集目录结构
    
    data/
    ├── train/
    │   ├── real/
    │   └── fake/
    ├── val/
    │   ├── real/
    │   └── fake/
    └── test/
        ├── real/
        └── fake/
    """
    splits = ['train', 'val', 'test']
    classes = ['real', 'fake']
    
    print("创建数据集目录结构...")
    
    for split in splits:
        for cls in classes:
            path = os.path.join(data_dir, split, cls)
            os.makedirs(path, exist_ok=True)
            print(f"✓ {path}")
    
    print("\n数据集目录结构创建完成！")
    print("\n请按照以下方式组织您的数据：")
    print("1. 将真实图片放入对应的 real/ 目录")
    print("2. 将AI生成的图片放入对应的 fake/ 目录")
    print("\n推荐的数据分割比例：")
    print("- 训练集 (train): 70-80%")
    print("- 验证集 (val): 10-15%")
    print("- 测试集 (test): 10-15%")


def organize_dataset(source_real, source_fake, data_dir='data', 
                     train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    自动组织数据集
    
    参数:
        source_real: 真实图片源目录
        source_fake: 假图片源目录
        data_dir: 目标数据目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    import random
    
    # 创建目录结构
    create_data_structure(data_dir)
    
    # 获取所有图片文件
    def get_images(directory):
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        images = []
        for ext in extensions:
            images.extend(Path(directory).glob(f'*{ext}'))
            images.extend(Path(directory).glob(f'*{ext.upper()}'))
        return [str(img) for img in images]
    
    print("\n扫描图片文件...")
    real_images = get_images(source_real)
    fake_images = get_images(source_fake)
    
    print(f"找到 {len(real_images)} 张真实图片")
    print(f"找到 {len(fake_images)} 张AI生成图片")
    
    # 随机打乱
    random.shuffle(real_images)
    random.shuffle(fake_images)
    
    # 计算分割点
    def split_data(images, train_r, val_r, test_r):
        n = len(images)
        train_n = int(n * train_r)
        val_n = int(n * val_r)
        
        return {
            'train': images[:train_n],
            'val': images[train_n:train_n + val_n],
            'test': images[train_n + val_n:]
        }
    
    real_splits = split_data(real_images, train_ratio, val_ratio, test_ratio)
    fake_splits = split_data(fake_images, train_ratio, val_ratio, test_ratio)
    
    # 复制文件
    print("\n复制文件到目标目录...")
    
    for split in ['train', 'val', 'test']:
        # 复制真实图片
        for img_path in real_splits[split]:
            dest = os.path.join(data_dir, split, 'real', os.path.basename(img_path))
            shutil.copy2(img_path, dest)
        
        # 复制假图片
        for img_path in fake_splits[split]:
            dest = os.path.join(data_dir, split, 'fake', os.path.basename(img_path))
            shutil.copy2(img_path, dest)
        
        print(f"✓ {split}: {len(real_splits[split])} real, {len(fake_splits[split])} fake")
    
    print("\n数据集组织完成！")


def print_dataset_info(data_dir='data'):
    """
    打印数据集信息
    """
    print("\n" + "="*60)
    print("数据集统计信息")
    print("="*60)
    
    splits = ['train', 'val', 'test']
    classes = ['real', 'fake']
    
    total_real = 0
    total_fake = 0
    
    for split in splits:
        print(f"\n{split.upper()}:")
        for cls in classes:
            path = os.path.join(data_dir, split, cls)
            if os.path.exists(path):
                count = len([f for f in os.listdir(path) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
                print(f"  {cls}: {count} 张图片")
                
                if cls == 'real':
                    total_real += count
                else:
                    total_fake += count
            else:
                print(f"  {cls}: 目录不存在")
    
    print("\n" + "="*60)
    print(f"总计: {total_real + total_fake} 张图片")
    print(f"  真实图片: {total_real}")
    print(f"  AI生成图片: {total_fake}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='数据集准备工具')
    parser.add_argument('--action', type=str, default='create',
                       choices=['create', 'organize', 'info'],
                       help='操作类型')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='数据目录')
    parser.add_argument('--source_real', type=str,
                       help='真实图片源目录（organize模式）')
    parser.add_argument('--source_fake', type=str,
                       help='假图片源目录（organize模式）')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                       help='测试集比例')
    
    args = parser.parse_args()
    
    if args.action == 'create':
        create_data_structure(args.data_dir)
    elif args.action == 'organize':
        if not args.source_real or not args.source_fake:
            parser.error("organize模式需要指定 --source_real 和 --source_fake")
        organize_dataset(
            args.source_real, 
            args.source_fake, 
            args.data_dir,
            args.train_ratio,
            args.val_ratio,
            args.test_ratio
        )
    elif args.action == 'info':
        print_dataset_info(args.data_dir)


if __name__ == '__main__':
    main()
