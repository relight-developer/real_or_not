"""
数据集自动整理脚本
将下载的数据集自动分类到训练集/验证集/测试集
"""

import os
import shutil
from pathlib import Path
import random
from tqdm import tqdm
import zipfile


def extract_zip(zip_path, extract_to='temp_data'):
    """
    解压下载的zip文件
    """
    print(f"\n📦 正在解压 {zip_path}...")
    
    if not os.path.exists(zip_path):
        print(f"❌ 文件不存在: {zip_path}")
        return None
    
    os.makedirs(extract_to, exist_ok=True)
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"✅ 解压完成到: {extract_to}")
        return extract_to
    except Exception as e:
        print(f"❌ 解压失败: {e}")
        return None


def find_images(directory):
    """
    递归查找目录中的所有图片
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    images = []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                images.append(os.path.join(root, file))
    
    return images


def categorize_images(source_dir):
    """
    从解压的文件中分类真实和生成的图片
    """
    print("\n🔍 正在扫描图片文件...")
    
    real_images = []
    fake_images = []
    
    # 尝试自动识别真实和生成的图片
    # 通常数据集会有不同的文件夹名称
    for root, dirs, files in os.walk(source_dir):
        folder_name = os.path.basename(root).lower()
        
        # 检查文件夹名称中是否包含关键词
        is_real = any(keyword in folder_name for keyword in ['real', 'true', 'original', 'genuine'])
        is_fake = any(keyword in folder_name for keyword in ['fake', 'generated', 'gan', 'synthetic'])
        
        for file in files:
            if Path(file).suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}:
                file_path = os.path.join(root, file)
                
                if is_real:
                    real_images.append(file_path)
                elif is_fake:
                    fake_images.append(file_path)
    
    # 如果没有找到分类，尝试其他方法
    if len(real_images) == 0 and len(fake_images) == 0:
        print("⚠️  无法自动分类，尝试手动指定...")
        
        # 列出所有子文件夹
        subdirs = [d for d in os.listdir(source_dir) 
                   if os.path.isdir(os.path.join(source_dir, d))]
        
        if len(subdirs) >= 2:
            print(f"\n发现 {len(subdirs)} 个文件夹:")
            for i, subdir in enumerate(subdirs):
                count = len(list(Path(os.path.join(source_dir, subdir)).rglob('*.jpg')))
                print(f"  {i+1}. {subdir} ({count} 张图片)")
            
            real_idx = int(input("\n哪个文件夹是真实图片? 输入序号: ")) - 1
            fake_idx = int(input("哪个文件夹是生成图片? 输入序号: ")) - 1
            
            real_dir = os.path.join(source_dir, subdirs[real_idx])
            fake_dir = os.path.join(source_dir, subdirs[fake_idx])
            
            real_images = find_images(real_dir)
            fake_images = find_images(fake_dir)
    
    print(f"\n✅ 找到图片:")
    print(f"   真实图片: {len(real_images)} 张")
    print(f"   生成图片: {len(fake_images)} 张")
    
    return real_images, fake_images


def split_and_copy(images, output_base, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    将图片分割为训练集/验证集/测试集并复制
    """
    # 打乱顺序
    random.shuffle(images)
    
    # 计算分割点
    n = len(images)
    train_n = int(n * train_ratio)
    val_n = int(n * val_ratio)
    
    splits = {
        'train': images[:train_n],
        'val': images[train_n:train_n + val_n],
        'test': images[train_n + val_n:]
    }
    
    print(f"\n📊 数据分割:")
    print(f"   训练集: {len(splits['train'])} 张 ({train_ratio*100:.0f}%)")
    print(f"   验证集: {len(splits['val'])} 张 ({val_ratio*100:.0f}%)")
    print(f"   测试集: {len(splits['test'])} 张 ({test_ratio*100:.0f}%)")
    
    # 复制文件
    print(f"\n📁 正在复制文件到 {output_base}...")
    
    for split_name, split_images in splits.items():
        output_dir = os.path.join('data', split_name, output_base)
        os.makedirs(output_dir, exist_ok=True)
        
        for i, img_path in enumerate(tqdm(split_images, desc=f'{split_name}')):
            ext = Path(img_path).suffix
            new_filename = f'{output_base}_{i:05d}{ext}'
            dest_path = os.path.join(output_dir, new_filename)
            shutil.copy2(img_path, dest_path)
    
    print(f"✅ 复制完成!")


def organize_dataset(zip_path=None, source_dir=None):
    """
    主函数：整理数据集
    """
    print("="*70)
    print("🎯 数据集自动整理工具")
    print("="*70)
    
    # 创建目标目录结构
    for split in ['train', 'val', 'test']:
        for category in ['real', 'fake']:
            os.makedirs(f'data/{split}/{category}', exist_ok=True)
    
    # 如果提供了zip文件，先解压
    if zip_path and os.path.exists(zip_path):
        source_dir = extract_zip(zip_path)
        if not source_dir:
            return
    
    if not source_dir or not os.path.exists(source_dir):
        print("❌ 源目录不存在")
        return
    
    # 分类图片
    real_images, fake_images = categorize_images(source_dir)
    
    if len(real_images) == 0 or len(fake_images) == 0:
        print("❌ 无法找到足够的图片")
        return
    
    # 确认
    print("\n" + "="*70)
    print("准备开始整理...")
    print(f"真实图片: {len(real_images)} 张 → data/*/real/")
    print(f"生成图片: {len(fake_images)} 张 → data/*/fake/")
    print("="*70)
    
    confirm = input("\n是否继续? (y/n): ").strip().lower()
    if confirm != 'y':
        print("已取消")
        return
    
    # 分割并复制
    split_and_copy(real_images, 'real')
    split_and_copy(fake_images, 'fake')
    
    print("\n" + "="*70)
    print("✅ 数据集整理完成!")
    print("="*70)
    
    # 显示统计
    print("\n📊 最终数据集统计:")
    for split in ['train', 'val', 'test']:
        real_count = len(os.listdir(f'data/{split}/real'))
        fake_count = len(os.listdir(f'data/{split}/fake'))
        print(f"\n{split}:")
        print(f"  真实: {real_count} 张")
        print(f"  生成: {fake_count} 张")
    
    print("\n💡 下一步:")
    print("  python setup_data.py --action info  # 查看详细信息")
    print("  python train.py --model cnn --epochs 50  # 开始训练")


def main():
    """
    交互式主函数
    """
    print("="*70)
    print("🎯 数据集整理向导")
    print("="*70)
    
    print("\n请选择数据来源:")
    print("1. 我下载了 zip 压缩包（自动解压并整理）")
    print("2. 我已经解压到某个文件夹了（直接整理）")
    print("3. 查看使用说明")
    
    choice = input("\n请选择 (1/2/3): ").strip()
    
    if choice == '1':
        zip_path = input("\n请输入 zip 文件的完整路径: ").strip()
        # 去除可能的引号
        zip_path = zip_path.strip('"').strip("'")
        
        if os.path.exists(zip_path):
            organize_dataset(zip_path=zip_path)
        else:
            print(f"❌ 文件不存在: {zip_path}")
            print("\n💡 提示: 可以直接拖拽文件到终端窗口获取路径")
    
    elif choice == '2':
        source_dir = input("\n请输入解压后的文件夹路径: ").strip()
        source_dir = source_dir.strip('"').strip("'")
        
        if os.path.exists(source_dir):
            organize_dataset(source_dir=source_dir)
        else:
            print(f"❌ 目录不存在: {source_dir}")
    
    elif choice == '3':
        print("\n" + "="*70)
        print("使用说明")
        print("="*70)
        print("\n方法1: 直接整理 zip 文件")
        print("  python organize_dataset.py")
        print("  选择选项 1，然后输入 zip 文件路径")
        print("  例如: C:\\Users\\xxx\\Downloads\\140k-real-and-fake-faces.zip")
        
        print("\n方法2: 整理已解压的文件夹")
        print("  python organize_dataset.py")
        print("  选择选项 2，然后输入文件夹路径")
        print("  例如: C:\\Users\\xxx\\Downloads\\140k-faces")
        
        print("\n💡 提示:")
        print("  - 可以直接拖拽文件/文件夹到终端窗口")
        print("  - 脚本会自动识别真实和生成的图片")
        print("  - 自动按 70:15:15 分割训练/验证/测试集")
        print("="*70)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  已取消")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
