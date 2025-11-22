"""
国内友好的数据下载脚本
从多个源下载真实和AI生成的人脸图片
"""

import requests
import os
from tqdm import tqdm
import time
from pathlib import Path
import random


def download_file(url, filepath, timeout=30):
    """下载单个文件"""
    try:
        response = requests.get(url, timeout=timeout, stream=True)
        if response.status_code == 200:
            total_size = int(response.headers.get('content-length', 0))
            with open(filepath, 'wb') as f:
                if total_size == 0:
                    f.write(response.content)
                else:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
            return True
        return False
    except Exception as e:
        print(f"下载失败: {e}")
        return False


def download_fake_faces(num_images, output_dir):
    """
    从 ThisPersonDoesNotExist 下载 AI 生成人脸
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n📥 正在从 ThisPersonDoesNotExist 下载 {num_images} 张 AI 生成人脸...")
    
    success_count = 0
    
    for i in tqdm(range(num_images), desc="下载进度"):
        filepath = os.path.join(output_dir, f'fake_{i:05d}.jpg')
        
        # 如果文件已存在，跳过
        if os.path.exists(filepath):
            success_count += 1
            continue
        
        # 尝试下载
        max_retries = 3
        for retry in range(max_retries):
            try:
                response = requests.get(
                    'https://thispersondoesnotexist.com/image',
                    timeout=15
                )
                if response.status_code == 200:
                    with open(filepath, 'wb') as f:
                        f.write(response.content)
                    success_count += 1
                    break
            except Exception as e:
                if retry == max_retries - 1:
                    print(f"\n图片 {i} 下载失败（重试 {max_retries} 次）")
                time.sleep(1)
        
        # 避免请求过快
        time.sleep(random.uniform(1.5, 3))
    
    print(f"\n✅ 成功下载 {success_count}/{num_images} 张 AI 生成人脸")
    return success_count


def download_real_faces_tutorial():
    """
    提供真实人脸下载指南
    """
    print("\n" + "="*70)
    print("真实人脸数据获取指南")
    print("="*70)
    
    print("\n【推荐方法1】百度网盘分享（国内速度快）")
    print("  搜索关键词: 'CelebA 人脸数据集 百度网盘'")
    print("  通常可以找到网友分享的链接")
    
    print("\n【推荐方法2】从图片网站手动下载")
    print("  1. Unsplash (免费高质量): https://unsplash.com/s/photos/face")
    print("  2. Pexels (免费): https://www.pexels.com/search/face/")
    print("  3. 百度图片: 搜索 '人脸' 或 '证件照'")
    print("  建议下载: 500-1000 张真实人脸照片")
    
    print("\n【推荐方法3】使用公开数据集（需要科学上网或等待）")
    print("  1. CelebA: http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html")
    print("     - 注册后可以从Google Drive下载")
    print("     - 或从百度网盘找网友分享")
    
    print("\n【推荐方法4】自己拍照生成数据集")
    print("  1. 找朋友/家人拍摄正面照")
    print("  2. 从视频中截取人脸帧")
    print("  3. 使用手机APP批量拍摄")
    
    print("\n" + "="*70)


def create_directory_structure():
    """创建数据集目录结构"""
    dirs = [
        'data/train/real',
        'data/train/fake',
        'data/val/real',
        'data/val/fake',
        'data/test/real',
        'data/test/fake',
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    print("✅ 目录结构创建完成")


def main():
    print("="*70)
    print("🎯 AI图像鉴别系统 - 数据集下载工具（国内版）")
    print("="*70)
    
    # 创建目录
    create_directory_structure()
    
    print("\n请选择操作:")
    print("1. 下载 AI 生成人脸（训练集）")
    print("2. 下载 AI 生成人脸（训练集+验证集+测试集）")
    print("3. 查看真实人脸获取指南")
    print("4. 快速测试集（各50张，适合测试代码）")
    
    choice = input("\n请输入选项 (1/2/3/4): ").strip()
    
    if choice == '1':
        num = input("下载数量 (建议 500-2000): ").strip()
        num = int(num) if num else 1000
        download_fake_faces(num, 'data/train/fake')
        print("\n💡 提示: 别忘了下载真实人脸到 data/train/real/")
        download_real_faces_tutorial()
        
    elif choice == '2':
        total = input("总下载数量 (建议 1000-3000): ").strip()
        total = int(total) if total else 2000
        
        # 按 70:15:15 分配
        train_num = int(total * 0.7)
        val_num = int(total * 0.15)
        test_num = total - train_num - val_num
        
        print(f"\n将下载:")
        print(f"  训练集: {train_num} 张")
        print(f"  验证集: {val_num} 张")
        print(f"  测试集: {test_num} 张")
        
        if input("\n确认? (y/n): ").lower() == 'y':
            download_fake_faces(train_num, 'data/train/fake')
            download_fake_faces(val_num, 'data/val/fake')
            download_fake_faces(test_num, 'data/test/fake')
            
            print("\n" + "="*70)
            print("✅ AI 生成人脸下载完成！")
            print("="*70)
            print("\n💡 接下来需要下载真实人脸:")
            print("  - data/train/real/  需要约", train_num, "张")
            print("  - data/val/real/    需要约", val_num, "张")
            print("  - data/test/real/   需要约", test_num, "张")
            
            download_real_faces_tutorial()
        
    elif choice == '3':
        download_real_faces_tutorial()
        
    elif choice == '4':
        print("\n下载快速测试集（训练集各50张，验证/测试集各20张）...")
        download_fake_faces(50, 'data/train/fake')
        download_fake_faces(20, 'data/val/fake')
        download_fake_faces(20, 'data/test/fake')
        
        print("\n✅ 测试集下载完成！")
        print("💡 请手动下载相同数量的真实人脸:")
        print("  - data/train/real/  需要 50 张")
        print("  - data/val/real/    需要 20 张")
        print("  - data/test/real/   需要 20 张")
        
        download_real_faces_tutorial()
    
    print("\n" + "="*70)
    print("📊 查看当前数据集状态:")
    print("  python setup_data.py --action info")
    print("="*70)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  下载已取消")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
