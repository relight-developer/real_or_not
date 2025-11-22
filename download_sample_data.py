"""
下载示例数据集
从网上下载一些样本图片用于测试
"""

import requests
import os
from tqdm import tqdm
import time

def download_fake_faces(num_images=100, output_dir='data/train/fake'):
    """
    从 ThisPersonDoesNotExist 下载 AI 生成的人脸
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"正在下载 {num_images} 张 AI 生成人脸到 {output_dir}...")
    
    for i in tqdm(range(num_images)):
        try:
            response = requests.get('https://thispersondoesnotexist.com/image', timeout=10)
            if response.status_code == 200:
                filepath = os.path.join(output_dir, f'fake_{i:04d}.jpg')
                with open(filepath, 'wb') as f:
                    f.write(response.content)
            time.sleep(2)  # 避免请求过快
        except Exception as e:
            print(f"\n下载 {i} 失败: {e}")
            continue
    
    print(f"✓ 完成！下载了 {num_images} 张 AI 生成人脸")


def download_real_faces_from_unsplash(num_images=100, output_dir='data/train/real'):
    """
    从 Unsplash 下载真实人脸照片
    需要 Unsplash API key（免费）
    """
    # 注意：需要先在 https://unsplash.com/developers 注册获取 API key
    print("提示：从 Unsplash 下载需要 API key")
    print("请访问 https://unsplash.com/developers 注册获取")
    print("或使用其他方法手动下载真实人脸图片")
    

def download_sample_dataset():
    """
    下载完整的示例数据集
    """
    print("="*60)
    print("数据集下载工具")
    print("="*60)
    
    # 创建目录结构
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
    
    print("\n选项:")
    print("1. 下载 AI 生成人脸 (ThisPersonDoesNotExist)")
    print("2. 下载说明（真实人脸需要手动获取）")
    print("3. 下载 Kaggle 数据集说明")
    
    choice = input("\n请选择 (1/2/3): ").strip()
    
    if choice == '1':
        num = int(input("下载数量 (建议100-500): ") or "100")
        
        # 下载训练集
        download_fake_faces(int(num * 0.7), 'data/train/fake')
        # 下载验证集
        download_fake_faces(int(num * 0.15), 'data/val/fake')
        # 下载测试集
        download_fake_faces(int(num * 0.15), 'data/test/fake')
        
        print("\n" + "="*60)
        print("✓ AI 生成人脸下载完成！")
        print("="*60)
        print("\n接下来需要下载真实人脸:")
        print("1. 访问 https://www.kaggle.com/datasets/ashwingupta3012/human-faces")
        print("2. 或从百度图片搜索 '人脸' 手动下载")
        print("3. 将真实人脸放入:")
        print("   - data/train/real/")
        print("   - data/val/real/")
        print("   - data/test/real/")
        
    elif choice == '2':
        print("\n真实人脸下载方法:")
        print("\n方法1: Kaggle数据集（推荐）")
        print("  https://www.kaggle.com/datasets/ashwingupta3012/human-faces")
        print("\n方法2: CelebA")
        print("  http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html")
        print("\n方法3: 手动搜集")
        print("  从百度图片、Google Images 搜索 '人脸' 下载")
        
    elif choice == '3':
        print("\nKaggle 数据集下载方法:")
        print("\n1. 安装 Kaggle CLI:")
        print("   pip install kaggle")
        print("\n2. 配置 API:")
        print("   - 访问 https://www.kaggle.com/settings")
        print("   - 点击 'Create New API Token'")
        print("   - 将下载的 kaggle.json 放到 ~/.kaggle/")
        print("\n3. 下载数据集:")
        print("   kaggle datasets download -d xhlulu/140k-real-and-fake-faces")
        print("\n4. 解压:")
        print("   unzip 140k-real-and-fake-faces.zip -d data/")


if __name__ == '__main__':
    try:
        download_sample_dataset()
    except KeyboardInterrupt:
        print("\n\n下载已取消")
    except Exception as e:
        print(f"\n错误: {e}")
