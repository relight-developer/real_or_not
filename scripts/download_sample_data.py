"""
下载示例数据集
从网上下载一些样本图片用于测试
"""

import requests
import os
from tqdm import tqdm
import time

def download_fake_faces(num_images=10, output_dir='data/train/fake'):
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

    num = 10
    # 下载训练集
    download_fake_faces(int(num * 0.7), 'data/train/fake')
    download_fake_faces(int(num * 0.7), 'data/train/real') # Using fake faces for real for testing
    # 下载验证集
    download_fake_faces(int(num * 0.15), 'data/val/fake')
    download_fake_faces(int(num * 0.15), 'data/val/real') # Using fake faces for real for testing
    # 下载测试集
    download_fake_faces(int(num * 0.15), 'data/test/fake')
    download_fake_faces(int(num * 0.15), 'data/test/real') # Using fake faces for real for testing


if __name__ == '__main__':
    try:
        download_sample_dataset()
    except KeyboardInterrupt:
        print("\n\n下载已取消")
    except Exception as e:
        print(f"\n错误: {e}")
