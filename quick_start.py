"""
快速开始脚本
帮助新用户快速上手项目
"""

import os
import sys


def print_banner():
    """打印欢迎横幅"""
    print("\n" + "="*70)
    print(" " * 15 + "AI 图像鉴别系统 - 快速开始")
    print("="*70)


def check_environment():
    """检查环境配置"""
    print("\n1️⃣ 检查环境...")
    
    # 检查Python版本
    python_version = sys.version_info
    print(f"  ✓ Python版本: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 7):
        print("  ⚠ 警告: 建议使用Python 3.7或更高版本")
    
    # 检查PyTorch
    try:
        import torch
        print(f"  ✓ PyTorch版本: {torch.__version__}")
        print(f"  ✓ CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  ✓ CUDA版本: {torch.version.cuda}")
            print(f"  ✓ GPU设备: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  ✗ PyTorch未安装")
        return False
    
    # 检查其他依赖
    dependencies = ['torchvision', 'PIL', 'cv2', 'flask', 'numpy', 'matplotlib']
    missing = []
    
    for dep in dependencies:
        try:
            if dep == 'PIL':
                __import__('PIL')
            elif dep == 'cv2':
                __import__('cv2')
            else:
                __import__(dep)
            print(f"  ✓ {dep} 已安装")
        except ImportError:
            print(f"  ✗ {dep} 未安装")
            missing.append(dep)
    
    if missing:
        print(f"\n  ⚠ 缺少依赖: {', '.join(missing)}")
        print("  请运行: pip install -r requirements.txt")
        return False
    
    return True


def check_data():
    """检查数据集"""
    print("\n2️⃣ 检查数据集...")
    
    data_dir = 'data'
    required_dirs = [
        'data/train/real',
        'data/train/fake',
        'data/val/real',
        'data/val/fake',
        'data/test/real',
        'data/test/fake',
    ]
    
    all_exist = True
    has_data = False
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            file_count = len([f for f in os.listdir(dir_path) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
            if file_count > 0:
                print(f"  ✓ {dir_path}: {file_count} 张图片")
                has_data = True
            else:
                print(f"  ⚠ {dir_path}: 目录为空")
                all_exist = False
        else:
            print(f"  ✗ {dir_path}: 目录不存在")
            all_exist = False
    
    if not all_exist:
        print("\n  💡 创建数据集目录:")
        print("     python setup_data.py --action create")
        print("\n  💡 或自动组织数据集:")
        print("     python setup_data.py --action organize --source_real /path/to/real --source_fake /path/to/fake")
    
    return has_data


def check_models():
    """检查模型文件"""
    print("\n3️⃣ 检查模型...")
    
    model_dir = 'models/saved_models'
    if os.path.exists(model_dir):
        models = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
        if models:
            print(f"  ✓ 找到 {len(models)} 个模型文件:")
            for model in models[:5]:  # 只显示前5个
                print(f"    - {model}")
            if len(models) > 5:
                print(f"    ... 还有 {len(models) - 5} 个")
            return True
        else:
            print(f"  ⚠ {model_dir} 目录为空")
    else:
        print(f"  ⚠ {model_dir} 目录不存在")
    
    print("\n  💡 训练新模型:")
    print("     python train.py --model cnn --backbone resnet18 --epochs 50")
    return False


def print_next_steps(has_data, has_models):
    """打印下一步建议"""
    print("\n" + "="*70)
    print("📋 下一步操作建议")
    print("="*70)
    
    if not has_data:
        print("\n🔸 步骤 1: 准备数据集")
        print("   a) 创建数据集目录:")
        print("      python setup_data.py --action create")
        print("\n   b) 将图片放入对应目录，或使用自动组织:")
        print("      python setup_data.py --action organize \\")
        print("          --source_real /path/to/real \\")
        print("          --source_fake /path/to/fake")
        print("\n   c) 查看数据集信息:")
        print("      python setup_data.py --action info")
    
    if has_data and not has_models:
        print("\n🔸 步骤 2: 训练模型")
        print("   a) 训练基础CNN模型:")
        print("      python train.py --model cnn --backbone resnet18 --epochs 50")
        print("\n   b) 训练FFT增强模型（推荐）:")
        print("      python train.py --model fft_enhanced --backbone resnet18 \\")
        print("          --fusion_method attention --epochs 50")
    
    if has_models:
        print("\n🔸 步骤 3: 测试模型")
        print("   python test.py --model_path models/saved_models/best_cnn_resnet18.pth \\")
        print("       --plot --analyze_errors")
        
        print("\n🔸 步骤 4: 预测新图片")
        print("   python predict.py --model_path models/saved_models/best_cnn_resnet18.pth \\")
        print("       --image /path/to/image.jpg")
        
        print("\n🔸 步骤 5: 启动Web应用")
        print("   cd web_app")
        print("   python app.py")
        print("   然后在浏览器中访问: http://localhost:5000")
    
    print("\n" + "="*70)
    print("📚 更多信息")
    print("="*70)
    print("  - 详细使用指南: USAGE.md")
    print("  - 项目说明: README.md")
    print("  - 模型定义: models/")
    print("  - 工具函数: utils/")
    print("="*70 + "\n")


def main():
    """主函数"""
    print_banner()
    
    # 检查环境
    env_ok = check_environment()
    
    if not env_ok:
        print("\n❌ 环境检查失败，请先安装依赖")
        print("   pip install -r requirements.txt")
        return
    
    # 检查数据
    has_data = check_data()
    
    # 检查模型
    has_models = check_models()
    
    # 打印下一步
    print_next_steps(has_data, has_models)
    
    print("✅ 快速开始检查完成！")
    print("\n💡 提示: 运行 'python quick_start.py' 可以随时查看此信息\n")


if __name__ == '__main__':
    main()
