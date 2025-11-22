"""
Flask Web应用
提供图片上传和AI鉴别功能的Web界面
"""

import os
import sys
import torch
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io
import base64
from werkzeug.utils import secure_filename

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn_model import get_model
from models.fft_enhanced_model import get_fft_model
from utils.data_loader import get_single_image_transform

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 最大上传16MB
app.config['UPLOAD_FOLDER'] = 'uploads'

# 允许的图片格式
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}

# 全局变量存储模型
model = None
device = None
transform = None
model_loaded = False


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model(model_path):
    """加载训练好的模型"""
    global model, device, transform, model_loaded
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        # 加载检查点
        checkpoint = torch.load(model_path, map_location=device)
        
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
        
        # 获取图像变换
        transform = get_single_image_transform()
        
        model_loaded = True
        print("模型加载成功！")
        return True
        
    except Exception as e:
        print(f"加载模型失败: {e}")
        model_loaded = False
        return False


def predict_image(image):
    """
    对图片进行预测
    
    参数:
        image: PIL Image对象
    
    返回:
        result: dict 包含预测结果
    """
    if not model_loaded:
        return {'error': '模型未加载'}
    
    try:
        # 预处理
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # 预测
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, prediction = torch.max(probs, 1)
        
        prediction = prediction.item()
        confidence = confidence.item()
        probabilities = probs[0].cpu().numpy()
        
        # 标签
        label_names = ['Real', 'Fake']
        label_names_cn = ['真实', 'AI生成']
        
        result = {
            'prediction': label_names[prediction],
            'prediction_cn': label_names_cn[prediction],
            'confidence': float(confidence),
            'probabilities': {
                'real': float(probabilities[0]),
                'fake': float(probabilities[1])
            }
        }
        
        return result
        
    except Exception as e:
        return {'error': str(e)}


@app.route('/')
def index():
    """主页"""
    return render_template('index.html', model_loaded=model_loaded)


@app.route('/predict', methods=['POST'])
def predict():
    """处理预测请求"""
    if not model_loaded:
        return jsonify({'error': '模型未加载，请先配置模型路径'}), 500
    
    # 检查是否有文件上传
    if 'file' not in request.files:
        return jsonify({'error': '没有上传文件'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': '不支持的文件格式'}), 400
    
    try:
        # 读取图片
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # 预测
        result = predict_image(image)
        
        if 'error' in result:
            return jsonify(result), 500
        
        # 将图片转换为base64用于显示
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        result['image'] = f"data:image/jpeg;base64,{img_str}"
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'处理图片时出错: {str(e)}'}), 500


@app.route('/load_model', methods=['POST'])
def load_model_endpoint():
    """加载模型的API端点"""
    data = request.get_json()
    model_path = data.get('model_path')
    
    if not model_path or not os.path.exists(model_path):
        return jsonify({'error': '模型路径不存在'}), 400
    
    success = load_model(model_path)
    
    if success:
        return jsonify({'message': '模型加载成功'})
    else:
        return jsonify({'error': '模型加载失败'}), 500


@app.route('/model_status')
def model_status():
    """获取模型状态"""
    return jsonify({'loaded': model_loaded})


if __name__ == '__main__':
    # 检查是否有默认模型
    default_model_path = '../models/saved_models/best_fft_enhanced_resnet18.pth'
    if os.path.exists(default_model_path):
        print("加载默认模型...")
        load_model(default_model_path)
    else:
        print("未找到默认模型，请在Web界面中指定模型路径")
    
    # 创建上传目录
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # 启动应用
    print("\n" + "="*60)
    print("AI图像鉴别系统 Web应用")
    print("="*60)
    print("访问地址: http://localhost:5000")
    print("按 Ctrl+C 停止服务器")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
