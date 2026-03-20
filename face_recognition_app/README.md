# 人脸检测与识别系统

基于 [face_recognition](https://github.com/ageitgey/face_recognition)（dlib）与 [Streamlit](https://streamlit.io/) 构建的交互式人脸检测 / 识别 Web 应用。

## 功能特性

✅ **人脸检测** - 使用 HOG 或 CNN 模型定位图像中所有人脸  
✅ **特征编码** - 提取每张人脸的 128 维特征向量  
✅ **人脸识别** - 与已知人脸库进行欧氏距离比对  
✅ **置信度评分** - 显示识别置信度、特征距离、评价等级  
✅ **多人脸支持** - 同时检测和识别多张人脸  
✅ **结果可视化** - 彩色框、标签、缩略图、进度条  
✅ **下载功能** - 一键下载标注后的结果图片  

## 项目结构

```
face_recognition_app/
├── app.py                      # Streamlit 主应用（357 行）
├── requirements.txt            # Python 依赖
├── README.md                   # 项目说明（本文件）
├── src/
│   ├── __init__.py
│   └── face_core.py            # 人脸检测/识别核心逻辑（241 行）
├── tests/
│   └── test_face_core.py       # 单元测试（130 行）
├── known_faces/                # 已知人脸库（放置命名图片）
│   ├── 张三.jpg
│   ├── 李四.png
│   └── ...
└── sample_images/              # 示例图片（可选）
    └── ...
```

## 快速开始

### 1. 环境要求

- Python 3.8 ~ 3.11（推荐 3.10）
- pip 包管理器

### 2. 系统依赖

**Windows**
```powershell
# 安装 Visual Studio Build Tools（含「使用 C++ 的桌面开发」工作负载）
# 安装 CMake >= 3.20 并加入 PATH
# 或直接下载预编译 wheel：
# https://github.com/z-mahmud22/Dlib_Windows_Python3.x
```

**Ubuntu / Debian**
```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake
sudo apt-get install -y libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev
```

**macOS**
```bash
brew install cmake
```

### 3. 安装与运行

```bash
# 进入项目目录
cd face_recognition_app

# 创建虚拟环境（推荐）
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 启动应用
streamlit run app.py
```

浏览器将自动打开，默认地址：`http://localhost:8501`

## 使用指南

### 准备人脸库（启用识别功能）

1. 在 `known_faces/` 目录中放入人脸图片
2. **文件名（不含后缀）即为身份标签**

示例：
```
known_faces/
├── 张三.jpg      → 识别结果显示「张三」
├── 李四.png      → 识别结果显示「李四」
└── Elon_Musk.jpg → 识别结果显示「Elon_Musk」
```

**建议：**
- 每张图片只包含一张清晰的正面人脸
- 分辨率不低于 100×100 像素
- 支持格式：JPG、PNG、BMP、WEBP

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 检测模型 | `hog` | `hog`：CPU 快速推理；`cnn`：GPU 精准检测（需 CUDA） |
| 识别容差 | `0.55` | 欧氏距离阈值，越小越严格。推荐范围 0.50 ~ 0.60 |

### 置信度评价标准

| 置信度范围 | 评价 | 说明 |
|-----------|------|------|
| ≥ 85% | 非常高 | 识别结果极其可靠 |
| 70% ~ 85% | 高 | 识别结果可信 |
| 50% ~ 70% | 中等 | 识别结果一般 |
| 30% ~ 50% | 低 | 识别结果不太可靠 |
| < 30% | 很低 | 识别结果不可靠 |

## 核心算法

### 检测流程

```
输入图像 (RGB)
  ↓
face_recognition.face_locations()  # 检测边界框
  ↓
face_recognition.face_encodings()  # 提取 128 维特征向量
  ↓
face_recognition.face_distance()   # 与已知库比对
  ↓
输出结果 (name, distance, confidence)
```

### 特征编码

- 使用 dlib 的 ResNet 模型
- 输出 128 维特征向量
- 欧氏距离用于相似度计算

## 运行单元测试

```bash
pip install pytest
pytest tests/ -v
```

## 常见问题

**Q: 如何在 GPU 上运行？**  
A: 在侧边栏选择「检测模型」为「cnn」，需要安装 CUDA 和 cuDNN。

**Q: 识别准确率不高？**  
A: 
- 调整「识别容差」参数（降低值会更严格）
- 确保 `known_faces/` 中的图片清晰、正面
- 增加已知人脸库的样本数量

**Q: 支持视频输入吗？**  
A: 当前版本仅支持静态图片。视频支持可作为后续功能扩展。

**Q: 如何部署到云端？**  
A: 可使用 Streamlit Cloud、Heroku 等平台部署。详见 [Streamlit 部署文档](https://docs.streamlit.io/streamlit-community-cloud/deploy-your-app)。

## 技术栈

- **face_recognition** - 人脸检测与识别
- **dlib** - 深度学习库（ResNet 模型）
- **Streamlit** - Web 框架
- **Pillow** - 图像处理
- **NumPy** - 数值计算

## 许可证

MIT License

## 作者

Face Recognition App Team

---

**最后更新**: 2025 年 3 月  
**版本**: 1.0.0
