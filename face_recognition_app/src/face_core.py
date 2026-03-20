"""face_core.py

人脸检测与识别核心逻辑
- 人脸检测：定位图像中所有人脸的边界框
- 特征编码：提取每张人脸的 128 维特征向量
- 人脸识别：与已知人脸库比对，返回最相似的身份标签
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import face_recognition
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 人脸边界框类型: (top, right, bottom, left)
FaceLocation = Tuple[int, int, int, int]


@dataclass
class FaceResult:
    """单张人脸的检测/识别结果"""
    location: FaceLocation          # (top, right, bottom, left)
    encoding: np.ndarray            # 128 维特征向量
    name: str = "Unknown"           # 识别结果，未知则为 Unknown
    distance: Optional[float] = None  # 与最近已知人脸的欧氏距离（越小越像）


@dataclass
class KnownFaceDB:
    """已知人脸数据库"""
    encodings: List[np.ndarray] = field(default_factory=list)
    names: List[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return len(self.names) == 0


# ---------------------------------------------------------------------------
# 数据库加载
# ---------------------------------------------------------------------------

def load_known_faces(known_faces_dir: str | Path) -> KnownFaceDB:
    """
    从目录加载已知人脸库。

    目录结构要求：
        known_faces/
            张三.jpg        # 文件名（去后缀）作为身份标签
            李四.png
            Elon_Musk.jpg
            ...

    每张图片建议只包含一张清晰的正面人脸。
    若图片中检测到多张人脸，取第一张。

    Parameters
    ----------
    known_faces_dir : 存放已知人脸图片的目录路径

    Returns
    -------
    KnownFaceDB
    """
    db = KnownFaceDB()
    known_faces_dir = Path(known_faces_dir)

    if not known_faces_dir.exists():
        print(f"⚠️ 警告: 已知人脸库目录不存在: {known_faces_dir}")
        return db

    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = [f for f in sorted(known_faces_dir.iterdir()) 
                   if f.suffix.lower() in supported_exts]
    
    if not image_files:
        print(f"⚠️ 警告: 已知人脸库目录为空或无有效图片: {known_faces_dir}")
        return db
    
    print(f"📁 开始加载已知人脸库，共 {len(image_files)} 张图片...")
    
    for img_path in image_files:
        name = img_path.stem  # 用文件名（不含后缀）作为身份标签
        try:
            img_array = face_recognition.load_image_file(str(img_path))
            encodings = face_recognition.face_encodings(img_array)
            
            if not encodings:
                print(f"  ⚠️ {name}: 未检测到人脸，跳过")
                continue
            
            db.encodings.append(encodings[0])
            db.names.append(name)
            print(f"  ✅ {name}: 成功加载")
            
        except Exception as e:
            print(f"  ❌ {name}: 加载失败 - {e}")
            continue
    
    print(f"✅ 人脸库加载完成: {len(db.names)} 张有效人脸")
    return db


# ---------------------------------------------------------------------------
# 检测与识别
# ---------------------------------------------------------------------------

def detect_and_recognize(
    image: Image.Image,
    known_db: Optional[KnownFaceDB] = None,
    model: str = "hog",
    tolerance: float = 0.55,
) -> List[FaceResult]:
    """
    对输入 PIL 图像执行人脸检测（并可选地识别）。

    Parameters
    ----------
    image     : PIL.Image，RGB 格式
    known_db  : 已知人脸数据库，None 表示仅检测不识别
    model     : 检测模型，"hog"（CPU 快速）或 "cnn"（GPU 精准）
    tolerance : 欧氏距离阈值，越小越严格，推荐 0.5–0.6

    Returns
    -------
    List[FaceResult]  每个检测到的人脸对应一个结果
    """
    # PIL -> numpy RGB array（face_recognition 需要 uint8 RGB）
    rgb_array = np.array(image.convert("RGB"))

    # 1. 检测所有人脸位置
    locations: List[FaceLocation] = face_recognition.face_locations(
        rgb_array, model=model
    )

    if not locations:
        return []

    # 2. 提取 128 维编码
    encodings: List[np.ndarray] = face_recognition.face_encodings(
        rgb_array, known_face_locations=locations
    )

    results: List[FaceResult] = []

    for loc, enc in zip(locations, encodings):
        result = FaceResult(location=loc, encoding=enc)

        # 3. 若有已知库，执行识别
        if known_db and not known_db.is_empty():
            distances = face_recognition.face_distance(known_db.encodings, enc)
            best_idx = int(np.argmin(distances))
            best_dist = float(distances[best_idx])

            if best_dist <= tolerance:
                result.name = known_db.names[best_idx]
                result.distance = best_dist
            else:
                result.name = "Unknown"
                result.distance = best_dist
        else:
            # 库为空时，distance 设为 None（前端会显示"无库"）
            result.name = "Unknown"
            result.distance = None

        results.append(result)

    return results


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------

# 预置颜色列表（多人脸时循环使用）
_COLORS = [
    "#FF4B4B",  # 红
    "#4B9EFF",  # 蓝
    "#2ECC71",  # 绿
    "#F39C12",  # 橙
    "#9B59B6",  # 紫
    "#1ABC9C",  # 青
    "#E74C3C",  # 深红
    "#3498DB",  # 天蓝
]


def draw_results(
    image: Image.Image,
    results: List[FaceResult],
    box_width: int = 3,
) -> Image.Image:
    """
    在图像上绘制人脸框与标签，返回新的 PIL 图像（不修改原图）。

    Parameters
    ----------
    image     : 原始 PIL 图像
    results   : detect_and_recognize 返回的结果列表
    box_width : 边框线宽（像素）

    Returns
    -------
    PIL.Image  带标注的图像
    """
    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out)

    # 尝试加载系统字体，失败则使用默认字体
    font_size = max(16, image.width // 40)
    try:
        # Windows 系统字体路径
        font = ImageFont.truetype("C:/Windows/Fonts/Arial.ttf", font_size)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

    for idx, res in enumerate(results):
        color = _COLORS[idx % len(_COLORS)]
        top, right, bottom, left = res.location

        # 绘制矩形边框（多层描边，效果更清晰）
        for offset in range(box_width):
            draw.rectangle(
                [(left - offset, top - offset), (right + offset, bottom + offset)],
                outline=color,
            )

        # 构建标签文字
        if res.distance is not None:
            confidence = max(0.0, 1.0 - res.distance / 1.0) * 100
            label = f"{res.name}  {confidence:.1f}%"
        else:
            label = f"{res.name}  (无库)"

        # 绘制标签背景
        try:
            bbox = draw.textbbox((left, top - font_size - 6), label, font=font)
        except AttributeError:
            # 旧版 Pillow 兼容
            w, h = draw.textsize(label, font=font)
            bbox = (left, top - h - 6, left + w + 4, top)

        draw.rectangle(bbox, fill=color)
        draw.text(
            (bbox[0] + 2, bbox[1] + 2),
            label,
            fill="white",
            font=font,
        )

    return out
