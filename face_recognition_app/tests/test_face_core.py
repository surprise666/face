"""
tests/test_face_core.py

基础单元测试：确保 face_core 模块可正常导入并运行核心逻辑。
运行方式：
    pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.face_core import (
    FaceResult,
    KnownFaceDB,
    detect_and_recognize,
    draw_results,
    load_known_faces,
)


# ── 辅助函数 ─────────────────────────────────────────────────────────────────

def _blank_image(width: int = 256, height: int = 256) -> Image.Image:
    """生成纯白 RGB 图像（不含人脸，用于测试空结果路径）"""
    return Image.fromarray(np.full((height, width, 3), 255, dtype=np.uint8))


def _dummy_result() -> FaceResult:
    """构造一个假的 FaceResult 用于绘图测试"""
    return FaceResult(
        location=(50, 150, 150, 50),
        encoding=np.zeros(128, dtype=np.float64),
        name="TestPerson",
        distance=0.3,
    )


# ── 测试：数据结构 ────────────────────────────────────────────────────────────

class TestKnownFaceDB:
    def test_empty_db(self):
        db = KnownFaceDB()
        assert db.is_empty() is True

    def test_nonempty_db(self):
        db = KnownFaceDB(
            encodings=[np.zeros(128)],
            names=["Alice"],
        )
        assert db.is_empty() is False
        assert len(db.names) == 1


class TestFaceResult:
    def test_default_name(self):
        res = FaceResult(location=(0, 10, 10, 0), encoding=np.zeros(128))
        assert res.name == "Unknown"
        assert res.distance is None

    def test_custom_name(self):
        res = FaceResult(
            location=(0, 10, 10, 0),
            encoding=np.zeros(128),
            name="Bob",
            distance=0.42,
        )
        assert res.name == "Bob"
        assert pytest.approx(res.distance, abs=1e-6) == 0.42


# ── 测试：load_known_faces ───────────────────────────────────────────────────

class TestLoadKnownFaces:
    def test_nonexistent_dir(self, tmp_path):
        """不存在的目录应返回空库，不抛出异常"""
        db = load_known_faces(tmp_path / "no_such_dir")
        assert db.is_empty()

    def test_empty_dir(self, tmp_path):
        """空目录应返回空库"""
        db = load_known_faces(tmp_path)
        assert db.is_empty()

    def test_skips_non_image(self, tmp_path):
        """非图片文件应被忽略"""
        (tmp_path / "readme.txt").write_text("hello")
        db = load_known_faces(tmp_path)
        assert db.is_empty()


# ── 测试：detect_and_recognize（无人脸图像）────────────────────────────────────

class TestDetectAndRecognize:
    def test_blank_image_returns_empty(self):
        img = _blank_image()
        results = detect_and_recognize(img, known_db=None, model="hog")
        assert isinstance(results, list)
        assert len(results) == 0

    def test_returns_list(self):
        img = _blank_image()
        results = detect_and_recognize(img)
        assert isinstance(results, list)


# ── 测试：draw_results ────────────────────────────────────────────────────────

class TestDrawResults:
    def test_empty_results_returns_image(self):
        img = _blank_image()
        out = draw_results(img, [])
        assert isinstance(out, Image.Image)
        assert out.size == img.size

    def test_does_not_modify_original(self):
        img = _blank_image()
        original_px = list(img.getdata())
        draw_results(img, [_dummy_result()])
        assert list(img.getdata()) == original_px

    def test_with_dummy_result(self):
        img = _blank_image(300, 300)
        out = draw_results(img, [_dummy_result()])
        assert isinstance(out, Image.Image)
