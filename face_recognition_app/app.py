"""
app.py - 人脸检测与识别 Web 应用
运行: streamlit run app.py
"""
import io
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from src.face_core import KnownFaceDB, detect_and_recognize, draw_results, load_known_faces

st.set_page_config(
    page_title="人脸检测与识别",
    page_icon="🎭",
    layout="wide",
)

st.markdown("""
<style>
* { font-family: 'Microsoft YaHei', 'PingFang SC', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #0f0c29 100%); }
h1, h2, h3 { color: #a78bfa; }
.metric-card { 
    background: rgba(255,255,255,0.05); 
    border: 1px solid rgba(255,255,255,0.1); 
    border-radius: 12px; 
    padding: 1.2rem; 
    text-align: center;
}
.metric-value { font-size: 2.2rem; font-weight: bold; color: #a78bfa; }
.metric-label { font-size: 0.9rem; color: rgba(255,255,255,0.6); margin-top: 0.5rem; }
.face-card {
    background: rgba(255,255,255,0.05);
    border-left: 4px solid #a78bfa;
    border-radius: 8px;
    padding: 1rem;
    margin: 0.8rem 0;
}
.confidence-bar {
    background: rgba(255,255,255,0.1);
    border-radius: 999px;
    height: 8px;
    margin: 0.5rem 0;
    overflow: hidden;
}
.confidence-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.3s;
}
.conf-high { background: #34d399; }
.conf-mid { background: #fbbf24; }
.conf-low { background: #f87171; }
</style>
""", unsafe_allow_html=True)

ROOT_DIR = Path(__file__).parent
KNOWN_DIR = ROOT_DIR / "known_faces"
SAMPLE_DIR = ROOT_DIR / "sample_images"

@st.cache_resource
def load_db():
    return load_known_faces(str(KNOWN_DIR))

def bytes_from_image(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def get_conf_color(conf):
    """根据置信度返回颜色类名"""
    if conf >= 75:
        return "conf-high"
    elif conf >= 50:
        return "conf-mid"
    return "conf-low"

def get_conf_text(conf):
    """根据置信度返回评价文本"""
    if conf >= 85:
        return "非常高"
    elif conf >= 70:
        return "高"
    elif conf >= 50:
        return "中等"
    elif conf >= 30:
        return "低"
    return "很低"

# ── 侧边栏 ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 参数设置")
    
    model = st.radio(
        "检测模型",
        ["hog", "cnn"],
        index=0,
        help="hog: CPU 快速 | cnn: GPU 精准（需 CUDA）"
    )
    
    tolerance = st.slider(
        "识别容差",
        min_value=0.3,
        max_value=0.8,
        value=0.55,
        step=0.01,
        help="越小越严格，推荐 0.50~0.60"
    )
    
    st.divider()
    st.subheader("📁 已知人脸库")
    
    db = load_db()
    if db.is_empty():
        st.warning("⚠️ 人脸库为空\n\n请在 `known_faces/` 目录中放入命名图片（文件名即为身份标签）")
    else:
        st.success(f"✅ 已加载 **{len(db.names)}** 位已知人脸")
        with st.expander("👥 查看名单"):
            for i, name in enumerate(db.names, 1):
                st.text(f"{i}. {name}")

# ── 主标题 ──────────────────────────────────────────────────────────────────
st.title("🎭 人脸检测与识别系统")
st.caption("基于 face_recognition (dlib) · 128 维特征编码 · 实时比对")

# ── 图片上传 ────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📤 上传图片", "🖼️ 示例图片"])

image = None
img_name = ""

with tab1:
    uploaded = st.file_uploader(
        "选择图片（JPG / PNG / BMP / WEBP）",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed"
    )
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        img_name = uploaded.name

with tab2:
    valid = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    samples = [f for f in sorted(SAMPLE_DIR.glob("*")) if f.suffix.lower() in valid]
    if samples:
        choice = st.selectbox(
            "选择示例图片",
            [f.name for f in samples],
            label_visibility="collapsed"
        )
        if choice:
            image = Image.open(SAMPLE_DIR / choice).convert("RGB")
            img_name = choice
    else:
        st.info("📁 暂无示例图片，请向 `sample_images/` 目录添加图片")

# ── 检测按钮 ────────────────────────────────────────────────────────────────
if image:
    col_btn, col_info = st.columns([1, 4])
    with col_btn:
        detect_btn = st.button("🔍 开始检测", use_container_width=True)
    with col_info:
        w, h = image.size
        st.caption(f"📐 图片尺寸: {w} × {h} 像素")
else:
    detect_btn = False
    st.info("👆 请先上传或选择一张图片")

# ── 检测与结果展示 ──────────────────────────────────────────────────────────
if detect_btn and image:
    with st.spinner("⏳ 正在检测人脸..."):
        try:
            results = detect_and_recognize(
                image,
                known_db=db,
                model=model,
                tolerance=tolerance
            )
        except Exception as e:
            st.error(f"❌ 检测出错: {e}")
            results = []

    st.divider()

    # ── 统计信息 ────────────────────────────────────────────────────────────
    n_total = len(results)
    n_known = sum(1 for r in results if r.name != "Unknown")
    n_unknown = n_total - n_known
    
    # 计算平均置信度（所有人脸，包括未识别的）
    avg_conf = 0
    if n_total > 0:
        # 对所有人脸计算置信度：distance 越小，置信度越高
        confs = []
        for r in results:
            if r.distance is not None:
                # 置信度 = (1 - distance) * 100，范围 0~100
                conf = max(0, min(100, (1 - r.distance) * 100))
                confs.append(conf)
        avg_conf = sum(confs) / len(confs) if confs else 0

    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{n_total}</div>
            <div class="metric-label">检测到的人脸</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #34d399;">{n_known}</div>
            <div class="metric-label">已识别</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #f87171;">{n_unknown}</div>
            <div class="metric-label">未知人脸</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        conf_text = get_conf_text(avg_conf) if n_known > 0 else "无"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #60a5fa;">{avg_conf:.1f}%</div>
            <div class="metric-label">平均置信度 ({conf_text})</div>
        </div>
        """, unsafe_allow_html=True)

    # ── 结果展示 ────────────────────────────────────────────────────────────
    if n_total == 0:
        st.warning("⚠️ 未检测到任何人脸，请尝试更换图片或调整参数")
        st.image(image, caption="原始图片", use_container_width=True)
    else:
        annotated = draw_results(image, results)
        
        col_orig, col_anno = st.columns(2)
        with col_orig:
            st.image(image, caption="原始图片", use_container_width=True)
        with col_anno:
            st.image(annotated, caption="检测结果", use_container_width=True)

        st.download_button(
            "⬇️ 下载标注图片",
            bytes_from_image(annotated),
            f"annotated_{img_name or 'result'}.png",
            "image/png",
            use_container_width=True
        )

        # ── 逐人脸详情 ──────────────────────────────────────────────────────
        st.subheader("📋 各人脸详情")
        
        for idx, res in enumerate(results, 1):
            top, right, bottom, left = res.location
            
            # 裁剪人脸缩略图
            pad = 10
            crop = image.crop((
                max(0, left - pad),
                max(0, top - pad),
                min(image.width, right + pad),
                min(image.height, bottom + pad),
            ))
            thumb = crop.resize((100, 100), Image.LANCZOS)
            
            # 计算置信度（所有人脸都有 distance，包括 Unknown）
            is_known = res.name != "Unknown"
            if res.distance is not None:
                # 置信度 = (1 - distance) * 100，范围 0~100
                conf = max(0, min(100, (1 - res.distance) * 100))
                conf_level = get_conf_text(conf)
                conf_class = get_conf_color(conf)
                dist_text = f"{res.distance:.4f}"
            else:
                # 库为空时，显示"无库"
                conf = 0
                conf_level = "无库"
                conf_class = "conf-low"
                dist_text = "无库"
            
            # 人脸卡片
            col_thumb, col_info = st.columns([1, 4])
            
            with col_thumb:
                st.image(thumb, width=100, caption=f"人脸 #{idx}")
            
            with col_info:
                st.markdown(f"""
                <div class="face-card">
                    <div style="font-size: 1.1rem; font-weight: bold; color: #a78bfa;">
                        人脸 #{idx}: <span style="color: {'#34d399' if is_known else '#f87171'};">{res.name}</span>
                    </div>
                    <div style="font-size: 0.9rem; color: rgba(255,255,255,0.7); margin: 0.5rem 0;">
                        {'✅ 已识别' if is_known else '❓ 未知人脸'}
                    </div>
                """, unsafe_allow_html=True)
                
                # 显示置信度信息（所有人脸都显示）
                st.markdown(f"""
                <div style="margin: 0.8rem 0;">
                    <div style="font-size: 0.85rem; color: rgba(255,255,255,0.6);">
                        置信度: <span style="color: #a78bfa; font-weight: bold;">{conf:.1f}%</span> ({conf_level})
                    </div>
                    <div class="confidence-bar">
                        <div class="confidence-fill {conf_class}" style="width: {min(conf, 100):.1f}%;"></div>
                    </div>
                    <div style="font-size: 0.8rem; color: rgba(255,255,255,0.5);">
                        特征距离: {dist_text}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                st.caption(f"📍 位置: ({left}, {top}) → ({right}, {bottom})")
                st.markdown("</div>", unsafe_allow_html=True)

# ── 使用说明 ────────────────────────────────────────────────────────────────
if image is None:
    st.divider()
    st.subheader("💡 使用说明")
    
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.markdown("""
        **① 准备人脸库**
        
        在 `known_faces/` 目录中放入命名图片：
        - 文件名即为身份标签
        - 例如: `张三.jpg` → 识别为「张三」
        - 建议每张图片只含一张清晰人脸
        """)
    
    with c2:
        st.markdown("""
        **② 上传或选择图片**
        
        支持格式:
        - JPG / JPEG
        - PNG
        - BMP
        - WEBP
        
        可包含多张人脸
        """)
    
    with c3:
        st.markdown("""
        **③ 点击检测按钮**
        
        系统将:
        1. 定位所有人脸
        2. 提取 128 维特征
        3. 与人脸库比对
        4. 输出识别结果
        """)
