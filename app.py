"""
SMARTSCAN - Akıllı Belge Tarayıcı Arayüzü (app.py)

Klasik bilgisayarlı görü algoritmalarını (src/) modern, açık renkli ve
responsive bir SaaS arayüzü ile sunan Streamlit uygulamasıdır.
"""

from datetime import datetime
import hashlib
import io
from typing import Optional, Tuple
import zipfile

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from config import (
    ALLOWED_EXTENSIONS,
    APP_NAME,
    APP_SLOGAN,
    DEFAULT_ADAPTIVE_BLOCK_SIZE,
    DEFAULT_ADAPTIVE_C,
    DEFAULT_BLUR_KERNEL,
    DEFAULT_BLUR_TYPE,
    DEFAULT_CANNY_HIGH,
    DEFAULT_CANNY_LOW,
    DEFAULT_MORPH_CLEAN,
    DEFAULT_REMOVE_SHADOWS,
    DEFAULT_THRESHOLD_METHOD,
    SCAN_MODE_BW,
    SCAN_MODES,
    UI_COLORS,
    ensure_logo_exists,
)
from src.document_detection import draw_document_overlay
from src.enhancement import encode_image
from src.preprocessing import decode_image_bytes
from src.scanner import DocumentScanner, ScanParameters, ScanResult


# =============================================================================
# SAYFA YAPILANDIRMASI VE MODERN SAAS TEMA CSS
# =============================================================================
logo_path = ensure_logo_exists()
if logo_path.exists():
    with Image.open(logo_path) as _icon_file:
        page_icon = _icon_file.copy()
else:
    page_icon = "📄"

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_SLOGAN}",
    page_icon=page_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_saas_styles() -> None:
    """Açık gri/beyaz yüzeyler ve lacivert-mavi vurgularla modern SaaS görünümü."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {UI_COLORS["bg"]};
            color: {UI_COLORS["text"]};
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {UI_COLORS["surface"]};
            border-right: 1px solid {UI_COLORS["border"]};
        }}
        .hero-card {{
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
            border: 1px solid {UI_COLORS["border"]};
            border-radius: 16px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }}
        .brand-title {{
            font-size: 1.9rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {UI_COLORS["navy"]};
            margin: 0;
            line-height: 1.15;
        }}
        .brand-title span {{ color: {UI_COLORS["accent"]}; }}
        .brand-slogan {{
            font-size: 0.98rem;
            color: {UI_COLORS["muted"]};
            margin: 0.25rem 0 0 0;
        }}
        .brand-pill {{
            display: inline-block;
            background-color: {UI_COLORS["accent_light"]};
            color: {UI_COLORS["primary"]};
            border: 1px solid #BFDBFE;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            margin-top: 0.5rem;
        }}
        .step-card {{
            background-color: {UI_COLORS["surface"]};
            border: 1px solid {UI_COLORS["border"]};
            border-radius: 14px;
            padding: 1rem 1.15rem;
            height: 100%;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
        }}
        .step-num {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 26px;
            height: 26px;
            border-radius: 8px;
            background-color: {UI_COLORS["accent_light"]};
            color: {UI_COLORS["accent"]};
            font-weight: 700;
            font-size: 0.85rem;
            margin-bottom: 0.45rem;
        }}
        .step-title {{
            font-weight: 700;
            font-size: 0.95rem;
            color: {UI_COLORS["navy"]};
            margin-bottom: 0.2rem;
        }}
        .step-desc {{
            font-size: 0.85rem;
            color: {UI_COLORS["muted"]};
            margin: 0;
            line-height: 1.45;
        }}
        .status-box {{
            border-radius: 12px;
            padding: 0.8rem 1.1rem;
            margin: 0.6rem 0 1rem 0;
            font-size: 0.91rem;
            font-weight: 500;
            border: 1px solid transparent;
        }}
        .status-success {{ background: #F0FDF4; border-color: #BBF7D0; color: #166534; }}
        .status-warning {{ background: #FFFBEB; border-color: #FDE68A; color: #92400E; }}
        .status-error   {{ background: #FEF2F2; border-color: #FECACA; color: #991B1B; }}
        .panel-label {{
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {UI_COLORS["primary"]};
            margin-bottom: 0.35rem;
        }}
        div[data-testid="stImage"] img {{
            border-radius: 10px;
            border: 1px solid {UI_COLORS["border"]};
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.35rem;
            background-color: {UI_COLORS["surface"]};
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid {UI_COLORS["border"]};
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            padding: 0.42rem 0.95rem;
            font-weight: 600;
            color: {UI_COLORS["muted"]};
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {UI_COLORS["accent_light"]};
            color: {UI_COLORS["primary"]} !important;
        }}
        @media (max-width: 768px) {{
            .hero-card {{ padding: 1rem; }}
            .brand-title {{ font-size: 1.45rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# YARDIMCI GÖRÜNTÜ VE DURUM (SESSION STATE) FONKSİYONLARI
# =============================================================================
def to_rgb(image: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """OpenCV BGR/gri görüntüyü Streamlit ekranı için RGB formatına çevirir."""
    if image is None or image.size == 0:
        return None
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)


def corners_px_to_pct(corners: np.ndarray, shape: Tuple[int, int]) -> list:
    """Piksel köşe koordinatlarını [0-100] yüzdelik değerlere dönüştürür."""
    h, w = shape[:2]
    max_x = max(1, w - 1)
    max_y = max(1, h - 1)
    return [
        (round(float(x) / max_x * 100.0, 1), round(float(y) / max_y * 100.0, 1))
        for x, y in corners
    ]


def corners_pct_to_px(pct_list: list, shape: Tuple[int, int]) -> np.ndarray:
    """Yüzdelik köşe değerlerini [0-100] piksel koordinat dizisine (4x2) çevirir."""
    h, w = shape[:2]
    max_x = max(1, w - 1)
    max_y = max(1, h - 1)
    return np.array(
        [[px / 100.0 * max_x, py / 100.0 * max_y] for px, py in pct_list],
        dtype=np.float32,
    )


def build_split_comparison(
    before_img: np.ndarray, after_img: np.ndarray, split_pct: int
) -> np.ndarray:
    """Önce ve sonra görüntülerini seçilen yüzde çizgisinden dikey birleştirir."""
    before_rgb = (
        cv2.cvtColor(before_img, cv2.COLOR_GRAY2RGB)
        if before_img.ndim == 2
        else cv2.cvtColor(before_img[:, :, :3], cv2.COLOR_BGR2RGB)
    )
    after_rgb = (
        cv2.cvtColor(after_img, cv2.COLOR_GRAY2RGB)
        if after_img.ndim == 2
        else cv2.cvtColor(after_img[:, :, :3], cv2.COLOR_BGR2RGB)
    )

    th, tw = after_rgb.shape[:2]
    if before_rgb.shape[:2] != (th, tw):
        before_rgb = cv2.resize(before_rgb, (tw, th), interpolation=cv2.INTER_AREA)

    split_x = int(np.clip(round(tw * (split_pct / 100.0)), 1, max(1, tw - 1)))
    combined = after_rgb.copy()
    combined[:, :split_x] = before_rgb[:, :split_x]

    line_w = max(2, tw // 260)
    cv2.line(combined, (split_x, 0), (split_x, th), (37, 99, 235), line_w)
    cv2.circle(combined, (split_x, th // 2), max(8, tw // 60), (37, 99, 235), -1)
    cv2.circle(combined, (split_x, th // 2), max(4, tw // 120), (255, 255, 255), -1)

    font_scale = max(0.5, tw / 1000.0)
    thick = max(1, int(font_scale * 2))
    cv2.putText(
        combined, "ONCE", (16, max(28, int(36 * font_scale))),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 23, 42), thick + 2, cv2.LINE_AA,
    )
    cv2.putText(
        combined, "ONCE", (16, max(28, int(36 * font_scale))),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA,
    )
    right_x = max(16, tw - int(115 * font_scale))
    cv2.putText(
        combined, "SONRA", (right_x, max(28, int(36 * font_scale))),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 23, 42), thick + 2, cv2.LINE_AA,
    )
    cv2.putText(
        combined, "SONRA", (right_x, max(28, int(36 * font_scale))),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA,
    )
    return combined


def build_multipage_zip(pages: list, file_format: str = "png") -> bytes:
    """Çok sayfalı taramadaki tüm belgeleri tek bir ZIP arşivinde paketler."""
    buf = io.BytesIO()
    ext = "jpg" if file_format.lower() in ("jpg", "jpeg") else "png"
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, page in enumerate(pages, start=1):
            safe_name = DocumentScanner.sanitize_filename(page["name"])
            img_bytes = encode_image(page["image"], file_format=ext)
            zf.writestr(f"sayfa_{idx:02d}_{safe_name}.{ext}", img_bytes)
    return buf.getvalue()


def init_session_state() -> None:
    """Uygulama oturumu boyunca korunacak değişkenleri güvenli şekilde başlatır."""
    defaults = {
        "p_scan_mode": SCAN_MODE_BW,
        "p_blur_type": DEFAULT_BLUR_TYPE,
        "p_blur_kernel": DEFAULT_BLUR_KERNEL,
        "p_canny_low": DEFAULT_CANNY_LOW,
        "p_canny_high": DEFAULT_CANNY_HIGH,
        "p_thresh_method": DEFAULT_THRESHOLD_METHOD,
        "p_block_size": DEFAULT_ADAPTIVE_BLOCK_SIZE,
        "p_adaptive_c": DEFAULT_ADAPTIVE_C,
        "p_remove_shadows": DEFAULT_REMOVE_SHADOWS,
        "p_morph_clean": DEFAULT_MORPH_CLEAN,
        "uploader_epoch": 0,
        "last_uploaded_hash": None,
        "last_camera_hash": None,
        "active_image": None,
        "active_image_hash": None,
        "active_source_name": "smartscan_belge",
        "cached_geo_key": None,
        "cached_scan_result": None,
        "use_manual_corners": False,
        "active_manual_pct": None,
        "mc_tl_x": 8.0, "mc_tl_y": 8.0,
        "mc_tr_x": 92.0, "mc_tr_y": 8.0,
        "mc_br_x": 92.0, "mc_br_y": 92.0,
        "mc_bl_x": 8.0, "mc_bl_y": 92.0,
        "multipage_docs": [],
        "multipage_idx": 0,
        "scan_history": [],
        "toast_message": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_manual_sliders(pct_corners: list) -> None:
    """Manuel köşe kaydırıcılarını verilen 4 yüzdelik köşeye eşitler."""
    keys = [
        ("mc_tl_x", "mc_tl_y"),
        ("mc_tr_x", "mc_tr_y"),
        ("mc_br_x", "mc_br_y"),
        ("mc_bl_x", "mc_bl_y"),
    ]
    for (kx, ky), (vx, vy) in zip(keys, pct_corners):
        st.session_state[kx] = float(np.clip(vx, 0.0, 100.0))
        st.session_state[ky] = float(np.clip(vy, 0.0, 100.0))


def set_active_image(image: np.ndarray, img_hash: str, source_name: str) -> None:
    """Yeni seçilen görüntüyü aktif hale getirir ve geometri önbelleğini sıfırlar."""
    st.session_state["active_image"] = image
    st.session_state["active_image_hash"] = img_hash
    st.session_state["active_source_name"] = source_name
    st.session_state["cached_geo_key"] = None
    st.session_state["cached_scan_result"] = None
    st.session_state["use_manual_corners"] = False
    st.session_state["active_manual_pct"] = None


def cb_reset_settings() -> None:
    """Ayarlar panelindeki tüm parametreleri varsayılan değerlere döndürür."""
    st.session_state["p_scan_mode"] = SCAN_MODE_BW
    st.session_state["p_blur_type"] = DEFAULT_BLUR_TYPE
    st.session_state["p_blur_kernel"] = DEFAULT_BLUR_KERNEL
    st.session_state["p_canny_low"] = DEFAULT_CANNY_LOW
    st.session_state["p_canny_high"] = DEFAULT_CANNY_HIGH
    st.session_state["p_thresh_method"] = DEFAULT_THRESHOLD_METHOD
    st.session_state["p_block_size"] = DEFAULT_ADAPTIVE_BLOCK_SIZE
    st.session_state["p_adaptive_c"] = DEFAULT_ADAPTIVE_C
    st.session_state["p_remove_shadows"] = DEFAULT_REMOVE_SHADOWS
    st.session_state["p_morph_clean"] = DEFAULT_MORPH_CLEAN
    st.session_state["cached_geo_key"] = None
    st.session_state["toast_message"] = "Tüm tarama ayarları varsayılanlara sıfırlandı."


def cb_restart_workspace() -> None:
    """Aktif görüntüyü ve yükleyiciyi temizleyip yeni tarama için sıfırlar."""
    st.session_state["uploader_epoch"] += 1
    st.session_state["last_uploaded_hash"] = None
    st.session_state["last_camera_hash"] = None
    st.session_state["active_image"] = None
    st.session_state["active_image_hash"] = None
    st.session_state["active_source_name"] = "smartscan_belge"
    st.session_state["cached_geo_key"] = None
    st.session_state["cached_scan_result"] = None
    st.session_state["use_manual_corners"] = False
    st.session_state["active_manual_pct"] = None
    st.session_state["toast_message"] = "Çalışma alanı temizlendi. Yeni belge yükleyebilirsiniz."


def cb_apply_manual_corners() -> None:
    """Kaydırıcılardaki 4 köşeyi aktif manuel köşe olarak uygular."""
    pct = [
        (st.session_state["mc_tl_x"], st.session_state["mc_tl_y"]),
        (st.session_state["mc_tr_x"], st.session_state["mc_tr_y"]),
        (st.session_state["mc_br_x"], st.session_state["mc_br_y"]),
        (st.session_state["mc_bl_x"], st.session_state["mc_bl_y"]),
    ]
    st.session_state["active_manual_pct"] = pct
    st.session_state["use_manual_corners"] = True
    st.session_state["cached_geo_key"] = None
    st.session_state["toast_message"] = "Manuel köşeler uygulandı ve perspektif güncellendi."


def cb_back_to_auto_corners() -> None:
    """Manuel köşeyi kapatıp otomatik belge algılamaya geri döner."""
    st.session_state["use_manual_corners"] = False
    st.session_state["active_manual_pct"] = None
    st.session_state["cached_geo_key"] = None
    st.session_state["toast_message"] = "Otomatik belge algılama moduna dönüldü."


def cb_select_full_frame() -> None:
    """Tüm görüntü çerçevesini (0-100%) 4 köşe olarak seçip uygular."""
    full_pct = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    sync_manual_sliders(full_pct)
    st.session_state["active_manual_pct"] = full_pct
    st.session_state["use_manual_corners"] = True
    st.session_state["cached_geo_key"] = None
    st.session_state["toast_message"] = "Tüm görüntü çerçevesi seçildi."


def record_history(
    img_hash: str,
    source_name: str,
    original_img: np.ndarray,
    enhanced_img: np.ndarray,
    scan_mode: str,
    detected: bool,
) -> None:
    """Aynı oturumda taranan belgeleri kopya oluşturmadan geçmişe kaydeder."""
    entry = {
        "hash": img_hash,
        "name": source_name,
        "time": datetime.now().strftime("%H:%M:%S"),
        "mode": scan_mode,
        "detected": detected,
        "original": original_img.copy(),
        "enhanced": enhanced_img.copy(),
    }
    history = st.session_state["scan_history"]
    for idx, item in enumerate(history):
        if item["hash"] == img_hash:
            history[idx] = entry
            return
    history.insert(0, entry)
    st.session_state["scan_history"] = history[:15]


# =============================================================================
# ARAYÜZ BİLEŞENLERİ
# =============================================================================
def render_header() -> None:
    """Üst SMARTSCAN logo, başlık ve slogan kartını çizer."""
    with st.container():
        c_logo, c_text, c_meta = st.columns([0.9, 6.5, 2.6], vertical_alignment="center")
        with c_logo:
            if logo_path.exists():
                st.image(str(logo_path), width=74)
        with c_text:
            st.markdown(
                f"""
                <div class="hero-card" style="margin-bottom:0; padding:0.95rem 1.35rem;">
                    <p class="brand-title">SMART<span>SCAN</span></p>
                    <p class="brand-slogan">{APP_SLOGAN}</p>
                    <span class="brand-pill">Klasik Bilgisayarlı Görü • OpenCV • CPU</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_meta:
            m1, m2 = st.columns(2)
            m1.metric("Sayfalar", len(st.session_state["multipage_docs"]))
            m2.metric("Geçmiş", len(st.session_state["scan_history"]))
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)


def render_sidebar() -> ScanParameters:
    """Sol ayarlar panelini çizer ve güncel ScanParameters nesnesini döndürür."""
    with st.sidebar:
        st.markdown("### ⚙️ Tarama Ayarları")
        st.caption("Klasik görüntü işleme parametrelerini canlı olarak ayarlayın.")

        st.markdown('<div class="panel-label">Tarama Modu</div>', unsafe_allow_html=True)
        scan_mode = st.selectbox(
            "Çıktı Görünümü",
            options=SCAN_MODES,
            key="p_scan_mode",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="panel-label">Kenar ve Ön İşleme</div>', unsafe_allow_html=True)

        blur_type = st.radio(
            "Bulanıklaştırma Filtresi",
            options=["Gaussian", "Median"],
            horizontal=True,
            key="p_blur_type",
        )
        blur_kernel = st.select_slider(
            "Bulanıklaştırma Çekirdek Boyutu",
            options=[3, 5, 7, 9, 11],
            key="p_blur_kernel",
            help="Gürültüyü azaltır. Çok yüksek değerler ince kenarları silebilir.",
        )

        canny_low = st.slider("Canny Alt Eşik", min_value=10, max_value=200, step=5, key="p_canny_low")
        canny_high = st.slider("Canny Üst Eşik", min_value=50, max_value=350, step=5, key="p_canny_high")
        if canny_high <= canny_low:
            canny_high = canny_low + 10
            st.caption("⚠️ Üst eşik alt eşikten büyük olacak şekilde dengelendi.")

        st.divider()
        st.markdown('<div class="panel-label">İyileştirme ve Eşikleme</div>', unsafe_allow_html=True)

        remove_shadows = st.toggle(
            "Morfolojik Gölge Giderme",
            key="p_remove_shadows",
            help="Kâğıt üzerindeki ışık ve gölge dengesizliklerini azaltır.",
        )

        threshold_method = st.session_state["p_thresh_method"]
        adaptive_block = st.session_state["p_block_size"]
        adaptive_c = st.session_state["p_adaptive_c"]
        morph_clean = st.session_state["p_morph_clean"]

        if scan_mode == SCAN_MODE_BW:
            threshold_method = st.radio(
                "Eşikleme Yöntemi",
                options=["Adaptive", "Otsu"],
                horizontal=True,
                key="p_thresh_method",
            )
            if threshold_method == "Adaptive":
                adaptive_block = st.select_slider(
                    "Adaptive Threshold Blok Boyutu",
                    options=[7, 9, 11, 15, 21, 31, 41],
                    key="p_block_size",
                    help="Yerel eşik hesabında kullanılan komşuluk boyutu (tek sayı).",
                )
                adaptive_c = st.slider(
                    "Adaptive Threshold C Değeri",
                    min_value=-5,
                    max_value=20,
                    step=1,
                    key="p_adaptive_c",
                    help="Yüksek C değeri arka planı daha beyaz yapar, harfleri inceltir.",
                )
            morph_clean = st.toggle(
                "Morfolojik Gürültü Temizleme",
                key="p_morph_clean",
                help="Siyah-beyaz belgedeki küçük noktacık gürültülerini temizler.",
            )

        st.divider()
        c_btn1, c_btn2 = st.columns(2)
        c_btn1.button("Ayarları Sıfırla", on_click=cb_reset_settings, use_container_width=True)
        c_btn2.button("Yeni Belge", on_click=cb_restart_workspace, type="secondary", use_container_width=True)

    return ScanParameters(
        blur_type=blur_type,
        blur_kernel=blur_kernel,
        canny_low=canny_low,
        canny_high=canny_high,
        threshold_method=threshold_method,
        adaptive_block_size=adaptive_block,
        adaptive_c=adaptive_c,
        remove_shadows=remove_shadows,
        morph_clean=morph_clean,
        scan_mode=scan_mode,
    )


def render_input_section() -> None:
    """
    Görsel yükleme ve webcam yakalama bölümünü çizer.
    Dosya ve kamera hash'leri ayrı tutulduğu için Geçmişten belge açma ve
    iki sekme arası geçişlerde çakışma oluşmaz.
    """
    epoch = st.session_state["uploader_epoch"]
    tab_upload, tab_cam = st.tabs(["📁 Dosya Yükle (JPG / PNG)", "📷 Kamera ile Tara"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Belge fotoğrafını seçin veya sürükleyip bırakın",
            type=list(ALLOWED_EXTENSIONS),
            key=f"uploader_{epoch}",
            help="En iyi sonuç için belgeyi kontrastlı (ör. koyu) bir zemin üzerinde çekin.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            img_hash = hashlib.md5(raw_bytes).hexdigest()
            if img_hash != st.session_state["last_uploaded_hash"]:
                st.session_state["last_uploaded_hash"] = img_hash
                try:
                    decoded = decode_image_bytes(raw_bytes)
                    base_name = uploaded.name.rsplit(".", 1)[0]
                    set_active_image(decoded, img_hash, base_name)
                except ValueError as err:
                    st.error(f"Yüklenen dosya okunamadı: {err}")

    with tab_cam:
        st.caption("Belgeyi kameraya düz ve iyi aydınlatılmış şekilde tutun, ardından fotoğraf çekin.")
        cam_photo = st.camera_input(
            "Webcam ile Belge Yakala",
            key=f"camera_{epoch}",
            label_visibility="collapsed",
        )
        if cam_photo is not None:
            raw_bytes = cam_photo.getvalue()
            cam_hash = hashlib.md5(raw_bytes).hexdigest()
            if cam_hash != st.session_state["last_camera_hash"]:
                st.session_state["last_camera_hash"] = cam_hash
                try:
                    decoded = decode_image_bytes(raw_bytes)
                    stamp = datetime.now().strftime("%H%M%S")
                    set_active_image(decoded, cam_hash, f"webcam_belge_{stamp}")
                except ValueError as err:
                    st.error(f"Kamera görüntüsü okunamadı: {err}")


def render_onboarding_cards() -> None:
    """Henüz belge yüklenmediğinde kısa kullanım rehberini gösterir."""
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    cards = [
        ("1", "Görüntü Yükle veya Çek", "Bilgisayarınızdan JPG/PNG formatında belge seçin ya da kameranızı kullanarak anlık çekim yapın."),
        ("2", "Otomatik Algılama ve Düzeltme", "Canny kenar bulma, kontur analizi ve perspektif dönüşümü ile belgenizin 4 köşesi otomatik düzleştirilir."),
        ("3", "İyileştir, Karşılaştır ve İndir", "Siyah-beyaz, yüksek kontrast, gri veya renkli modları deneyin; manuel köşe düzeltin ve JPG/PNG indirin."),
    ]
    for col, (num, title, desc) in zip((c1, c2, c3), cards):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-num">{num}</div>
                    <div class="step-title">{title}</div>
                    <p class="step-desc">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def run_cached_scan(
    scanner: DocumentScanner, image: np.ndarray, params: ScanParameters
) -> ScanResult:
    """
    Kenar/kontur ve perspektif adımını önbellekler.
    Yalnızca tarama modu veya eşikleme değiştiğinde belge algılamayı tekrar
    çalıştırmaz; doğrudan düzleştirilmiş belge üzerinde hızlı iyileştirme yapar.
    """
    img_hash = st.session_state["active_image_hash"]
    manual_px: Optional[np.ndarray] = None
    manual_key = None

    if st.session_state["use_manual_corners"] and st.session_state["active_manual_pct"]:
        manual_px = corners_pct_to_px(st.session_state["active_manual_pct"], image.shape[:2])
        manual_key = tuple((round(x, 1), round(y, 1)) for x, y in st.session_state["active_manual_pct"])

    geo_key = (
        img_hash,
        params.blur_type,
        params.blur_kernel,
        params.canny_low,
        params.canny_high,
        manual_key,
    )

    cached: Optional[ScanResult] = st.session_state.get("cached_scan_result")
    if (
        cached is not None
        and st.session_state.get("cached_geo_key") == geo_key
        and cached.success
        and cached.warped_image is not None
    ):
        try:
            cached.enhanced_image = scanner.apply_enhancement(cached.warped_image, params)
            return cached
        except Exception:
            # Beklenmeyen bir durumda tam taramaya düş
            pass

    is_new_image = st.session_state.get("cached_geo_key") is None
    result = scanner.scan(image, params=params, manual_corners=manual_px)

    st.session_state["cached_geo_key"] = geo_key
    st.session_state["cached_scan_result"] = result

    if (
        is_new_image
        and not st.session_state["use_manual_corners"]
        and result.fallback_corners is not None
    ):
        sync_manual_sliders(corners_px_to_pct(result.fallback_corners, image.shape[:2]))

    return result


def render_download_and_actions(result: ScanResult) -> None:
    """Sonuç indirme, yerel kayıt, çok sayfalı ekleme ve sıfırlama çubuğu."""
    st.markdown("#### 💾 Belgeyi Kaydet ve Dışa Aktar")
    c_name, c_fmt, c_dl, c_save, c_add = st.columns(
        [2.6, 1.1, 1.8, 1.8, 2.0], vertical_alignment="bottom"
    )

    default_name = f"{st.session_state['active_source_name']}_taranmis"
    file_name = c_name.text_input(
        "Dosya Adı",
        value=default_name,
        key=f"fname_{st.session_state['active_image_hash']}",
    )
    clean_name = DocumentScanner.sanitize_filename(file_name)

    file_fmt = c_fmt.selectbox("Format", options=["PNG", "JPG"], index=0)
    ext = file_fmt.lower()
    mime = "image/jpeg" if ext == "jpg" else "image/png"
    encoded_bytes = encode_image(result.enhanced_image, file_format=ext)

    c_dl.download_button(
        label=f"⬇️ {file_fmt} İndir",
        data=encoded_bytes,
        file_name=f"{clean_name}.{ext}",
        mime=mime,
        type="primary",
        use_container_width=True,
    )

    if c_save.button("📁 outputs/ Kaydet", use_container_width=True):
        try:
            saved_path = DocumentScanner.save_output(
                result.enhanced_image, filename=clean_name, file_format=ext
            )
            st.success(f"Kaydedildi: `outputs/{saved_path.name}`")
        except OSError as err:
            st.error(f"Dosya diske kaydedilemedi: {err}")

    if c_add.button("📑 Sayfa Olarak Ekle", use_container_width=True):
        st.session_state["multipage_docs"].append(
            {
                "name": clean_name,
                "mode": st.session_state["p_scan_mode"],
                "time": datetime.now().strftime("%H:%M:%S"),
                "image": result.enhanced_image.copy(),
            }
        )
        new_count = len(st.session_state["multipage_docs"])
        st.session_state["multipage_idx"] = new_count - 1
        st.session_state["toast_message"] = f"Sayfa {new_count} çok sayfalı belgeye eklendi!"
        st.rerun()


def render_manual_corner_tab(image: np.ndarray) -> None:
    """Saf OpenCV + Streamlit ile çalışan canlı önizlemeli 4 köşe düzeltici."""
    st.markdown(
        "Otomatik algılama başarısız olduğunda veya köşeleri ince ayarlamak "
        "istediğinizde aşağıdaki 4 köşeyi yüzdelik olarak kaydırıp **Manuel Köşeleri Uygula** butonuna tıklayın."
    )

    col_preview, col_ctrl = st.columns([1.25, 1.0], gap="large")

    with col_ctrl:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.markdown("**1️⃣ Sol-Üst Köşe**")
            st.slider("X (%)", 0.0, 100.0, step=0.5, key="mc_tl_x")
            st.slider("Y (%)", 0.0, 100.0, step=0.5, key="mc_tl_y")
        with r1c2:
            st.markdown("**2️⃣ Sağ-Üst Köşe**")
            st.slider("X (%)", 0.0, 100.0, step=0.5, key="mc_tr_x")
            st.slider("Y (%)", 0.0, 100.0, step=0.5, key="mc_tr_y")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.markdown("**4️⃣ Sol-Alt Köşe**")
            st.slider("X (%)", 0.0, 100.0, step=0.5, key="mc_bl_x")
            st.slider("Y (%)", 0.0, 100.0, step=0.5, key="mc_bl_y")
        with r2c2:
            st.markdown("**3️⃣ Sağ-Alt Köşe**")
            st.slider("X (%)", 0.0, 100.0, step=0.5, key="mc_br_x")
            st.slider("Y (%)", 0.0, 100.0, step=0.5, key="mc_br_y")

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        b1.button("✅ Manuel Köşeleri Uygula", on_click=cb_apply_manual_corners, type="primary", use_container_width=True)
        b2.button("🔄 Otomatiğe Dön", on_click=cb_back_to_auto_corners, use_container_width=True)
        b3.button("⬜ Tüm Çerçeve", on_click=cb_select_full_frame, use_container_width=True)

    live_pct = [
        (st.session_state["mc_tl_x"], st.session_state["mc_tl_y"]),
        (st.session_state["mc_tr_x"], st.session_state["mc_tr_y"]),
        (st.session_state["mc_br_x"], st.session_state["mc_br_y"]),
        (st.session_state["mc_bl_x"], st.session_state["mc_bl_y"]),
    ]
    preview_px = corners_pct_to_px(live_pct, image.shape[:2])
    preview_img = draw_document_overlay(image, preview_px, is_manual=True)

    with col_preview:
        st.markdown('<div class="panel-label">Canlı Köşe Önizleme</div>', unsafe_allow_html=True)
        st.image(to_rgb(preview_img), use_container_width=True)


def render_comparison_tab(result: ScanResult) -> None:
    """Önce / Sonra karşılaştırmasını perde kaydırıcı veya yan yana sunar."""
    c_opt1, c_opt2 = st.columns([1.2, 1.2])
    view_type = c_opt1.radio(
        "Karşılaştırma Stili",
        options=["Kaydırıcılı Perde (Önce / Sonra)", "Yan Yana Görünüm"],
        horizontal=True,
    )
    ref_choice = c_opt2.radio(
        "Karşılaştırma Referansı",
        options=["Düzleştirilmiş Orijinal ↔ Taranmış", "Ham Fotoğraf ↔ Taranmış"],
        horizontal=True,
    )

    before_img = (
        result.warped_image
        if ref_choice.startswith("Düzleştirilmiş")
        else result.original_image
    )
    after_img = result.enhanced_image

    if view_type.startswith("Kaydırıcılı"):
        split_val = st.slider("Karşılaştırma Çizgisini Kaydırın (%)", min_value=5, max_value=95, value=50)
        merged = build_split_comparison(before_img, after_img, split_val)
        st.image(merged, use_container_width=True)
    else:
        col_l, col_r = st.columns(2, gap="medium")
        with col_l:
            st.markdown('<div class="panel-label">Önce (Referans)</div>', unsafe_allow_html=True)
            st.image(to_rgb(before_img), use_container_width=True)
        with col_r:
            st.markdown('<div class="panel-label">Sonra (İşlenmiş Belge)</div>', unsafe_allow_html=True)
            st.image(to_rgb(after_img), use_container_width=True)


def render_pipeline_steps_tab(result: ScanResult) -> None:
    """Klasik görüntü işleme adımlarını ara çıktıları ve açıklamalarıyla gösterir."""
    st.caption(
        "Her adım gerçek OpenCV fonksiyonlarıyla CPU üzerinde hesaplanır ve ara çıktıları aşağıda gösterilir."
    )

    steps = [
        ("1. Gri Tonlama (cvtColor)", result.gray_image, "3 kanallı BGR görüntü tek kanallı yoğunluk matrisine dönüştürülür."),
        ("2. Bulanıklaştırma (Blur)", result.blurred_image, "Yüksek frekanslı gürültüler azaltılarak sahte kenarlar önlenir."),
        ("3. Canny Kenar Algılama", result.edges_image, "Gradyan eşikleme ile belgenin belirgin dış sınırları çıkarılır."),
        ("4. Morfolojik Kenar Kapama", result.closed_edges_image, "MORPH_CLOSE ile kenarlardaki küçük kopukluklar birleştirilir."),
        ("5. Kontur ve 4 Köşe Tespiti", result.overlay_image, "Alana göre sıralı konturlardan 4 köşeli belge sınırı belirlenir."),
        ("6. Perspektif Düzeltme", result.warped_image, "getPerspectiveTransform + warpPerspective ile kuşbakışı dikdörtgen elde edilir."),
    ]

    for row_start in range(0, len(steps), 3):
        cols = st.columns(3, gap="medium")
        for col, (title, img, desc) in zip(cols, steps[row_start : row_start + 3]):
            with col:
                st.markdown(f"**{title}**")
                if img is not None:
                    st.image(to_rgb(img), use_container_width=True)
                st.caption(desc)


def render_multipage_and_history_tab() -> None:
    """Çok sayfalı belge yönetimi ve aynı oturumdaki tarama geçmişini sunar."""
    sub_multi, sub_hist = st.tabs(["📑 Çok Sayfalı Belge", "🕒 Oturum Tarama Geçmişi"])

    with sub_multi:
        pages = st.session_state["multipage_docs"]
        if not pages:
            st.info(
                "Henüz çok sayfalı belgeye sayfa eklenmedi. Bir belgeyi taradıktan sonra "
                "**📑 Sayfa Olarak Ekle** butonuna tıklayarak birden fazla sayfayı burada toplayabilirsiniz."
            )
        else:
            st.session_state["multipage_idx"] = int(
                np.clip(st.session_state["multipage_idx"], 0, len(pages) - 1)
            )
            idx = st.session_state["multipage_idx"]
            current = pages[idx]

            nav1, nav2, nav3, nav4, nav5 = st.columns([1.2, 2.2, 1.2, 1.5, 1.8])
            if nav1.button("⬅️ Önceki", disabled=(idx == 0), use_container_width=True):
                st.session_state["multipage_idx"] = max(0, idx - 1)
                st.rerun()

            selected_num = nav2.selectbox(
                "Sayfa Seç",
                options=list(range(1, len(pages) + 1)),
                index=idx,
                format_func=lambda n: f"Sayfa {n} / {len(pages)} — {pages[n-1]['name']}",
                label_visibility="collapsed",
            )
            if selected_num - 1 != idx:
                st.session_state["multipage_idx"] = selected_num - 1
                st.rerun()

            if nav3.button("Sonraki ➡️", disabled=(idx >= len(pages) - 1), use_container_width=True):
                st.session_state["multipage_idx"] = min(len(pages) - 1, idx + 1)
                st.rerun()

            if nav4.button("🗑️ Sayfayı Sil", use_container_width=True):
                pages.pop(idx)
                st.session_state["multipage_idx"] = max(0, idx - 1)
                st.rerun()

            zip_bytes = build_multipage_zip(pages, file_format="png")
            nav5.download_button(
                "📦 Tümünü ZIP İndir",
                data=zip_bytes,
                file_name=f"SMARTSCAN_{len(pages)}_sayfa.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True,
            )

            c_img, c_info = st.columns([2.2, 1.0], gap="large")
            with c_img:
                st.image(to_rgb(current["image"]), use_container_width=True)
            with c_info:
                st.markdown(f"**Sayfa {idx + 1} / {len(pages)}**")
                st.write(f"**Ad:** {current['name']}")
                st.write(f"**Tarama Modu:** {current['mode']}")
                st.write(f"**Eklenme Saati:** {current['time']}")
                h, w = current["image"].shape[:2]
                st.write(f"**Çözünürlük:** {w} × {h} px")

                st.download_button(
                    "⬇️ Bu Sayfayı PNG İndir",
                    data=encode_image(current["image"], "png"),
                    file_name=f"sayfa_{idx+1}_{current['name']}.png",
                    mime="image/png",
                    use_container_width=True,
                )
                if st.button("🧹 Tüm Sayfaları Temizle", use_container_width=True):
                    st.session_state["multipage_docs"] = []
                    st.session_state["multipage_idx"] = 0
                    st.rerun()

    with sub_hist:
        history = st.session_state["scan_history"]
        if not history:
            st.info("Bu oturumda henüz taranmış bir belge bulunmuyor.")
        else:
            if st.button("🧹 Geçmişi Temizle"):
                st.session_state["scan_history"] = []
                st.rerun()

            cols = st.columns(3, gap="medium")
            for i, item in enumerate(history):
                with cols[i % 3]:
                    st.image(to_rgb(item["enhanced"]), use_container_width=True)
                    badge = "✅ Otomatik" if item["detected"] else "🟡 Manuel/Çerçeve"
                    st.caption(f"**{item['name']}** • {item['mode']} • {item['time']} • {badge}")
                    b_load, b_dl = st.columns(2)
                    if b_load.button("Aç", key=f"hist_open_{i}", use_container_width=True):
                        set_active_image(item["original"].copy(), item["hash"], item["name"])
                        st.session_state["toast_message"] = f"Geçmişten yüklendi: {item['name']}"
                        st.rerun()
                    b_dl.download_button(
                        "PNG",
                        data=encode_image(item["enhanced"], "png"),
                        file_name=f"{item['name']}_taranmis.png",
                        mime="image/png",
                        key=f"hist_dl_{i}",
                        use_container_width=True,
                    )


# =============================================================================
# ANA UYGULAMA AKIŞI
# =============================================================================
def main() -> None:
    apply_saas_styles()
    init_session_state()

    if st.session_state.get("toast_message"):
        st.toast(st.session_state["toast_message"], icon="✨")
        st.session_state["toast_message"] = None

    params = render_sidebar()
    render_header()
    render_input_section()

    active_image: Optional[np.ndarray] = st.session_state.get("active_image")
    if active_image is None:
        render_onboarding_cards()
        if st.session_state["multipage_docs"] or st.session_state["scan_history"]:
            st.divider()
            render_multipage_and_history_tab()
        return

    scanner = DocumentScanner()
    result = run_cached_scan(scanner, active_image, params)

    icon_map = {"success": "✅", "warning": "⚠️", "error": "❌"}
    css_map = {"success": "status-success", "warning": "status-warning", "error": "status-error"}
    st.markdown(
        f"""
        <div class="status-box {css_map.get(result.status_level, 'status-warning')}">
            {icon_map.get(result.status_level, 'ℹ️')} {result.status_message}
            &nbsp;•&nbsp; <strong>Süre:</strong> {result.processing_time_ms:.1f} ms
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Manuel köşe geçersizse kullanıcıyı kilitleme; düzeltme ekranını açık tut
    if not result.success or result.enhanced_image is None:
        if result.used_manual_corners:
            st.button("🔄 Otomatik Algılamaya Dön", on_click=cb_back_to_auto_corners, type="primary")
            st.divider()
            render_manual_corner_tab(active_image)
        else:
            st.button("🔄 Yeni Belge ile Başla", on_click=cb_restart_workspace, type="primary")
        return

    record_history(
        img_hash=st.session_state["active_image_hash"],
        source_name=st.session_state["active_source_name"],
        original_img=result.original_image,
        enhanced_img=result.enhanced_image,
        scan_mode=params.scan_mode,
        detected=result.document_detected,
    )

    t_work, t_manual, t_compare, t_steps, t_pages = st.tabs(
        [
            "🖥️ Tarama Çalışma Alanı",
            "📐 Manuel Köşe Düzeltme",
            "↔️ Önce / Sonra Karşılaştır",
            "🔬 İşlem Adımları",
            f"📑 Çok Sayfalı ({len(st.session_state['multipage_docs'])}) & Geçmiş",
        ]
    )

    with t_work:
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            head_l, tog_l = st.columns([2, 1.3], vertical_alignment="center")
            head_l.markdown(
                '<div class="panel-label">Orijinal Görüntü ve Algılanan Köşeler</div>',
                unsafe_allow_html=True,
            )
            show_overlay = tog_l.toggle("Köşeleri Göster", value=True)
            display_left = result.overlay_image if show_overlay else result.original_image
            st.image(to_rgb(display_left), use_container_width=True)
            oh, ow = result.original_image.shape[:2]
            st.caption(f"Girdi boyutu: {ow} × {oh} px")

        with col_right:
            st.markdown(
                f'<div class="panel-label">İşlenmiş Belge ({params.scan_mode})</div>',
                unsafe_allow_html=True,
            )
            st.image(to_rgb(result.enhanced_image), use_container_width=True)
            eh, ew = result.enhanced_image.shape[:2]
            st.caption(f"Çıktı boyutu: {ew} × {eh} px")

        st.divider()
        render_download_and_actions(result)

    with t_manual:
        render_manual_corner_tab(active_image)

    with t_compare:
        render_comparison_tab(result)

    with t_steps:
        render_pipeline_steps_tab(result)

    with t_pages:
        render_multipage_and_history_tab()


if __name__ == "__main__":
    main()