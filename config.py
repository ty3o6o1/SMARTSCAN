"""
SMARTSCAN - Merkezi Yapılandırma Dosyası

Bu modül, uygulama genelinde kullanılan klasör yollarını, görüntü işleme
algoritmalarının varsayılan parametrelerini, tarama modlarını ve modern
arayüz renk paletini tek bir yerde toplar.
"""

from pathlib import Path
from PIL import Image, ImageDraw

# =============================================================================
# UYGULAMA BİLGİLERİ
# =============================================================================
APP_NAME = "SMARTSCAN"
APP_SLOGAN = "Belgelerinizi saniyeler içinde dijitalleştirin"
APP_VERSION = "1.0.0"

# =============================================================================
# KLASÖR VE DOSYA YOLLARI
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLES_DIR = BASE_DIR / "samples"
OUTPUTS_DIR = BASE_DIR / "outputs"
DEMO_DIR = BASE_DIR / "demo"
LOGO_PATH = ASSETS_DIR / "logo.png"

# Desteklenen görüntü formatları
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")

# =============================================================================
# GÖRÜNTÜ DOĞRULAMA VE ÖLÇEKLEME SABİTLERİ
# =============================================================================
MIN_IMAGE_WIDTH = 100          # Çok küçük görüntülerde hatayı önlemek için alt sınır (piksel)
MIN_IMAGE_HEIGHT = 100         # Çok küçük görüntülerde hatayı önlemek için alt sınır (piksel)
PROCESSING_HEIGHT = 800        # Kenar/kontur tespiti için geçici çalışma yüksekliği (CPU hızı için)

# =============================================================================
# BELGE ALGILAMA VARSAYILAN PARAMETRELERİ
# =============================================================================
DEFAULT_BLUR_TYPE = "Gaussian"       # "Gaussian" veya "Median"
DEFAULT_BLUR_KERNEL = 5              # Tek sayı olmalıdır (3, 5, 7, 9, ...)
DEFAULT_CANNY_LOW = 75               # Canny alt eşik değeri
DEFAULT_CANNY_HIGH = 200             # Canny üst eşik değeri
MIN_DOCUMENT_AREA_RATIO = 0.15       # Belge, toplam görüntünün en az %8'ini kaplamalı
MAX_DOCUMENT_AREA_RATIO = 0.995      # Görüntünün tamamını sahte kontur olarak seçmeyi önler
POLY_EPSILON_FACTOR = 0.02           # cv2.approxPolyDP çokgen sadeleştirme katsayısı

# =============================================================================
# BELGE İYİLEŞTİRME VE EŞİKLEME PARAMETRELERİ
# =============================================================================
DEFAULT_THRESHOLD_METHOD = "Adaptive"  # "Adaptive" veya "Otsu"
DEFAULT_ADAPTIVE_BLOCK_SIZE = 21       # Tek sayı ve >= 3 olmalıdır
DEFAULT_ADAPTIVE_C = 10                 # Yerel ortalamadan çıkarılan sabit değer
DEFAULT_REMOVE_SHADOWS = True          # Morfolojik gölge giderme açık/kapalı
DEFAULT_MORPH_CLEAN = True             # İkili görüntüde küçük gürültüleri temizleme

# =============================================================================
# TARAMA MODLARI
# =============================================================================
SCAN_MODE_BW = "Siyah-Beyaz Belge"
SCAN_MODE_HIGH_CONTRAST = "Yüksek Kontrastlı Belge"
SCAN_MODE_GRAY = "Gri Tonlamalı"
SCAN_MODE_ORIGINAL = "Orijinal Renkli"

SCAN_MODES = [
    SCAN_MODE_BW,
    SCAN_MODE_HIGH_CONTRAST,
    SCAN_MODE_GRAY,
    SCAN_MODE_ORIGINAL,
]

# =============================================================================
# ARAYÜZ RENK PALETİ (MODERN SAAS AÇIK TEMA)
# =============================================================================
UI_COLORS = {
    "navy": "#0F172A",           # Ana koyu lacivert başlık rengi
    "primary": "#1E3A8A",        # Koyu lacivert vurgu
    "accent": "#2563EB",         # Canlı mavi aksiyon rengi
    "accent_light": "#EFF6FF",   # Açık mavi arka plan vurgusu
    "bg": "#F8FAFC",             # Ferah açık gri sayfa zemini
    "surface": "#FFFFFF",        # Temiz beyaz kart yüzeyi
    "border": "#E2E8F0",         # İnce kart kenarlığı
    "text": "#0F172A",           # Ana metin rengi
    "muted": "#64748B",          # İkincil açıklama metni
    "success": "#16A34A",        # Başarı bildirimi
    "warning": "#D97706",        # Uyarı bildirimi
    "error": "#DC2626",          # Hata bildirimi
}

# OpenCV çizim renkleri (BGR formatında)
CONTOUR_COLOR_BGR = (235, 99, 37)       # Mavi kontur çizgisi (#2563EB)
CORNER_COLOR_BGR = (74, 163, 22)        # Yeşil köşe noktaları (#16A34A)
MANUAL_CONTOUR_COLOR_BGR = (6, 119, 217)  # Turuncu manuel köşe çizgisi (#D97706)


def ensure_directories() -> None:
    """Gerekli proje klasörlerinin mevcut olmasını sağlar."""
    for folder in (ASSETS_DIR, SAMPLES_DIR, OUTPUTS_DIR, DEMO_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def ensure_logo_exists() -> Path:
    """
    assets/logo.png dosyası yoksa SMARTSCAN için modern, minimal bir
    uygulama logosu oluşturup kaydeder.
    """
    ensure_directories()
    if LOGO_PATH.exists():
        return LOGO_PATH

    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Lacivert yuvarlatılmış arka plan kartı
    draw.rounded_rectangle(
        [(12, 12), (244, 244)],
        radius=52,
        fill=(15, 23, 42, 255),
        outline=(37, 99, 235, 255),
        width=4,
    )

    # Ortada beyaz belge sayfası
    draw.rounded_rectangle(
        [(74, 52), (182, 204)],
        radius=12,
        fill=(248, 250, 252, 255),
    )

    # Belge üzerindeki metin çizgileri
    line_color = (203, 213, 225, 255)
    draw.rounded_rectangle([(92, 76), (146, 86)], radius=4, fill=(30, 58, 138, 255))
    draw.rounded_rectangle([(92, 100), (164, 108)], radius=4, fill=line_color)
    draw.rounded_rectangle([(92, 118), (156, 126)], radius=4, fill=line_color)
    draw.rounded_rectangle([(92, 152), (164, 160)], radius=4, fill=line_color)
    draw.rounded_rectangle([(92, 170), (142, 178)], radius=4, fill=line_color)

    # Mavi tarama lazer çizgisi
    draw.rounded_rectangle([(54, 133), (202, 141)], radius=4, fill=(37, 99, 235, 255))
    draw.rounded_rectangle([(62, 135), (194, 139)], radius=2, fill=(147, 197, 253, 255))

    # 4 köşe tarama kadrajı (viewfinder köşeleri)
    bracket_color = (96, 165, 250, 255)
    bw = 7
    # Sol üst
    draw.line([(54, 78), (54, 42), (90, 42)], fill=bracket_color, width=bw)
    # Sağ üst
    draw.line([(166, 42), (202, 42), (202, 78)], fill=bracket_color, width=bw)
    # Sol alt
    draw.line([(54, 178), (54, 214), (90, 214)], fill=bracket_color, width=bw)
    # Sağ alt
    draw.line([(166, 214), (202, 214), (202, 178)], fill=bracket_color, width=bw)

    img.save(LOGO_PATH, format="PNG")
    return LOGO_PATH


if __name__ == "__main__":
    logo = ensure_logo_exists()
    print(f"[OK] Klasörler kontrol edildi ve logo oluşturuldu: {logo}")