"""
SMARTSCAN - Belge Görüntüsü İyileştirme Modülü (enhancement.py)

Düzleştirilmiş belge görüntüsünü profesyonel taranmış belge görünümüne
dönüştüren klasik görüntü işleme yöntemlerini içerir:
1. Morfolojik arka plan tahmini ile gölge giderme (cv2.dilate + cv2.medianBlur + cv2.divide)
2. Adaptif eşikleme (cv2.adaptiveThreshold) ve Otsu eşikleme (cv2.THRESH_OTSU)
3. Morfolojik gürültü temizleme (cv2.morphologyEx)
4. 4 farklı tarama modu:
   - Orijinal Renkli
   - Siyah-Beyaz Belge
   - Gri Tonlamalı
   - Yüksek Kontrastlı Belge
5. İndirme/kayıt için JPG ve PNG kodlama
"""

import cv2
import numpy as np

from config import (
    DEFAULT_ADAPTIVE_BLOCK_SIZE,
    DEFAULT_ADAPTIVE_C,
    DEFAULT_BLUR_KERNEL,
    DEFAULT_BLUR_TYPE,
    DEFAULT_MORPH_CLEAN,
    DEFAULT_REMOVE_SHADOWS,
    DEFAULT_THRESHOLD_METHOD,
    SCAN_MODE_BW,
    SCAN_MODE_GRAY,
    SCAN_MODE_HIGH_CONTRAST,
    SCAN_MODE_ORIGINAL,
)
from src.preprocessing import apply_blur, ensure_odd_kernel, to_grayscale


def remove_shadows_gray(gray_image: np.ndarray) -> np.ndarray:
    """
    Tek kanallı (gri) belge görüntüsündeki düzensiz ışık ve gölgeleri
    morfolojik arka plan tahmini (flat-field illumination correction) ile giderir.

    Nasıl çalışır?
    1. Genişletme (dilate): Parlak kâğıt piksellerini genişleterek koyu metinleri bastırır.
    2. Medyan bulanıklaştırma (21x21): Yalnızca ışık/gölge dağılımını içeren
       pürüzsüz bir arka plan haritası üretir.
    3. Bölme (cv2.divide): Orijinal görüntüyü bu ışık haritasına bölerek gölgeli
       kâğıt alanlarını beyaz seviyeye dengeler, metinleri korur.
    """
    dilated = cv2.dilate(gray_image, np.ones((7, 7), np.uint8))
    background = cv2.medianBlur(dilated, 21)

    # Sıfıra bölünme riskini önlemek için arka plan alt sınırını 1 yap
    safe_bg = np.maximum(background, 1).astype(np.uint8)
    normalized = cv2.divide(gray_image, safe_bg, scale=255)
    return normalized


def remove_shadows_color(bgr_image: np.ndarray) -> np.ndarray:
    """
    Renkli belge görüntüsünde renk tonlarını bozmadan gölgeleri azaltır.
    4 kanallı BGRA görüntü gelirse önce 3 kanallı BGR'ye indirger.
    """
    if bgr_image.ndim == 2:
        return remove_shadows_gray(bgr_image)

    if bgr_image.shape[2] == 4:
        bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGRA2BGR)
    elif bgr_image.shape[2] == 1:
        return remove_shadows_gray(bgr_image[:, :, 0])

    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    l_cleaned = remove_shadows_gray(l_channel)
    l_blended = cv2.addWeighted(l_cleaned, 0.75, l_channel, 0.25, 0)

    merged_lab = cv2.merge((l_blended, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def apply_adaptive_threshold(
    gray_image: np.ndarray,
    block_size: int = DEFAULT_ADAPTIVE_BLOCK_SIZE,
    c_value: int = DEFAULT_ADAPTIVE_C,
) -> np.ndarray:
    """
    Görüntünün her yerel bölgesi için ayrı eşik değeri hesaplar.
    Gölgeli veya dengesiz aydınlatılmış belgelerde global eşiklemeden
    çok daha okunaklı siyah-beyaz metin verir.
    """
    block = ensure_odd_kernel(block_size, min_value=3)
    return cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block,
        int(c_value),
    )


def apply_otsu_threshold(gray_image: np.ndarray) -> np.ndarray:
    """
    Otsu yöntemiyle görüntünün histogramından sınıf içi varyansı en aza
    indiren optimum global eşik değerini otomatik belirleyip ikili görüntü üretir.
    """
    _, binary = cv2.threshold(
        gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def clean_binary_document(binary_image: np.ndarray) -> np.ndarray:
    """
    Siyah-beyaz (beyaz zemin üzerine siyah metin) belgedeki küçük siyah
    noktacık gürültülerini morfolojik kapama (MORPH_CLOSE) ile temizler.

    Not: OpenCV morfolojisi beyaz (255) pikselleri ön plan kabul eder.
    Bu nedenle beyaz zemin üzerindeki küçük siyah noktaları silmek için
    MORPH_CLOSE kullanılır (ters çevrilmiş görüntüde MORPH_OPEN ile eşdeğerdir).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cleaned = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel, iterations=1)
    return cleaned


def apply_high_contrast(
    gray_image: np.ndarray, remove_shadows: bool = True
) -> np.ndarray:
    """
    Gölge giderme, yerel kontrast sınırlı histogram eşitleme (CLAHE) ve
    keskinleştirme (Unsharp Mask) uygulayarak yumuşak kenarlı ama son derece
    okunaklı yüksek kontrastlı belge çıktısı üretir.
    """
    base = remove_shadows_gray(gray_image) if remove_shadows else gray_image.copy()

    # CLAHE ile yerel kontrastı metinleri patlatmadan güçlendir
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    contrasted = clahe.apply(base)

    # Unsharp Masking: Orijinalden bulanık halini çıkararak harf kenarlarını keskinleştir
    gaussian_soft = cv2.GaussianBlur(contrasted, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(contrasted, 1.5, gaussian_soft, -0.5, 0)

    # Kâğıt zeminini daha temiz beyaza çekmek için hafif kontrast esnetme
    enhanced = cv2.convertScaleAbs(sharpened, alpha=1.18, beta=-18)
    return enhanced


def enhance_document(
    warped_image: np.ndarray,
    scan_mode: str = SCAN_MODE_BW,
    threshold_method: str = DEFAULT_THRESHOLD_METHOD,
    adaptive_block_size: int = DEFAULT_ADAPTIVE_BLOCK_SIZE,
    adaptive_c: int = DEFAULT_ADAPTIVE_C,
    remove_shadows: bool = DEFAULT_REMOVE_SHADOWS,
    morph_clean: bool = DEFAULT_MORPH_CLEAN,
    denoise_blur_type: str = DEFAULT_BLUR_TYPE,
    denoise_kernel: int = DEFAULT_BLUR_KERNEL,
) -> np.ndarray:
    """
    Seçilen tarama moduna ve parametrelere göre düzleştirilmiş belgeyi iyileştirir.

    Tarama Modları:
    - Orijinal Renkli         : Doğal renkli (isteğe bağlı gölge dengelemeli)
    - Gri Tonlamalı           : Temiz, dengeli gri tonlamalı tarama
    - Yüksek Kontrastlı Belge : Gölge giderme + CLAHE + keskinleştirme
    - Siyah-Beyaz Belge       : Gölge giderme + Adaptive/Otsu eşikleme + morfolojik temizleme
    """
    # 1) Orijinal Renkli Mod
    if scan_mode == SCAN_MODE_ORIGINAL:
        if remove_shadows:
            return remove_shadows_color(warped_image)
        return warped_image.copy()

    # Diğer tüm modlar tek kanallı gri görüntü üzerinde çalışır
    gray = to_grayscale(warped_image)

    # 2) Gri Tonlamalı Mod
    if scan_mode == SCAN_MODE_GRAY:
        result = remove_shadows_gray(gray) if remove_shadows else gray
        if denoise_blur_type.lower() == "median":
            result = apply_blur(result, blur_type="Median", kernel_size=3)
        return result

    # 3) Yüksek Kontrastlı Belge Modu
    if scan_mode == SCAN_MODE_HIGH_CONTRAST:
        return apply_high_contrast(gray, remove_shadows=remove_shadows)

    # 4) Siyah-Beyaz Belge Modu (Varsayılan)
    working = remove_shadows_gray(gray) if remove_shadows else gray.copy()

    # Eşikleme öncesi hafif gürültü yumuşatma (metinleri bozmadan)
    if denoise_kernel >= 3:
        # Belge metinlerinin aşırı bulanıklaşmaması için üst sınırı 5 ile dengeler
        effective_k = min(ensure_odd_kernel(denoise_kernel, min_value=3), 5)
        working = apply_blur(
            working, blur_type=denoise_blur_type, kernel_size=effective_k
        )

    if threshold_method.lower() == "otsu":
        binary = apply_otsu_threshold(working)
    else:
        binary = apply_adaptive_threshold(
            working, block_size=adaptive_block_size, c_value=adaptive_c
        )

    if morph_clean:
        binary = clean_binary_document(binary)

    return binary


def encode_image(
    image: np.ndarray, file_format: str = "png", jpg_quality: int = 95
) -> bytes:
    """
    OpenCV görüntüsünü kullanıcıya indirtmek veya diske kaydetmek üzere
    JPG veya PNG bayt dizisine dönüştürür.
    """
    fmt = file_format.lower().strip().lstrip(".")
    if fmt in ("jpg", "jpeg"):
        ext = ".jpg"
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpg_quality, 50, 100))]
    else:
        ext = ".png"
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]

    success, encoded = cv2.imencode(ext, image, params)
    if not success:
        raise RuntimeError(f"Görüntü {ext} formatına kodlanamadı.")

    return encoded.tobytes()