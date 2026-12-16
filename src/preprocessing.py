"""
SMARTSCAN - Görüntü Ön İşleme Modülü (preprocessing.py)

Bu modül, belge algılama öncesi gerekli klasik ön işleme adımlarını uygular:
1. Dosya veya kamera baytlarından güvenli BGR (uint8) görüntü okuma
2. Boş, bozuk veya çok küçük görüntülerin doğrulanması
3. En-boy oranı korunarak çalışma boyutuna ölçekleme
4. Gri tonlamaya çevirme (cv2.cvtColor)
5. Gürültü azaltma (cv2.GaussianBlur ve cv2.medianBlur)
"""

from typing import Dict, Tuple
import cv2
import numpy as np

from config import (
    DEFAULT_BLUR_KERNEL,
    DEFAULT_BLUR_TYPE,
    MIN_IMAGE_HEIGHT,
    MIN_IMAGE_WIDTH,
    PROCESSING_HEIGHT,
)


def _normalize_to_uint8_bgr(image: np.ndarray) -> np.ndarray:
    """
    Farklı bit derinliklerindeki (ör. 16-bit PNG) veya şeffaflık kanallı (BGRA)
    görüntüleri OpenCV algoritmalarının beklediği standart uint8 BGR biçimine çevirir.
    """
    img = image
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.integer):
            max_val = float(np.iinfo(img.dtype).max)
            img = np.clip((img.astype(np.float32) / max_val) * 255.0, 0, 255).astype(np.uint8)
        else:
            max_v = float(np.max(img)) if img.size else 1.0
            scale = 255.0 if max_v <= 1.0 else 1.0
            img = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)

    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if img.ndim == 3:
        channels = img.shape[2]
        if channels == 1:
            return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        if channels == 4:
            # Şeffaf PNG arka planını siyah yerine beyaz zeminle birleştir
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32)
            white_bg = np.full_like(bgr, 255.0)
            blended = bgr * alpha + white_bg * (1.0 - alpha)
            return np.clip(blended, 0, 255).astype(np.uint8)
        if channels == 3:
            return img

    raise ValueError("Desteklenmeyen görüntü kanal yapısı.")


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Yüklenen dosya veya kamera baytlarını güvenli biçimde OpenCV uint8 BGR
    görüntüsüne dönüştürür. Bozuk veya boş bayt akışında çökmez, ValueError fırlatır.
    """
    if not image_bytes:
        raise ValueError("Görüntü verisi boş. Lütfen geçerli bir görsel seçin.")

    try:
        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        if np_buffer.size == 0:
            raise ValueError("Görüntü tamponu boş.")
        image = cv2.imdecode(np_buffer, cv2.IMREAD_UNCHANGED)
    except (cv2.error, MemoryError, ValueError) as err:
        raise ValueError(f"Görüntü dosyası bozuk veya okunamıyor ({err}).") from err

    if image is None or image.size == 0:
        raise ValueError(
            "Görüntü okunamadı. Dosya bozuk veya desteklenmeyen bir formatta olabilir."
        )

    return _normalize_to_uint8_bgr(image)


def validate_image(image: np.ndarray) -> Tuple[bool, str]:
    """
    Görüntünün işlenmeye uygun olup olmadığını kontrol eder.
    Çok küçük veya geçersiz boyutlu görüntülerde uygulamanın çökmesini önler.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return False, "Geçersiz veya boş görüntü."

    if image.ndim not in (2, 3):
        return False, "Görüntü 2 veya 3 boyutlu (gri veya renkli) olmalıdır."

    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        return False, f"Desteklenmeyen kanal sayısı: {image.shape[2]}."

    height, width = image.shape[:2]
    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
        return (
            False,
            f"Görüntü çok küçük ({width}x{height} px). "
            f"En az {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT} px boyutunda bir görsel yükleyin.",
        )

    return True, "Görüntü geçerli."


def ensure_odd_kernel(kernel_size: int, min_value: int = 3) -> int:
    """
    OpenCV filtre çekirdek boyutlarının her zaman tek sayı ve
    minimum sınırın üzerinde olmasını garanti eder.
    """
    k = max(int(kernel_size), int(min_value))
    if k % 2 == 0:
        k += 1
    return k


def resize_for_processing(
    image: np.ndarray, target_height: int = PROCESSING_HEIGHT
) -> Tuple[np.ndarray, float]:
    """
    Yüksek çözünürlüklü görüntüleri kenar ve kontur bulma aşaması için
    en-boy oranını koruyarak daha hızlı bir çalışma boyutuna ölçekler.
    """
    orig_height, orig_width = image.shape[:2]

    if orig_height <= target_height:
        return image.copy(), 1.0

    ratio = orig_height / float(target_height)
    new_width = max(1, int(round(orig_width / ratio)))
    resized = cv2.resize(
        image, (new_width, target_height), interpolation=cv2.INTER_AREA
    )
    return resized, ratio


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Renkli (BGR/BGRA) veya tek kanallı görüntüyü standart 2B uint8 gri tonlamalı
    görüntüye çevirir.
    """
    if image.ndim == 2:
        gray = image.copy()
    else:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0].copy()
        elif channels == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def apply_blur(
    gray_image: np.ndarray,
    blur_type: str = DEFAULT_BLUR_TYPE,
    kernel_size: int = DEFAULT_BLUR_KERNEL,
) -> np.ndarray:
    """
    Görüntüdeki yüksek frekanslı gürültüleri azaltarak Canny kenar bulmada
    sahte kenarların oluşmasını engeller (Gaussian veya Median Blur).
    """
    k = ensure_odd_kernel(kernel_size, min_value=3)

    if blur_type.lower() == "median":
        return cv2.medianBlur(gray_image, k)

    return cv2.GaussianBlur(gray_image, (k, k), 0)


def preprocess_for_detection(
    image: np.ndarray,
    blur_type: str = DEFAULT_BLUR_TYPE,
    kernel_size: int = DEFAULT_BLUR_KERNEL,
    target_height: int = PROCESSING_HEIGHT,
) -> Dict[str, object]:
    """
    Belge algılama hattı için tüm ön işleme adımlarını sırasıyla uygular ve
    ara görüntüleri bir sözlük içinde döndürür.
    """
    is_valid, message = validate_image(image)
    if not is_valid:
        raise ValueError(message)

    resized, ratio = resize_for_processing(image, target_height=target_height)
    gray = to_grayscale(resized)
    blurred = apply_blur(gray, blur_type=blur_type, kernel_size=kernel_size)

    return {
        "resized": resized,
        "ratio": ratio,
        "gray": gray,
        "blurred": blurred,
    }