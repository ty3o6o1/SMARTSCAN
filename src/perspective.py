"""
SMARTSCAN - Perspektif Dönüşüm Modülü (perspective.py)

Bu modül, eğik veya açılı çekilmiş belgeleri kuşbakışı dikdörtgen formuna
dönüştürmek için gerekli klasik geometrik dönüşümleri uygular:
1. 4 köşe noktasının tutarlı sıralanması (Sol-Üst, Sağ-Üst, Sağ-Alt, Sol-Alt)
2. Dejenere, içbükey (concave) veya çakışan köşelerin engellenmesi
3. Hedef genişlik ve yüksekliğin Öklid mesafesiyle güvenli hesaplanması
4. Homografi matrisi (cv2.getPerspectiveTransform) ve bükme (cv2.warpPerspective)
"""

from typing import Tuple
import cv2
import numpy as np

MAX_WARP_DIMENSION = 4500  # Aşırı büyük çıktılarda bellek taşmasını önleyen üst sınır


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Rastgele sırada verilen 4 köşe noktasını daima şu sıraya dizer:
    [0] Sol-Üst (Top-Left)
    [1] Sağ-Üst (Top-Right)
    [2] Sağ-Alt (Bottom-Right)
    [3] Sol-Alt (Bottom-Left)
    """
    points = np.asarray(pts, dtype=np.float32).reshape(4, 2)

    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()  # y - x

    tl_idx = int(np.argmin(s))
    br_idx = int(np.argmax(s))
    tr_idx = int(np.argmin(diff))
    bl_idx = int(np.argmax(diff))

    if len({tl_idx, tr_idx, br_idx, bl_idx}) == 4:
        return np.array(
            [points[tl_idx], points[tr_idx], points[br_idx], points[bl_idx]],
            dtype=np.float32,
        )

    # Simetrik/eşkenar uç durum yedeği: Ağırlık merkezi etrafında saat yönünde sırala
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    cw_order = points[np.argsort(angles)]

    start_idx = int(np.argmin(cw_order.sum(axis=1)))
    return np.roll(cw_order, -start_idx, axis=0).astype(np.float32)


def validate_corners(
    corners: np.ndarray,
    image_shape: Tuple[int, int],
    min_area_px: float = 400.0,
) -> Tuple[bool, str]:
    """
    Verilen 4 köşenin perspektif dönüşümü için dışbükey ve geçerli bir dörtgen
    oluşturup oluşturmadığını doğrular.
    """
    if corners is None:
        return False, "Köşe koordinatları boş."

    try:
        pts = np.asarray(corners, dtype=np.float32)
    except (TypeError, ValueError):
        return False, "Köşe koordinatları sayısal diziye dönüştürülemedi."

    if pts.shape != (4, 2):
        return False, "Perspektif dönüşümü için tam olarak 4 köşe noktası (4x2) gerekir."

    if not np.all(np.isfinite(pts)):
        return False, "Köşe koordinatları geçersiz sayısal değerler (NaN/Inf) içeriyor."

    img_h, img_w = image_shape[:2]
    if img_h <= 0 or img_w <= 0:
        return False, "Geçersiz görüntü boyutu."

    ordered = order_points(pts)

    # Kenarların sıfıra yakın çakışmasını kontrol et
    for i in range(4):
        p1 = ordered[i]
        p2 = ordered[(i + 1) % 4]
        if float(np.linalg.norm(p2 - p1)) < 10.0:
            return (
                False,
                "En az iki köşe birbirine çok yakın veya çakışık. Lütfen köşeleri ayırın.",
            )

    # Dörtgenin dışbükey (convex) olması gerekir; içbükey/çapraz köşeler homografiyi bozar
    if not cv2.isContourConvex(ordered.astype(np.float32)):
        return (
            False,
            "Seçilen 4 köşe dışbükey bir dörtgen oluşturmuyor (köşeler çapraz veya içe bükük).",
        )

    area = float(cv2.contourArea(ordered))
    if area < min_area_px:
        return (
            False,
            "Seçilen 4 köşe çok dar bir alan oluşturuyor. Lütfen köşeleri genişletin.",
        )

    return True, "Köşeler geçerli."


def calculate_target_dimensions(ordered_corners: np.ndarray) -> Tuple[int, int]:
    """
    Sıralı 4 köşeden belgenin hedef genişlik (W) ve yüksekliğini (H) hesaplar.
    Maksimum kenar uzunlukları alınarak belgenin kesilmesi önlenir.
    """
    tl, tr, br, bl = ordered_corners

    width_bottom = np.linalg.norm(br - bl)
    width_top = np.linalg.norm(tr - tl)
    max_width = max(int(round(width_bottom)), int(round(width_top)))

    height_right = np.linalg.norm(tr - br)
    height_left = np.linalg.norm(tl - bl)
    max_height = max(int(round(height_right)), int(round(height_left)))

    # Aşırı büyük boyutlarda oran koruyarak güvenli sınıra çek
    longest = max(max_width, max_height)
    if longest > MAX_WARP_DIMENSION:
        scale = MAX_WARP_DIMENSION / float(longest)
        max_width = max(20, int(round(max_width * scale)))
        max_height = max(20, int(round(max_height * scale)))

    return max_width, max_height


def four_point_transform(
    image: np.ndarray, corners: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Verilen görüntü ve 4 köşe noktası kullanarak perspektif düzeltme uygular.
    Herhangi bir geometrik veya matris hatasında güvenli ValueError fırlatır.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Perspektif dönüşümü için geçersiz görüntü.")

    img_h, img_w = image.shape[:2]
    clipped = np.asarray(corners, dtype=np.float32).reshape(4, 2).copy()
    if not np.all(np.isfinite(clipped)):
        raise ValueError("Köşe koordinatları geçersiz sayısal değerler içeriyor.")

    clipped[:, 0] = np.clip(clipped[:, 0], 0, img_w - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, img_h - 1)

    is_valid, message = validate_corners(clipped, image.shape[:2])
    if not is_valid:
        raise ValueError(message)

    ordered = order_points(clipped)
    max_width, max_height = calculate_target_dimensions(ordered)
    if max_width < 20 or max_height < 20:
        raise ValueError(
            f"Hesaplanan belge boyutu çok küçük ({max_width}x{max_height} px)."
        )

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    try:
        transform_matrix = cv2.getPerspectiveTransform(ordered, dst)
        if not np.all(np.isfinite(transform_matrix)):
            raise ValueError("Perspektif dönüşüm matrisi kararsız (tekil).")
        warped = cv2.warpPerspective(
            image,
            transform_matrix,
            (max_width, max_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except cv2.error as err:
        raise ValueError(f"OpenCV perspektif dönüşümü başarısız oldu: {err}") from err

    return warped, ordered