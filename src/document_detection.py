"""
SMARTSCAN - Otomatik Belge Algılama Modülü (document_detection.py)

Klasik bilgisayarlı görü yöntemleriyle 4 köşeli belge sınırlarını bulur:
1. Canny kenar algılama (cv2.Canny)
2. Morfolojik kapama ile kopuk kenarları birleştirme (cv2.morphologyEx + cv2.dilate)
3. Kontur tespiti ve alana göre azalan sıralama (cv2.findContours, cv2.contourArea)
4. 3 kademeli dayanıklı 4 köşe tespiti:
   - Kademe 1: Doğrudan cv2.approxPolyDP (temiz belgeler)
   - Kademe 2: cv2.convexHull + approxPolyDP (köşesi kıvrık/yıpranmış belgeler)
   - Kademe 3: Yüksek dikdörtgensellik oranında cv2.minAreaRect (bir köşesi gölge/parmakla kapanmış belgeler)
5. Algılanan köşelerin orijinal görsel üzerine çizilmesi
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from config import (
    CONTOUR_COLOR_BGR,
    CORNER_COLOR_BGR,
    DEFAULT_CANNY_HIGH,
    DEFAULT_CANNY_LOW,
    MANUAL_CONTOUR_COLOR_BGR,
    MAX_DOCUMENT_AREA_RATIO,
    MIN_DOCUMENT_AREA_RATIO,
    POLY_EPSILON_FACTOR,
)


def detect_edges(
    blurred_gray: np.ndarray,
    low_threshold: int = DEFAULT_CANNY_LOW,
    high_threshold: int = DEFAULT_CANNY_HIGH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Canny algoritması ile kenar haritasını çıkarır ve küçük kenar kopukluklarını
    kapatmak için morfolojik kapama (MORPH_CLOSE) + hafif genişletme (dilate) uygular.

    Döndürür:
        raw_edges    : Doğrudan cv2.Canny çıktısı (ara adım görselleştirmesi için)
        closed_edges : Morfolojik işlemlerle birleştirilmiş kenar haritası
    """
    low = max(0, int(low_threshold))
    high = max(low + 1, int(high_threshold))

    raw_edges = cv2.Canny(blurred_gray, low, high)

    # Belge kenarlarındaki 2-5 piksellik ışık/gölge kopukluklarını birleştir
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed_edges = cv2.morphologyEx(
        raw_edges, cv2.MORPH_CLOSE, close_kernel, iterations=1
    )
    closed_edges = cv2.dilate(
        closed_edges, np.ones((3, 3), np.uint8), iterations=1
    )

    return raw_edges, closed_edges


def _is_plausible_document_quad(quad: np.ndarray) -> bool:
    """
    Bulunan 4 köşenin aşırı ince bir şerit (ör. masa kenarı, kalem, cetvel)
    değil, gerçekçi en-boy oranına sahip bir belge dörtgeni olduğunu doğrular.
    """
    rect = cv2.minAreaRect(quad.astype(np.float32))
    width, height = rect[1]
    if width < 20 or height < 20:
        return False

    aspect_ratio = max(width, height) / max(min(width, height), 1e-5)
    # Çok uzun/ince nesneleri (oran > 6) belge olarak kabul etme
    return aspect_ratio <= 6.0


def _approximate_quad(
    contour: np.ndarray, eps_factors: Tuple[float, ...]
) -> Optional[np.ndarray]:
    """
    Verilen konturu sırasıyla epsilon katsayılarıyla çokgene yaklaştırır.
    Dışbükey ve makul en-boy oranına sahip 4 köşeli çokgen bulursa döndürür.
    """
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    for eps in eps_factors:
        approx = cv2.approxPolyDP(contour, eps * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2).astype(np.float32)
            if _is_plausible_document_quad(quad):
                return quad

    return None


def find_document_contour(
    edges: np.ndarray,
    image_shape: Tuple[int, int],
    min_area_ratio: float = MIN_DOCUMENT_AREA_RATIO,
    max_area_ratio: float = MAX_DOCUMENT_AREA_RATIO,
) -> Optional[np.ndarray]:
    """
    Kenar görüntüsündeki konturları bulur, alanlarına göre büyükten küçüğe
    sıralar ve belge olma kriterlerini sağlayan 4 köşeli konturu döndürür.

    Belge bulunamazsa çökmez, None döndürür.
    """
    img_h, img_w = image_shape[:2]
    total_area = float(img_h * img_w)
    if total_area <= 0:
        return None

    contours, _ = cv2.findContours(
        edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    # Alanlarına göre büyükten küçüğe sırala; en büyük 12 adayı değerlendir
    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]

    min_area = total_area * min_area_ratio
    max_area = total_area * max_area_ratio

    # Kademe 1: Doğrudan kontur üzerinde çokgen yaklaşımı
    for contour in sorted_contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        quad = _approximate_quad(contour, (POLY_EPSILON_FACTOR, 0.03, 0.04))
        if quad is not None:
            return quad

    # Kademe 2: Hafif kıvrık veya gürültülü belge kenarları için dışbükey zarf (Convex Hull)
    for contour in sorted_contours:
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area < min_area or hull_area > max_area:
            continue

        quad = _approximate_quad(hull, (0.02, 0.03, 0.04, 0.05))
        if quad is not None:
            return quad

    # Kademe 3: Bir köşesi parmak/gölgeyle hafif kesilmiş büyük dikdörtgen belgeler için
    # yüksek doluluk (extent >= 0.80) sağlayan minimum alanlı döndürülmüş dikdörtgen
    for contour in sorted_contours[:5]:
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area < total_area * max(min_area_ratio, 0.15) or hull_area > max_area:
            continue

        rect = cv2.minAreaRect(hull)
        rect_area = rect[1][0] * rect[1][1]
        if rect_area <= 0:
            continue

        rectangularity = hull_area / rect_area
        if rectangularity >= 0.80:
            box = cv2.boxPoints(rect).astype(np.float32)
            box[:, 0] = np.clip(box[:, 0], 0, img_w - 1)
            box[:, 1] = np.clip(box[:, 1], 0, img_h - 1)
            if _is_plausible_document_quad(box):
                return box

    return None


def scale_corners_to_original(
    corners: np.ndarray, ratio: float, orig_shape: Tuple[int, int]
) -> np.ndarray:
    """
    Küçültülmüş çalışma görüntüsünde bulunan 4 köşe koordinatını
    orijinal tam çözünürlüklü görüntü koordinatlarına dönüştürür.
    """
    orig_h, orig_w = orig_shape[:2]
    scaled = corners.astype(np.float32) * float(ratio)

    scaled[:, 0] = np.clip(scaled[:, 0], 0, orig_w - 1)
    scaled[:, 1] = np.clip(scaled[:, 1], 0, orig_h - 1)
    return scaled


def get_default_corners(
    image_shape: Tuple[int, int], margin_ratio: float = 0.08
) -> np.ndarray:
    """
    Otomatik algılama başarısız olduğunda manuel düzeltme için
    görüntü kenarlarından hafif içeride güvenli 4 başlangıç köşesi üretir.
    Sıra: [Sol-Üst, Sağ-Üst, Sağ-Alt, Sol-Alt]
    """
    h, w = image_shape[:2]
    mx = int(w * margin_ratio)
    my = int(h * margin_ratio)

    return np.array(
        [
            [mx, my],
            [w - 1 - mx, my],
            [w - 1 - mx, h - 1 - my],
            [mx, h - 1 - my],
        ],
        dtype=np.float32,
    )


def draw_document_overlay(
    image: np.ndarray,
    corners: Optional[np.ndarray],
    is_manual: bool = False,
) -> np.ndarray:
    """
    Algılanan veya kullanıcı tarafından ayarlanan 4 belge köşesini
    orijinal görüntü üzerinde yarı saydam dolgu, kenar çizgisi ve
    köşe etiketleriyle görselleştirir.
    """
    if image is None or image.size == 0:
        return image

    canvas = (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 2
        else image[:, :, :3].copy()
    )
    if corners is None or len(corners) != 4:
        return canvas

    h, w = canvas.shape[:2]
    safe_corners = np.asarray(corners, dtype=np.float32).reshape(4, 2).copy()
    if not np.all(np.isfinite(safe_corners)):
        return canvas
    safe_corners[:, 0] = np.clip(safe_corners[:, 0], 0, w - 1)
    safe_corners[:, 1] = np.clip(safe_corners[:, 1], 0, h - 1)

    scale_ref = max(h, w)
    line_thickness = max(2, int(scale_ref / 250))
    circle_radius = max(6, int(scale_ref / 90))
    font_scale = max(0.5, scale_ref / 1100.0)

    pts = safe_corners.astype(np.int32).reshape((-1, 1, 2))
    border_color = MANUAL_CONTOUR_COLOR_BGR if is_manual else CONTOUR_COLOR_BGR

    # Belge alanını yarı saydam renkle vurgula
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], border_color)
    cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)

    # Dış sınır çizgisini çiz
    cv2.polylines(
        canvas,
        [pts],
        isClosed=True,
        color=border_color,
        thickness=line_thickness,
        lineType=cv2.LINE_AA,
    )

    # 4 köşe noktasını ve sırasını işaretle
    labels = ["1: Sol-Ust", "2: Sag-Ust", "3: Sag-Alt", "4: Sol-Alt"]
    for idx, (x, y) in enumerate(safe_corners.astype(np.int32)):
        cv2.circle(canvas, (x, y), circle_radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), circle_radius, CORNER_COLOR_BGR, -1, cv2.LINE_AA)

        text = labels[idx] if idx < len(labels) else str(idx + 1)
        tx = min(max(10, x + circle_radius + 6), max(10, w - int(150 * font_scale)))
        ty = min(max(int(28 * font_scale), y - 6), h - 10)

        cv2.putText(
            canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (15, 23, 42), max(2, line_thickness + 1), cv2.LINE_AA,
        )
        cv2.putText(
            canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (255, 255, 255), max(1, line_thickness - 1), cv2.LINE_AA,
        )

    return canvas
    
    # 4 köşe noktasını ve sırasını işaretle
    labels = ["1: Sol-Ust", "2: Sag-Ust", "3: Sag-Alt", "4: Sol-Alt"]
    for idx, (x, y) in enumerate(corners.astype(np.int32)):
        cv2.circle(canvas, (x, y), circle_radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), circle_radius, CORNER_COLOR_BGR, -1, cv2.LINE_AA)

        text = labels[idx] if idx < len(labels) else str(idx + 1)
        tx = min(max(10, x + circle_radius + 6), max(10, w - int(150 * font_scale)))
        ty = min(max(int(28 * font_scale), y - 6), h - 10)

        cv2.putText(
            canvas,
            text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 23, 42),
            max(2, line_thickness + 1),
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, line_thickness - 1),
            cv2.LINE_AA,
        )

    return canvas