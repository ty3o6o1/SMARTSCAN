"""
SMARTSCAN - Tarama Boru Hattı Orkestratörü (scanner.py)

Tüm klasik görüntü işleme adımlarını uçtan uca yöneten ana koordinatör modüldür:
- Ön işleme (preprocessing.py)
- Otomatik belge algılama (document_detection.py)
- Perspektif düzeltme (perspective.py)
- Belge iyileştirme ve tarama modları (enhancement.py)
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional
import cv2
import numpy as np

from config import (
    DEFAULT_ADAPTIVE_BLOCK_SIZE,
    DEFAULT_ADAPTIVE_C,
    DEFAULT_BLUR_KERNEL,
    DEFAULT_BLUR_TYPE,
    DEFAULT_CANNY_HIGH,
    DEFAULT_CANNY_LOW,
    DEFAULT_MORPH_CLEAN,
    DEFAULT_REMOVE_SHADOWS,
    DEFAULT_THRESHOLD_METHOD,
    OUTPUTS_DIR,
    PROCESSING_HEIGHT,
    SCAN_MODE_BW,
    SCAN_MODES,
)
from src.document_detection import (
    detect_edges,
    draw_document_overlay,
    find_document_contour,
    get_default_corners,
    scale_corners_to_original,
)
from src.enhancement import encode_image, enhance_document
from src.perspective import four_point_transform, order_points, validate_corners
from src.preprocessing import preprocess_for_detection, validate_image

_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


@dataclass
class ScanParameters:
    """Kullanıcının arayüzden değiştirebileceği tüm algoritma parametreleri."""

    blur_type: str = DEFAULT_BLUR_TYPE
    blur_kernel: int = DEFAULT_BLUR_KERNEL
    canny_low: int = DEFAULT_CANNY_LOW
    canny_high: int = DEFAULT_CANNY_HIGH
    threshold_method: str = DEFAULT_THRESHOLD_METHOD
    adaptive_block_size: int = DEFAULT_ADAPTIVE_BLOCK_SIZE
    adaptive_c: int = DEFAULT_ADAPTIVE_C
    remove_shadows: bool = DEFAULT_REMOVE_SHADOWS
    morph_clean: bool = DEFAULT_MORPH_CLEAN
    scan_mode: str = SCAN_MODE_BW


@dataclass
class ScanResult:
    """Tarama boru hattının ara ve nihai tüm çıktılarını taşıyan veri yapısı."""

    success: bool
    document_detected: bool
    used_manual_corners: bool
    status_level: str  # "success", "warning", "error"
    status_message: str
    original_image: np.ndarray
    gray_image: Optional[np.ndarray] = None
    blurred_image: Optional[np.ndarray] = None
    edges_image: Optional[np.ndarray] = None
    closed_edges_image: Optional[np.ndarray] = None
    overlay_image: Optional[np.ndarray] = None
    warped_image: Optional[np.ndarray] = None
    enhanced_image: Optional[np.ndarray] = None
    corners: Optional[np.ndarray] = None
    fallback_corners: Optional[np.ndarray] = None
    processing_time_ms: float = 0.0


class DocumentScanner:
    """Klasik bilgisayarlı görü tabanlı belge tarama motoru."""

    def scan(
        self,
        image: np.ndarray,
        params: Optional[ScanParameters] = None,
        manual_corners: Optional[np.ndarray] = None,
    ) -> ScanResult:
        """
        Verilen BGR görüntü üzerinde tüm belge tarama hattını güvenli biçimde çalıştırır.
        Hiçbir hata durumunda (bozuk görüntü, algılama başarısızlığı, geçersiz köşe)
        çökmez; anlamlı bir ScanResult döndürür.
        """
        start_time = time.perf_counter()
        cfg = params if params is not None else ScanParameters()

        # 1. Görüntü geçerlilik kontrolü
        is_valid, valid_msg = validate_image(image)
        if not is_valid:
            return ScanResult(
                success=False,
                document_detected=False,
                used_manual_corners=False,
                status_level="error",
                status_message=valid_msg,
                original_image=image if isinstance(image, np.ndarray) else np.array([]),
                processing_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        try:
            # 2. Ön işleme: Ölçekleme + Gri tonlama + Bulanıklaştırma
            prep = preprocess_for_detection(
                image,
                blur_type=cfg.blur_type,
                kernel_size=cfg.blur_kernel,
                target_height=PROCESSING_HEIGHT,
            )
            resized = prep["resized"]
            ratio = prep["ratio"]
            gray = prep["gray"]
            blurred = prep["blurred"]

            # 3. Canny kenar bulma + Morfolojik kapama
            raw_edges, closed_edges = detect_edges(
                blurred,
                low_threshold=cfg.canny_low,
                high_threshold=cfg.canny_high,
            )
            fallback_corners = get_default_corners(image.shape[:2])

            # 4. Köşe belirleme (Manuel öncelikli, yoksa otomatik kontur tespiti)
            active_corners: Optional[np.ndarray] = None
            document_detected = False
            used_manual = False

            if manual_corners is not None:
                valid_manual, manual_msg = validate_corners(manual_corners, image.shape[:2])
                if valid_manual:
                    active_corners = order_points(manual_corners)
                    used_manual = True
                else:
                    return ScanResult(
                        success=False,
                        document_detected=False,
                        used_manual_corners=True,
                        status_level="error",
                        status_message=f"Manuel köşeler geçersiz: {manual_msg}",
                        original_image=image,
                        gray_image=gray,
                        blurred_image=blurred,
                        edges_image=raw_edges,
                        closed_edges_image=closed_edges,
                        overlay_image=image.copy(),
                        fallback_corners=fallback_corners,
                        processing_time_ms=(time.perf_counter() - start_time) * 1000.0,
                    )
            else:
                detected_small = find_document_contour(closed_edges, resized.shape[:2])
                if detected_small is not None:
                    scaled_corners = scale_corners_to_original(
                        detected_small, ratio, image.shape[:2]
                    )
                    valid_auto, _ = validate_corners(scaled_corners, image.shape[:2])
                    if valid_auto:
                        active_corners = order_points(scaled_corners)
                        document_detected = True

            # 5. Perspektif düzeltme ve önizleme çizimi
            if active_corners is not None:
                overlay = draw_document_overlay(
                    image, active_corners, is_manual=used_manual
                )
                try:
                    warped, ordered_corners = four_point_transform(image, active_corners)
                    active_corners = ordered_corners
                    status_level = "success"
                    status_message = (
                        "Manuel köşeler uygulandı, perspektif düzeltildi ve belge iyileştirildi."
                        if used_manual
                        else "Belge 4 köşesi otomatik algılandı, perspektif düzeltildi ve tarandı."
                    )
                except ValueError as err:
                    warped = image.copy()
                    status_level = "warning"
                    status_message = (
                        f"Perspektif dönüşümü uygulanamadı ({err}). "
                        "Orijinal çerçeve üzerinden iyileştirme yapıldı."
                    )
            else:
                overlay = image.copy()
                warped = image.copy()
                status_level = "warning"
                status_message = (
                    "Belge kenarları otomatik algılanamadı. Canny eşik değerlerini ayarlayabilir "
                    "veya 'Manuel Köşe Düzeltme' sekmesinden 4 köşeyi kendiniz seçebilirsiniz."
                )

            # 6. Belge görüntüsü iyileştirme
            enhanced = self.apply_enhancement(warped, cfg)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            return ScanResult(
                success=True,
                document_detected=document_detected,
                used_manual_corners=used_manual,
                status_level=status_level,
                status_message=status_message,
                original_image=image,
                gray_image=gray,
                blurred_image=blurred,
                edges_image=raw_edges,
                closed_edges_image=closed_edges,
                overlay_image=overlay,
                warped_image=warped,
                enhanced_image=enhanced,
                corners=active_corners,
                fallback_corners=(
                    active_corners.copy()
                    if active_corners is not None
                    else fallback_corners
                ),
                processing_time_ms=elapsed_ms,
            )

        except Exception as err:
            return ScanResult(
                success=False,
                document_detected=False,
                used_manual_corners=manual_corners is not None,
                status_level="error",
                status_message=f"Görüntü işleme sırasında beklenmeyen bir hata oluştu: {err}",
                original_image=image,
                processing_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

    @staticmethod
    def apply_enhancement(
        warped_image: np.ndarray, params: ScanParameters
    ) -> np.ndarray:
        """Düzleştirilmiş belgeye yalnızca seçili iyileştirme ve tarama modunu uygular."""
        return enhance_document(
            warped_image=warped_image,
            scan_mode=params.scan_mode,
            threshold_method=params.threshold_method,
            adaptive_block_size=params.adaptive_block_size,
            adaptive_c=params.adaptive_c,
            remove_shadows=params.remove_shadows,
            morph_clean=params.morph_clean,
            denoise_blur_type=params.blur_type,
            denoise_kernel=params.blur_kernel,
        )

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Dosya adını işletim sistemi uyumlu ve güvenli hale getirir."""
        clean = "".join(
            ch for ch in filename.strip() if ch.isalnum() or ch in ("-", "_", " ")
        ).strip()[:80]
        if not clean or clean.upper() in _WINDOWS_RESERVED:
            return "smartscan_belge"
        return clean

    @staticmethod
    def save_output(
        image: np.ndarray,
        filename: str,
        file_format: str = "png",
        output_dir: Path = OUTPUTS_DIR,
    ) -> Path:
        """İşlenmiş belgeyi güvenli dosya adıyla outputs/ klasörüne kaydeder."""
        output_dir.mkdir(parents=True, exist_ok=True)
        clean_name = DocumentScanner.sanitize_filename(filename)
        ext = "jpg" if file_format.lower() in ("jpg", "jpeg") else "png"
        target_path = output_dir / f"{clean_name}.{ext}"
        data = encode_image(image, file_format=ext)
        target_path.write_bytes(data)
        return target_path


def _create_synthetic_test_document() -> np.ndarray:
    """Test amaçlı koyu zemin üzerinde eğik ve hafif gölgeli yapay belge üretir."""
    canvas = np.full((900, 1200, 3), (45, 52, 65), dtype=np.uint8)
    doc_pts = np.array([[280, 130], [920, 180], [980, 790], [210, 750]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, doc_pts, (238, 240, 242))

    cv2.putText(
        canvas, "SMARTSCAN TEST BELGESI", (350, 270),
        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 30, 40), 3, cv2.LINE_AA,
    )
    for idx in range(6):
        y = 350 + idx * 55
        cv2.line(canvas, (330, y), (870, y + 18), (45, 45, 50), 4)

    yy, xx = np.mgrid[0:900, 0:1200]
    shadow = 1.0 - 0.35 * np.clip((xx + yy - 1100) / 900.0, 0.0, 1.0)
    return np.clip(canvas.astype(np.float32) * shadow[:, :, None], 0, 255).astype(np.uint8)


if __name__ == "__main__":
    scanner = DocumentScanner()
    sample = _create_synthetic_test_document()
    for mode in SCAN_MODES:
        r = scanner.scan(sample, ScanParameters(scan_mode=mode))
        assert r.success and r.document_detected
        print(f"[OK] {mode:<24} | {r.enhanced_image.shape} | {r.processing_time_ms:.1f} ms")