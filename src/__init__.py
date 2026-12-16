"""
SMARTSCAN - Görüntü İşleme Çekirdek Paketi (src)

Klasik bilgisayarlı görü algoritmalarını modüler olarak barındırır:
- preprocessing.py      : Doğrulama, ölçekleme, gri tonlama ve bulanıklaştırma
- document_detection.py : Canny kenar bulma, kontur analizi ve 4 köşe tespiti
- perspective.py        : Köşe sıralama ve perspektif düzeltme
- enhancement.py        : Gölge giderme, eşikleme ve tarama modları
- scanner.py            : Tüm adımları yöneten tarama orkestratörü
"""

__version__ = "1.0.0"