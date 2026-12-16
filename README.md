# 📄 SMARTSCAN – Akıllı Belge Tarayıcı

**Belgelerinizi saniyeler içinde dijitalleştirin.**

SMARTSCAN, bilgisayar kamerası veya yüklenen fotoğraflar üzerinden kâğıt belgeleri otomatik algılayan, eğik perspektifi düzelten, gölgeleri gideren ve profesyonel taranmış belge görünümüne dönüştüren **klasik bilgisayarlı görü tabanlı** bir web/masaüstü uygulamasıdır.

> ⚠️ **Klasik Görüntü İşleme Yaklaşımı:** Projede derin öğrenme veya hazır eğitilmiş hiçbir model (YOLO, MediaPipe, TensorFlow, PyTorch, `cv2.dnn` vb.) kullanılmamıştır. Tüm işlemler yalnızca **OpenCV** ve **NumPy** kullanılarak standart bir dizüstü bilgisayarın **CPU**'su üzerinde gerçek zamanlıya yakın hızda çalışır.

---

## 🎬 Demo

[SMARTSCAN Demo Videosunu İzle](demo/Ekran%20Kayd%C4%B1%202026-12-16%20154835.mp4)

---

## 🎯 Projenin Amacı

Telefon veya webcam ile çekilen belge fotoğraflarında oluşan eğik açı (perspektif bozulması), düzensiz ortam ışığı, el gölgesi ve arka plan karmaşasını klasik görüntü işleme algoritmalarıyla ortadan kaldırarak okunaklı, temiz ve indirilebilir dijital belgeler elde etmektir.

---

## ✨ Özellikler

### Temel Özellikler
* **Dosya Yükleme ve Webcam Desteği:** JPG, JPEG, PNG formatlarında belge yükleme ve tarayıcı üzerinden anlık kamera çekimi.
* **Otomatik Belge Algılama:** Gri tonlama, Gaussian/Median bulanıklaştırma, Canny kenar tespiti, morfolojik kenar kapama ve 3 kademeli kontur analizi ile 4 köşe tespiti.
* **Perspektif Düzeltme:** Sıralı 4 köşe üzerinden `cv2.getPerspectiveTransform` ve `cv2.warpPerspective` ile kesintisiz kuşbakışı düzleştirme.
* **Belge İyileştirme:** Morfolojik gölge giderme, Adaptive Threshold, Otsu Threshold ve morfolojik gürültü temizleme.
* **4 Tarama Modu:** Siyah-Beyaz Belge, Yüksek Kontrastlı Belge (CLAHE + Unsharp Mask), Gri Tonlamalı ve Orijinal Renkli.
* **Esnek Dışa Aktarma:** Özel dosya adıyla PNG/JPG indirme ve yerel `outputs/` klasörüne kaydetme.

### Ekstra Özellikler
* **Manuel 4 Köşe Düzeltme:** Düşük kontrastlı veya desenli zeminlerde otomatik algılama zorlandığında canlı önizlemeli 4 köşe düzeltici ve tek tıkla "Tüm Çerçeve / Otomatiğe Dön" kontrolleri.
* **Önce / Sonra Karşılaştırması:** Kaydırıcılı dikey perde ve yan yana görünüm ile anlık karşılaştırma.
* **Çok Sayfalı Tarama:** Birden fazla taranmış sayfayı tek oturumda toplama, sayfalar arasında geçiş yapma ve tek tıkla **ZIP** olarak indirme.
* **Oturum Tarama Geçmişi:** Aynı oturumda taranan son belgeleri görüntüleme ve tek tıkla yeniden açma.
* **Canlı İşlem Adımları:** Gri tonlama, bulanıklaştırma, Canny, morfoloji, köşe tespiti ve perspektif aşamalarının ara görüntülerini arayüzde inceleme.

---

## 🛠️ Kullanılan Teknolojiler

| Teknoloji | Kullanım Amacı |
| :--- | :--- |
| **Python 3.11+** | Ana programlama dili ve modüler paket mimarisi |
| **OpenCV (`opencv-python`)** | Tüm klasik görüntü işleme algoritmaları |
| **NumPy** | Matris işlemleri, köşe sıralama ve Öklid boyut hesabı |
| **Streamlit** | Modern açık renkli SaaS arayüzü ve webcam entegrasyonu |
| **Matplotlib & Pillow** | Jupyter Notebook görselleştirmeleri ve logo/ikon yönetimi |

---

## 🔬 Kullanılan Görüntü İşleme Yöntemleri

| Aşama | OpenCV Fonksiyonu | Varsayılan Parametre | Amaç |
| :--- | :--- | :--- | :--- |
| Gri Tonlama | `cv2.cvtColor` | `COLOR_BGR2GRAY` | Kenar bulma ve eşikleme için tek kanallı görüntü elde etmek |
| Gürültü Azaltma | `cv2.GaussianBlur` / `cv2.medianBlur` | `5×5` çekirdek | Kâğıt dokusu ve sensör gürültüsünden doğan sahte kenarları azaltmak |
| Kenar Algılama | `cv2.Canny` | Alt: `75`, Üst: `200` | Belgenin belirgin dış sınırlarını çıkarmak |
| Kenar Birleştirme | `cv2.morphologyEx`, `cv2.dilate` | `MORPH_CLOSE` (`5×5`) | Işık/gölge kaynaklı küçük kenar kopukluklarını kapatmak |
| Kontur & 4 Köşe | `cv2.findContours`, `cv2.approxPolyDP` | Alan ≥ `%15`, `ε = 0.02×çevre` | Alana göre sıralayıp dışbükey 4 köşeli belge sınırını seçmek |
| Perspektif Dönüşüm | `cv2.getPerspectiveTransform`, `cv2.warpPerspective` | Sıralı 4 köşe → dikdörtgen | Eğik çekilmiş belgeyi kırpılma olmadan düzleştirmek |
| Gölge Giderme | `cv2.dilate`, `cv2.medianBlur`, `cv2.divide` | `7×7` + `21×21` medyan | Arka plan ışık haritasını tahmin ederek el/telefon gölgelerini bastırmak |
| Eşikleme | `cv2.adaptiveThreshold` / `cv2.threshold` | Blok: `21`, `C: 10` / `THRESH_OTSU` | Gölgeli belgelerde net siyah-beyaz metin elde etmek |
| Gürültü Temizleme | `cv2.morphologyEx` | `MORPH_CLOSE` (`2×2` elips) | Siyah-beyaz çıktıdaki küçük arka plan noktacıklarını temizlemek |
| Yüksek Kontrast | `cv2.createCLAHE`, `cv2.addWeighted` | `clipLimit=2.2`, `8×8` | Yerel kontrast artırımı ve keskinleştirme (Unsharp Mask) |

---

## ⚙️ Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın
```bash
git clone [https://github.com/ty3o6o1/SMARTSCAN.git](https://github.com/ty3o6o1/SMARTSCAN.git)
cd SMARTSCAN
```

### 2. Sanal Ortam Oluşturun ve Etkinleştirin
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 4. Uygulamayı Başlatın
```bash
streamlit run app.py
```

### 5. Adım Adım Yöntemler Notebook'unu Çalıştırın (İsteğe Bağlı)
```bash
jupyter notebook notebooks/yontemler.ipynb
```

---

## 📁 Proje Klasör Yapısı

```text
SMARTSCAN/
│
├── app.py                     # Modern SaaS Streamlit arayüzü
├── config.py                  # Merkezi sabitler, varsayılan parametreler ve tema
├── requirements.txt           # Gerekli Python kütüphaneleri
├── README.md                  # Proje dokümantasyonu
│
├── .streamlit/
│   └── config.toml            # Açık renkli SaaS tema yapılandırması
│
├── src/
│   ├── __init__.py            # Paket tanımı
│   ├── preprocessing.py       # Doğrulama, ölçekleme, gri tonlama ve bulanıklaştırma
│   ├── document_detection.py  # Canny, morfolojik kapama, kontur ve 4 köşe tespiti
│   ├── perspective.py         # Köşe sıralama ve perspektif dönüşümü
│   ├── enhancement.py         # Gölge giderme, eşikleme, CLAHE ve 4 tarama modu
│   └── scanner.py             # Tüm adımları yöneten DocumentScanner orkestratörü
│
├── notebooks/
│   └── yontemler.ipynb        # Tüm görüntü işleme adımlarının ara görsellerle analizi
│
├── assets/
│   └── logo.png               # SMARTSCAN uygulama logosu
│
├── samples/                   # Test için örnek belge görüntüleri
├── outputs/                   # Yerel kaydedilen taranmış belgeler
└── demo/                      # Ekran görüntüleri ve demo videosu
```

---

## 📸 Ekran Görüntüleri

| Orijinal Görüntü ve Algılanan 4 Köşe | İşlenmiş Belge (Siyah-Beyaz Mod) |
| :---: | :---: |
| ![Algılanan Köşeler](demo/Ekran%20g%C3%B6r%C3%BCnt%C3%BCs%C3%BC%202026-12-16%20155519.png) | ![İşlenmiş Belge](demo/Ekran%20g%C3%B6r%C3%BCnt%C3%BCs%C3%BC%202026-12-16%20155529.png) |

---

## 📖 Kullanım Kılavuzu

1. **Belge Ekleyin:** **Dosya Yükle** sekmesinden bir JPG/PNG seçin veya **Kamera ile Tara** sekmesinden fotoğraf çekin.
2. **Otomatik Tarama:** Uygulama belge köşelerini otomatik işaretleyip sağ panelde taranmış çıktıyı gösterir.
3. **Ayarları İnce Ayarlayın:** Sol panelden tarama modunu, Canny eşiklerini, Adaptive Threshold blok/C değerlerini veya gölge giderme seçeneğini canlı değiştirin.
4. **Manuel Köşe (Gerekirse):** Düşük kontrastlı zeminlerde **Manuel Köşe Düzeltme** sekmesinden 4 köşeyi ayarlayıp uygulayın.
5. **Kaydedin:** Dosya adını yazıp **PNG/JPG İndir** butonuna tıklayın veya **Sayfa Olarak Ekle** ile çok sayfalı ZIP oluşturun.

---

## 👤 Geliştirici

* **Emirhan Çukurkaş** — [GitHub (@ty3o6o1)](https://github.com/ty3o6o1)
* Kastamonu Üniversitesi, Tosya Meslek Yüksekokulu – Yapay Zekâ Operatörlüğü Programı
* **Ders:** Görüntü İşleme Teknikleri – Dönem Projesi