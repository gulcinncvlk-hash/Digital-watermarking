# Bilgisayar Ağlarında Dijital Filigranlama: Güvenlik Analizi ve Saldırı Dayanıklılığı Deneyleri

Bu depo, **Bilgisayar Ağlarının Güvenliği / Siber Güvenlik** dersi kapsamında hazırlanan *"Bilgisayar Ağlarında Dijital Filigranlama Yöntemlerinin Güvenlik Analizi ve Saldırı Dayanıklılığının Deneysel Değerlendirilmesi"* başlıklı akademik araştırma çalışmasının tekrarlanabilir (*reproducible*) Python deney düzeneğini ve sonuçlarını içerir.

## Çalışmanın Amacı

TLS ve AES gibi kriptografik protokoller veriyi yalnızca iletim sırasında korur; yetkili alıcı tarafından şifre çözüldükten sonra içerik açık hale gelir. Bu proje, şifre çözümü sonrası (*post-decryption*) koruma sağlayan üç farklı **anahtarlı ve kör (blind)** dijital filigranlama yöntemini bilgisayar ağlarındaki kayıplı kanal bozulmalarına ve kasıtlı saldırılara karşı nicel olarak kıyaslar. Ayrıca **sinyal işleme dayanıklılığı (*robustness*)** ile **kriptografik güvenlik (*security*)** arasındaki farkı yanlış anahtar ve **Saf SVD Yanlış Pozitif (*False-Positive*)** testleriyle deneysel olarak ortaya koyar.

## Proje Yapısı

```text
Digital-watermarking/
├── src/
│   ├── utils.py            # Standart test görüntüleri, anahtarlı filigran karıştırma ve metrikler (PSNR, SSIM, BER, NC)
│   ├── algorithms.py       # Anahtarlı kör LSB, 8x8 DCT, DWT-SVD-QIM ve Saf SVD Yanlış Pozitif testi
│   └── attacks.py          # 9 farklı ağ kanalı ve kasıtlı saldırı simülasyonu
├── results/                # Deneylerden üretilen CSV özet tabloları ve 300 DPI grafikler
├── run_experiments.py      # 90 ana deney + JPEG taraması + güvenlik testlerini çalıştıran ana betik
├── requirements.txt        # Python kütüphane bağımlılıkları
└── README.md
```

## Deney Düzeneği ve Yöntemler

* **Test Görüntüleri:** Farklı uzamsal frekans dokularına sahip üç standart 512 × 512 gri tonlamalı görüntü (`Camera`, `Astronaut`, `Chelsea`).
* **Filigran ve Güvenlik Katmanı:** 32 × 32 boyutunda (1024 bit) deterministik ikili kalkan logosu. Kerckhoffs İlkesi gereği tüm yöntemlerde gömme öncesinde gizli anahtar ($K$) ile **XOR maskeleme ve sözde-rastgele permütasyon** uygulanır.
* **Karşılaştırılan Kör Yöntemler:**
  1. **Anahtarlı LSB (Uzamsal Alan):** Anahtarla seçilen 1024 pikselin en önemsiz bitine gömme.
  2. **Anahtarlı 8 × 8 DCT (Frekans Alanı):** Anahtarla seçilen 1024 blokta orta frekans katsayı çifti ($c_{2,3}, c_{3,2}$) karşılaştırması ($\Delta = 50$).
  3. **Anahtarlı DWT-SVD-QIM (Hibrit Alan):** 1-seviye Haar DWT `LL` alt bandındaki 8 × 8 blokların en büyük tekil değerine ($s_0$) nicemleme indeksi modülasyonu ($q = 110$).
* **Saldırı Senaryoları:** JPEG sıkıştırma ($Q = 70, 50, 30$ ve $Q = 90 \rightarrow 10$ taraması), Gauss gürültüsü ($\sigma = 0.01, 0.03$), Tuz-Biber gürültüsü (%2), Medyan filtre (3 × 3), Kırpma (%25) ve Ölçekleme (%50).

## Temel Deneysel Bulgular (3 Görüntü Ortalaması)

### 1. Algısal Görünmezlik

| Yöntem | Ortalama PSNR (dB) | Ortalama SSIM | Saldırısız BER |
| :--- | :---: | :---: | :---: |
| **LSB** | 75.29 | 1.0000 | 0.0000 |
| **DCT** | 40.84 | 0.9649 | 0.0000 |
| **DWT-SVD-QIM** | 42.22 | 0.9901 | 0.0000 |

### 2. Ağ ve Kasıtlı Saldırılar Altında Dayanıklılık (BER / NC)

| Saldırı Senaryosu | LSB | DCT | DWT-SVD-QIM |
| :--- | :---: | :---: | :---: |
| **Saldırısız** | 0.0000 / 1.0000 | 0.0000 / 1.0000 | 0.0000 / 1.0000 |
| **JPEG (Q=70)** | 0.4850 / 0.4950 | **0.0000 / 1.0000** | 0.0007 / 0.9993 |
| **JPEG (Q=50)** | 0.4795 / 0.5005 | **0.0003 / 0.9996** | 0.0010 / 0.9989 |
| **JPEG (Q=30)** | 0.5026 / 0.4718 | 0.0163 / 0.9821 | **0.0016 / 0.9982** |
| **Gauss ($\sigma=0.01$)** | 0.5127 / 0.4753 | **0.0000 / 1.0000** | 0.0007 / 0.9993 |
| **Gauss ($\sigma=0.03$)** | 0.4958 / 0.4663 | **0.0000 / 1.0000** | 0.0225 / 0.9754 |
| **Tuz-Biber (%2)** | **0.0039 / 0.9957** | 0.0645 / 0.9290 | 0.2581 / 0.7197 |
| **Medyan Filtre (3x3)** | 0.3682 / 0.6127 | **0.0111 / 0.9878** | 0.0381 / 0.9582 |
| **Kırpma (%25)** | 0.1299 / 0.8625 | **0.1162 / 0.8742** | 0.1260 / 0.8588 |
| **Ölçekleme (%50)** | 0.5013 / 0.4765 | **0.0052 / 0.9943** | 0.0068 / 0.9925 |

### 3. Güvenlik Doğrulaması

| Güvenlik Testi Senaryosu | Ortalama BER | Ortalama NC | Sonuç |
| :--- | :---: | :---: | :--- |
| Yanlış Anahtar (LSB) | 0.5052 | 0.4565 | Güvenli (rastgele çıktı) |
| Yanlış Anahtar (DCT) | 0.4951 | 0.4877 | Güvenli (rastgele çıktı) |
| Yanlış Anahtar (DWT-SVD-QIM) | 0.4717 | 0.4998 | Güvenli (rastgele çıktı) |
| **Saf SVD Yanlış Pozitif (Filigransız)** | **0.0182** | **0.9809** | **Kritik güvenlik açığı doğrulandı** |

## Görsel Çıktılar

### JPEG Sıkıştırma Kalite Faktörüne Karşı Bit Hata Oranı
![JPEG BER Karşılaştırması](results/fig1_jpeg_ber.png)

### Tüm Saldırılarda Normalize Edilmiş Korelasyon Karşılaştırması
![Saldırı Karşılaştırması](results/fig2_attack_comparison.png)

### Çıkarılan Filigranların Görsel Karşılaştırması (`Astronaut`)
![Görsel Filigran Karşılaştırması](results/fig3_visual_comparison.png)

## Kurulum ve Çalıştırma

```bash
# 1. Depoyu klonlayın
git clone [https://github.com/gulcinncvlk-hash/Digital-watermarking.git](https://github.com/gulcinncvlk-hash/Digital-watermarking.git)
cd Digital-watermarking

# 2. Sanal ortam oluşturun ve aktifleştirin
python -m venv venv
# Windows (Git Bash):
source venv/Scripts/activate
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# 3. Bağımlılıkları kurun
pip install -r requirements.txt

# 4. Tüm deneyleri, CSV tablolarını ve 300 DPI grafikleri üretin
python run_experiments.py
```

## Yazar

**Gülçin Civelek**  
Bilgisayar Mühendisliği Bölümü, Mühendislik Fakültesi  
İstanbul Arel Üniversitesi